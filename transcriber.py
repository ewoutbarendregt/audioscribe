"""
Audio Transcription Module using Gemini API

Handles audio transcription with speaker diarization, including
automatic chunking for long audio files.
"""

import asyncio
import json
import os
import queue
import re
import shutil
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from google import genai
from google.genai import types

# Gemini model for audio transcription + diarization. Keep this on the latest
# Flash model (matches TEXT_MODEL in main.py).
TRANSCRIBE_MODEL = "gemini-3.5-flash"

# Maximum chunk duration in minutes (Gemini works best with <15 min chunks)
MAX_CHUNK_MINUTES = 15

# MIME types for formats that Gemini can't auto-detect (especially .m4a on Cloud Run)
MIME_TYPES = {
    '.m4a': 'audio/mp4',
    '.aac': 'audio/aac',
}


@dataclass
class TranscriptSegment:
    """A segment of transcribed text with timing and speaker info."""
    timestamp: str
    text: str
    speaker: Optional[str] = None


@dataclass
class TranscriptionResult:
    """Complete transcription result."""
    segments: list[TranscriptSegment] = field(default_factory=list)
    language: str = "unknown"
    summary: str = ""
    speaker_count: int = 0


FFMPEG_AVAILABLE = shutil.which("ffmpeg") is not None

# Chunks are re-encoded to 16 kHz mono MP3. Gemini downsamples audio to 16 kHz and
# mixes channels down to one anyway, so this loses nothing it would use and keeps
# uploads small.
CHUNK_FFMPEG_ARGS = ["-vn", "-ac", "1", "-ar", "16000", "-c:a", "libmp3lame", "-b:a", "48k"]


async def get_audio_duration_ffprobe(file_path: Path) -> Optional[float]:
    """Get audio duration with ffprobe, without blocking the event loop."""
    try:
        proc = await asyncio.create_subprocess_exec(
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(file_path),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
    except FileNotFoundError:
        return None
    try:
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=30)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        return None
    except asyncio.CancelledError:
        proc.kill()
        await proc.wait()
        raise
    if proc.returncode != 0:
        return None
    try:
        return float(stdout.decode().strip())
    except ValueError:
        return None


async def split_audio_into_chunks(file_path: Path, chunk_minutes: float = MAX_CHUNK_MINUTES) -> list[Path]:
    """Split audio into chunks of `chunk_minutes` with one streaming ffmpeg pass.

    ffmpeg runs as an asyncio subprocess, so the server keeps answering requests
    (health checks, other users' progress streams) while it works, and it never
    holds the decoded audio in memory: pydub used to load the whole recording as
    raw PCM, which for ~85 minutes came close to the container's 1 GB limit. If
    the caller is cancelled (the client went away), ffmpeg is killed and partial
    chunk files are removed.
    """
    if not FFMPEG_AVAILABLE:
        raise RuntimeError("ffmpeg is required for splitting audio")

    temp_dir = Path(tempfile.gettempdir())
    transcription_id = uuid.uuid4().hex
    prefix = f"transcribe_chunk_{transcription_id}_"
    pattern = str(temp_dir / f"{prefix}%d.mp3")

    def created_chunks() -> list[Path]:
        found = list(temp_dir.glob(f"{prefix}*.mp3"))
        return sorted(found, key=lambda p: int(p.stem[len(prefix):]))

    def remove_chunks() -> None:
        for chunk in created_chunks():
            chunk.unlink(missing_ok=True)

    proc = await asyncio.create_subprocess_exec(
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(file_path),
        *CHUNK_FFMPEG_ARGS,
        "-f", "segment", "-segment_time", f"{chunk_minutes * 60:g}",
        "-reset_timestamps", "1",
        pattern,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        _, stderr = await proc.communicate()
    except BaseException:
        # Cancelled (client disconnected) or anything else: stop ffmpeg, clean up.
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
        remove_chunks()
        raise

    if proc.returncode != 0:
        remove_chunks()
        detail = stderr.decode(errors="replace").strip()[-500:]
        raise RuntimeError(f"ffmpeg could not split the audio (exit {proc.returncode}): {detail}")

    chunks = created_chunks()
    if not chunks:
        raise RuntimeError("ffmpeg produced no audio chunks")
    return chunks


def format_timestamp_offset(timestamp_str: str, offset_minutes: int) -> str:
    """Add offset to a timestamp string (MM:SS or HH:MM:SS format)."""
    parts = timestamp_str.split(':')
    try:
        if len(parts) == 2:
            minutes, seconds = int(parts[0]), int(parts[1])
            hours = 0
        elif len(parts) == 3:
            hours, minutes, seconds = int(parts[0]), int(parts[1]), int(parts[2])
        else:
            return timestamp_str

        total_minutes = hours * 60 + minutes + offset_minutes
        hours = total_minutes // 60
        minutes = total_minutes % 60

        if hours > 0:
            return f"{hours}:{minutes:02d}:{seconds:02d}"
        else:
            return f"{minutes:02d}:{seconds:02d}"
    except (ValueError, IndexError):
        return timestamp_str


def transcribe_chunk_sync(client, file_path: Path, num_speakers: Optional[int] = None,
                          is_continuation: bool = False,
                          previous_speaker_descriptions: Optional[str] = None,
                          debug_log: Optional[callable] = None) -> tuple[list[TranscriptSegment], str, str, int, str]:
    """
    Transcribe a single audio chunk using Gemini API (synchronous).
    Returns: (segments, detected_language, summary, speaker_count, speaker_descriptions)
    """
    def log(message: str):
        print(f"[DEBUG] {message}")
        if debug_log:
            debug_log(message)

    file_ext = file_path.suffix.lower()
    mime_type = MIME_TYPES.get(file_ext)  # Only set for problematic formats

    log(f"Starting upload: {file_path.name}" + (f" (MIME: {mime_type})" if mime_type else ""))

    # Upload the audio file - only specify MIME type for formats Gemini can't auto-detect
    if mime_type:
        uploaded_file = client.files.upload(file=str(file_path), config={'mimeType': mime_type})
    else:
        uploaded_file = client.files.upload(file=str(file_path))
    log(f"Upload complete: {uploaded_file.name}")

    # Build the prompt
    speaker_hint = ""
    if num_speakers:
        speaker_hint = f"There are exactly {num_speakers} different speakers in this audio."
        log(f"Speaker hint: {speaker_hint}")

    continuation_hint = ""
    if is_continuation and previous_speaker_descriptions:
        continuation_hint = f"""IMPORTANT: This is a continuation of a longer recording.
The following speakers were identified in previous chunks - you MUST use the same speaker labels for the same voices:

{previous_speaker_descriptions}

Match voices to the speakers above based on their voice characteristics. Use the SAME speaker numbers."""
        log(f"Continuation mode: using speaker descriptions from previous chunk")

    prompt = f"""Process this audio file and generate a detailed transcription with accurate speaker diarization.

{speaker_hint}
{continuation_hint}

CRITICAL REQUIREMENTS FOR SPEAKER IDENTIFICATION:
1. Listen carefully to distinguish EACH unique voice by their characteristics:
   - Pitch (high, medium, low)
   - Tone (warm, sharp, nasal, deep, bright)
   - Speaking pace (fast, slow, measured)
   - Accent or speech patterns
   - Voice texture (smooth, gravelly, clear, breathy)
2. Even similar-sounding voices (e.g., multiple male or female speakers) MUST be distinguished - pay attention to subtle differences.
3. Label speakers consistently as "Speaker 1", "Speaker 2", etc.
4. When in doubt between two similar voices, listen for unique speech patterns or verbal habits.

OTHER REQUIREMENTS:
5. Provide accurate timestamps for each segment (Format: MM:SS).
6. Detect the primary language of the audio.
7. IMPORTANT: Create a brief summary of the conversation. The summary MUST be written in the SAME LANGUAGE as the spoken audio (e.g., if the audio is in Dutch, write the summary in Dutch; if in Spanish, write in Spanish).
8. Transcribe ALL speech accurately, preserving the original language.
9. Provide a brief description of each speaker's voice characteristics in the speaker_descriptions field.

Output the transcription with clear speaker labels and timestamps."""

    log(f"Sending prompt to Gemini API (model: {TRANSCRIBE_MODEL})...")
    log(f"Prompt length: {len(prompt)} characters")
    log("Waiting for API response (this may take 30-60 seconds)...")

    # Use structured output for consistent JSON responses
    response = client.models.generate_content(
        model=TRANSCRIBE_MODEL,
        contents=[prompt, uploaded_file],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "language": types.Schema(
                        type=types.Type.STRING,
                        description="The primary language of the audio (e.g., 'Dutch', 'English', 'nl-NL')"
                    ),
                    "summary": types.Schema(
                        type=types.Type.STRING,
                        description="A brief summary of the conversation. MUST be written in the same language as the spoken audio (e.g., Dutch audio = Dutch summary)"
                    ),
                    "speaker_count": types.Schema(
                        type=types.Type.INTEGER,
                        description="Number of distinct speakers identified in the audio"
                    ),
                    "speaker_descriptions": types.Schema(
                        type=types.Type.STRING,
                        description="Description of each speaker's voice characteristics, e.g., 'Speaker 1: Male, deep voice, slow pace. Speaker 2: Male, higher pitch, fast talker. Speaker 3: Female, warm tone.'"
                    ),
                    "segments": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(
                            type=types.Type.OBJECT,
                            properties={
                                "speaker": types.Schema(
                                    type=types.Type.STRING,
                                    description="Speaker identifier (e.g., 'Speaker 1', 'Speaker 2')"
                                ),
                                "timestamp": types.Schema(
                                    type=types.Type.STRING,
                                    description="Timestamp in MM:SS format marking when this segment starts"
                                ),
                                "text": types.Schema(
                                    type=types.Type.STRING,
                                    description="The transcribed text for this segment"
                                ),
                            },
                            required=["speaker", "timestamp", "text"],
                        ),
                    ),
                },
                required=["language", "summary", "speaker_count", "speaker_descriptions", "segments"],
            ),
        ),
    )

    log(f"API response received ({len(response.text)} characters)")
    log("Parsing JSON response...")

    # Clean up uploaded file
    try:
        client.files.delete(name=uploaded_file.name)
        log("Cleaned up uploaded file from Gemini")
    except Exception:
        pass

    # Parse the JSON response
    result = None
    try:
        result = json.loads(response.text)
        log("JSON parsed successfully")
    except json.JSONDecodeError:
        log("JSON parse failed, attempting to salvage partial JSON...")
        # Try to salvage partial JSON
        try:
            text = response.text
            if '"segments"' in text:
                last_brace = text.rfind('}')
                if last_brace > 0:
                    fixed_text = text[:last_brace + 1]
                    open_brackets = fixed_text.count('[') - fixed_text.count(']')
                    open_braces = fixed_text.count('{') - fixed_text.count('}')
                    fixed_text += ']' * open_brackets
                    fixed_text += '}' * open_braces
                    result = json.loads(fixed_text)
                    log("Partial JSON salvaged successfully")
        except json.JSONDecodeError:
            log("Partial JSON salvage failed")

    if result is None:
        # Last resort: regex extraction
        log("Using regex extraction as fallback...")
        segments = []
        segment_pattern = r'\{\s*"speaker"\s*:\s*"([^"]+)"\s*,\s*"timestamp"\s*:\s*"([^"]+)"\s*,\s*"text"\s*:\s*"((?:[^"\\]|\\.)*)"\s*\}'
        matches = re.findall(segment_pattern, response.text)
        log(f"Regex found {len(matches)} segments")

        for speaker, timestamp, text in matches:
            text = text.replace('\\"', '"').replace('\\n', '\n').replace('\\\\', '\\')
            segments.append(TranscriptSegment(timestamp=timestamp, text=text, speaker=speaker))

        lang_match = re.search(r'"language"\s*:\s*"([^"]+)"', response.text)
        summary_match = re.search(r'"summary"\s*:\s*"((?:[^"\\]|\\.)*)"', response.text)
        desc_match = re.search(r'"speaker_descriptions"\s*:\s*"((?:[^"\\]|\\.)*)"', response.text)
        detected_language = lang_match.group(1) if lang_match else "unknown"
        summary = summary_match.group(1) if summary_match else ""
        speaker_descriptions = desc_match.group(1) if desc_match else ""
        if summary:
            summary = summary.replace('\\"', '"').replace('\\n', '\n').replace('\\\\', '\\')
        if speaker_descriptions:
            speaker_descriptions = speaker_descriptions.replace('\\"', '"').replace('\\n', '\n').replace('\\\\', '\\')

        log(f"Extracted {len(segments)} segments via regex, language: {detected_language}")
        return segments, detected_language, summary, len(set(s.speaker for s in segments if s.speaker)), speaker_descriptions

    # Convert to TranscriptSegment objects
    segments = []
    for seg in result.get("segments", []):
        segments.append(TranscriptSegment(
            timestamp=seg.get("timestamp", "00:00"),
            text=seg.get("text", ""),
            speaker=seg.get("speaker")
        ))

    detected_language = result.get("language", "unknown")
    summary = result.get("summary", "")
    speaker_count = result.get("speaker_count", 0)
    speaker_descriptions = result.get("speaker_descriptions", "")

    log(f"Parsed {len(segments)} segments, language: {detected_language}, speakers: {speaker_count}")
    if speaker_descriptions:
        log(f"Speaker descriptions: {speaker_descriptions}")

    return segments, detected_language, summary, speaker_count, speaker_descriptions


# Type alias for callbacks
ProgressCallback = Optional[callable]
DebugCallback = Optional[callable]


async def transcribe_audio_with_progress(
    file_path: Path,
    num_speakers: Optional[int] = None,
    progress_callback: ProgressCallback = None,
    debug_callback: DebugCallback = None
) -> TranscriptionResult:
    """
    Transcribe audio using Gemini API with speaker diarization.
    Automatically chunks long audio files.
    Sends progress updates via callback.
    """
    # Thread-safe queue for real-time debug messages from sync code
    debug_queue = queue.Queue()

    async def report_progress(stage: str, detail: str = "", percent: int = 0):
        print(f"[PROGRESS] {percent}% - {stage}: {detail}")  # Console logging
        if progress_callback:
            await progress_callback(stage, detail, percent)

    async def report_debug(message: str):
        print(f"[DEBUG] {message}")  # Console logging
        if debug_callback:
            await debug_callback(message)

    def sync_debug_log(message: str):
        """Thread-safe debug logging from sync functions"""
        print(f"[DEBUG] {message}")
        debug_queue.put(message)

    async def drain_debug_queue():
        """Drain and send all pending debug messages"""
        while not debug_queue.empty():
            try:
                msg = debug_queue.get_nowait()
                if debug_callback:
                    await debug_callback(msg)
            except queue.Empty:
                break

    api_key = os.environ.get('GEMINI_API_KEY')
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable not set")

    await report_debug(f"Input file: {file_path.name} ({file_path.stat().st_size / 1024 / 1024:.2f} MB)")
    await report_progress("Connecting", "Initializing Gemini API...", 10)
    await report_debug("Connecting to Gemini API...")
    client = genai.Client(api_key=api_key)
    await report_debug("Gemini API client initialized")

    # Get audio duration
    await report_progress("Analyzing", "Checking audio duration...", 15)
    await report_debug("Detecting audio duration using ffprobe...")
    duration = await get_audio_duration_ffprobe(file_path)

    duration_str = ""
    if duration:
        mins = int(duration // 60)
        secs = int(duration % 60)
        duration_str = f" ({mins}:{secs:02d})"
        await report_debug(f"Audio duration: {mins}:{secs:02d} ({duration:.1f} seconds)")
    else:
        await report_debug("Could not determine audio duration")

    # Check if we need to split the audio
    duration_minutes = (duration or 0) / 60
    needs_chunking = duration_minutes > MAX_CHUNK_MINUTES and FFMPEG_AVAILABLE
    await report_debug(f"Chunking needed: {needs_chunking} (threshold: {MAX_CHUNK_MINUTES} min)")

    if needs_chunking:
        # Split and process chunks
        num_chunks = int(duration_minutes / MAX_CHUNK_MINUTES) + 1
        await report_debug(f"Splitting audio into {num_chunks} chunks of {MAX_CHUNK_MINUTES} minutes each")
        await report_progress("Splitting", f"Splitting into {num_chunks} chunks...", 20)
        chunks = await split_audio_into_chunks(file_path, MAX_CHUNK_MINUTES)
        await report_debug(f"Created {len(chunks)} chunk files")

        all_segments = []
        detected_language = "unknown"
        summaries = []
        total_speaker_count = 0
        speaker_descriptions = ""  # Track speaker descriptions across chunks

        try:
            for i, chunk_path in enumerate(chunks):
                chunk_num = i + 1
                base_percent = 25 + int((i / len(chunks)) * 65)

                await report_debug(f"--- Processing chunk {chunk_num}/{len(chunks)} ---")
                await report_progress(
                    "Transcribing",
                    f"Processing chunk {chunk_num}/{len(chunks)}...",
                    base_percent
                )

                # Run sync transcription in thread pool with periodic queue draining
                loop = asyncio.get_event_loop()

                # Create a task that periodically drains the debug queue
                async def run_with_debug_streaming():
                    future = loop.run_in_executor(
                        None,
                        lambda: transcribe_chunk_sync(
                            client, chunk_path, num_speakers,
                            is_continuation=(i > 0),
                            previous_speaker_descriptions=speaker_descriptions if i > 0 else None,
                            debug_log=sync_debug_log
                        )
                    )
                    # Poll for debug messages while waiting
                    while not future.done():
                        await drain_debug_queue()
                        await asyncio.sleep(0.1)
                    await drain_debug_queue()
                    return await future

                chunk_segments, chunk_lang, chunk_summary, chunk_speakers, chunk_descriptions = await run_with_debug_streaming()

                if i == 0 and chunk_lang != "unknown":
                    detected_language = chunk_lang

                # Save speaker descriptions from first chunk to use in subsequent chunks
                if i == 0 and chunk_descriptions:
                    speaker_descriptions = chunk_descriptions

                if chunk_summary:
                    summaries.append(chunk_summary)

                total_speaker_count = max(total_speaker_count, chunk_speakers)

                # Adjust timestamps for chunk offset
                offset_minutes = i * MAX_CHUNK_MINUTES
                for seg in chunk_segments:
                    seg.timestamp = format_timestamp_offset(seg.timestamp, offset_minutes)
                    all_segments.append(seg)

                await report_progress(
                    "Transcribing",
                    f"Chunk {chunk_num}/{len(chunks)} complete - {len(chunk_segments)} segments",
                    base_percent + 10
                )

        finally:
            # Clean up chunk files
            for chunk_path in chunks:
                try:
                    chunk_path.unlink()
                except Exception:
                    pass

        await report_progress("Finalizing", "Combining results...", 95)
        combined_summary = " ".join(summaries) if summaries else ""

        await report_progress("Complete", f"Transcribed {len(all_segments)} segments", 100)

        return TranscriptionResult(
            segments=all_segments,
            language=detected_language,
            summary=combined_summary,
            speaker_count=total_speaker_count
        )

    else:
        # Process single file
        await report_debug("Processing as single file (no chunking needed)")
        await report_progress("Uploading", f"Sending audio to Gemini{duration_str}...", 25)

        await report_progress("Transcribing", "AI is processing audio (this may take a minute)...", 40)

        # Run sync transcription in thread pool with periodic queue draining
        loop = asyncio.get_event_loop()

        async def run_with_debug_streaming():
            future = loop.run_in_executor(
                None,
                lambda: transcribe_chunk_sync(client, file_path, num_speakers, False, None, sync_debug_log)
            )
            # Poll for debug messages while waiting
            while not future.done():
                await drain_debug_queue()
                await asyncio.sleep(0.1)
            await drain_debug_queue()
            return await future

        segments, detected_language, summary, speaker_count, _ = await run_with_debug_streaming()

        await report_progress("Complete", f"Transcribed {len(segments)} segments from {speaker_count} speakers", 100)

        return TranscriptionResult(
            segments=segments,
            language=detected_language,
            summary=summary,
            speaker_count=speaker_count
        )


# Keep old function for backwards compatibility
async def transcribe_audio(file_path: Path, num_speakers: Optional[int] = None) -> TranscriptionResult:
    """Transcribe audio without progress updates."""
    return await transcribe_audio_with_progress(file_path, num_speakers, None)
