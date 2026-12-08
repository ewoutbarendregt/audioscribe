import asyncio
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import transcriber

HAVE_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def make_audio(path: Path, seconds: int) -> Path:
    """Write a stereo 44.1 kHz AAC (.m4a) test file of the given length."""
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=44100:duration={seconds}",
         "-ac", "2", "-c:a", "aac", "-b:a", "64k", str(path)],
        check=True,
    )
    return path


def probe_duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        check=True, capture_output=True, text=True,
    )
    return float(out.stdout.strip())


def running_ffmpeg() -> list[str]:
    """Command lines of live ffmpeg processes writing chunks (Linux /proc)."""
    found = []
    for cmdline in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = cmdline.read_bytes().split(b"\0")
        except OSError:
            continue
        if args and args[0].endswith(b"ffmpeg") and any(b"transcribe_chunk_" in a for a in args):
            found.append(b" ".join(args).decode(errors="replace"))
    return found


@unittest.skipUnless(HAVE_FFMPEG, "ffmpeg/ffprobe not installed")
class SplitAudioTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.chunk_dir = self.tmp / "chunks"
        self.chunk_dir.mkdir()
        patcher = patch.object(transcriber.tempfile, "gettempdir", return_value=str(self.chunk_dir))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self._tmp.cleanup)

    async def test_splits_into_ordered_chunks_of_the_right_length(self):
        src = make_audio(self.tmp / "in.m4a", 50)
        chunks = await transcriber.split_audio_into_chunks(src, chunk_minutes=20 / 60)

        self.assertEqual([c.name[-6:] for c in chunks], ["_0.mp3", "_1.mp3", "_2.mp3"])
        durations = [probe_duration(c) for c in chunks]
        self.assertAlmostEqual(durations[0], 20, delta=0.5)
        self.assertAlmostEqual(durations[1], 20, delta=0.5)
        self.assertAlmostEqual(durations[2], 10, delta=0.5)
        self.assertAlmostEqual(sum(durations), 50, delta=0.5)

    async def test_duration_probe(self):
        src = make_audio(self.tmp / "in.m4a", 12)
        self.assertAlmostEqual(await transcriber.get_audio_duration_ffprobe(src), 12, delta=0.2)
        self.assertIsNone(await transcriber.get_audio_duration_ffprobe(self.tmp / "missing.m4a"))

    async def test_concurrent_transcriptions_use_distinct_chunk_paths(self):
        src = make_audio(self.tmp / "in.m4a", 25)
        first, second = await asyncio.gather(
            transcriber.split_audio_into_chunks(src, chunk_minutes=10 / 60),
            transcriber.split_audio_into_chunks(src, chunk_minutes=10 / 60),
        )
        self.assertEqual(len(first), 3)
        self.assertTrue(set(first).isdisjoint(second))

    async def test_event_loop_stays_responsive_while_splitting(self):
        # The production bug: splitting an 85-minute file blocked the event loop
        # for minutes, so health checks and every other request hung.
        src = make_audio(self.tmp / "long.m4a", 40 * 60)
        gaps = []

        async def ticker():
            last = time.monotonic()
            while True:
                await asyncio.sleep(0.05)
                now = time.monotonic()
                gaps.append(now - last)
                last = now

        tick = asyncio.create_task(ticker())
        started = time.monotonic()
        chunks = await transcriber.split_audio_into_chunks(src, chunk_minutes=15)
        elapsed = time.monotonic() - started
        tick.cancel()

        self.assertEqual(len(chunks), 3)
        self.assertGreater(len(gaps), 3, "split finished too fast to measure")
        self.assertLess(max(gaps), 0.5, f"event loop blocked for {max(gaps):.2f}s (split took {elapsed:.1f}s)")

    async def test_cancel_kills_ffmpeg_and_removes_partial_chunks(self):
        src = make_audio(self.tmp / "long.m4a", 40 * 60)
        task = asyncio.create_task(transcriber.split_audio_into_chunks(src, chunk_minutes=1))
        # Wait until ffmpeg has written at least one chunk, then cancel.
        for _ in range(200):
            await asyncio.sleep(0.02)
            if any(self.chunk_dir.iterdir()):
                break
        self.assertTrue(any(self.chunk_dir.iterdir()), "ffmpeg never started writing")
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(list(self.chunk_dir.iterdir()), [])
        self.assertEqual(running_ffmpeg(), [], "ffmpeg still running after cancel")

    async def test_unreadable_input_raises_and_leaves_no_files(self):
        bad = self.tmp / "bad.m4a"
        bad.write_bytes(b"this is not audio")
        with self.assertRaises(RuntimeError):
            await transcriber.split_audio_into_chunks(bad, chunk_minutes=1)
        self.assertEqual(list(self.chunk_dir.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
