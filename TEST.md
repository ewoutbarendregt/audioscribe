# TEST

Test strategy, prompts, and coverage status. Source of truth for testing.

## Local preview
- Launch config: `.claude/launch.json` → `audioscribe` server on port 8088
  (`venv/bin/python -m uvicorn main:app --app-dir audioscribe`).
- A `GEMINI_API_KEY` is required for real transcription/summarization/live. Without it,
  the UI renders and `summarize-live` with empty segments returns `{blocks:[]}`, but
  Gemini-backed calls return 500.

## Verified (2026-06-14, dummy key)
- ✅ All routes register; `/health` reports v1.5.0; CSP header includes Google Fonts +
  `ws:`/`wss:`.
- ✅ `POST /api/summarize-live` empty segments → `{"title":...,"blocks":[]}`.
- ✅ Frontend renders with zero console errors: Home, Live, Review, Listening sheet.
- ✅ Karaoke highlight advances word-by-word; active card shows amber bar/border.
- ✅ Review cards: summary numbering, action owner/due chips, agreed/revised badges,
  progress bar, transport bar.

## NOT yet verified (needs real GEMINI_API_KEY, ideally on the VPS)
- ⬜ Upload → `/api/transcribe` (SSE) → `/api/summarize-live` end-to-end.
- ⬜ Live mic capture → `WS /api/live-record` → Gemini Live transcription stream.
- ⬜ Assistant audio reply playback (24kHz PCM) when directly addressed.
- ⬜ Object → mic capture → `/api/amend-summary` revision quality.
- ⬜ Same-language summary for non-English audio.

## Unit tests (run inside the image: ffmpeg is not installed on the Mac)
```bash
docker buildx build --platform linux/amd64 --load -t audioscribe-test:new .
docker run --rm --platform linux/amd64 -v "$PWD/test_transcriber.py:/app/test_transcriber.py:ro" -v "$PWD/test_auth.py:/app/test_auth.py:ro" -e GEMINI_API_KEY=dummy audioscribe-test:new python -m unittest -v test_transcriber test_auth
```
`test_transcriber` needs ffmpeg and skips without it. It covers chunk count/length and
order, concurrent splits, the event loop staying responsive during a 40-min split (BUG-008),
cancel killing ffmpeg and removing partial chunks, and unreadable input.

## Verified (2026-12-08, v1.5.3, dummy key)
- ✅ Unit tests 9/9 in the linux/amd64 image.
- ✅ Long-upload benchmark, `--memory 1g` like prod, 85-min 42 MB 48 kHz stereo m4a,
  `/health` probed every ~0.5 s: v1.5.2 OOM-killed mid-split (stream ended after
  "Starting"); v1.5.3 peak 170 MB, max `/health` 4 ms, 6 chunks, then the expected
  invalid-key error from Gemini.
- ✅ Disconnect mid-split: ffmpeg killed, upload and chunk files removed from `/tmp`.
- ✅ Frontend `streamSSE`: progress-only stream → "Connection lost" error; empty result
  still resolves; error event still rejects.
- ✅ Real-Gemini end-to-end on staging with a 21-min two-voice file (macOS `say`, looped,
  posted from inside the container): 2 chunks, 213 segments, 97 s, `/health` ≤ 73 ms,
  speakers consistent across the chunk boundary, timestamps offset correctly.

## Manual test prompts
1. Upload a short multi-speaker MP3 → expect Transcribing… → Review with summary points
   + action items; play-aloud reads them with karaoke.
2. Record live, speak a few sentences, Stop & summarize → expect transcript turns and a
   structured summary.
3. On Review, Interrupt on an action item, speak/type "make Semir the owner, due next
   Tuesday" → expect that item rewritten with the new owner/due and a "Revised" badge.
