# DOCUMENTATION

Auto-updated by agents as they work. Newest entries first.

## [2026-11-24] — First AudioScribe deploy to staging on drmelfi-vps (v1.5.2)

**Session**: claude/docs/log-staging-deploy
**Changed**: DOCUMENTATION.md
**Summary**: Trustable staging moved to drmelfi-vps (Contabo, 5.189.167.22; SSH alias
`trustable-staging`). Created `/opt/trustable/audioscribe.env` there from the prod file (same Gemini
key, `ALLOWED_EMAILS` and Resend mail settings, new `API_TOKEN`), then ran `./deploy.sh staging --yes`
from `origin/master` (`ab0ec4c`). The container came up healthy with a new, empty
`audioscribe_data` volume, the run ended with `REMOTE-DEPLOY-OK`, and
`https://staging.trustable.nl/projects/audioscribe/` and `/health` return 200 (`1.5.2`).
**Prompts used**: "deploy audioscribe to staging too"

## [2026-12-08] — Release 1.5.3 to prod

**Session**: claude/docs/log-1.5.3-prod
**Changed**: DOCUMENTATION.md
**Summary**: Checked prod was idle (no transcription running, `/tmp` empty), then ran
`./deploy.sh prod --yes` from `origin/master` (`4e7c916`) to `trustable-contabo`:
`REMOTE-DEPLOY-OK`, container healthy on `v1.5.3`. The public `/health` reports `1.5.3`, the served
page has the new "connection lost" handling, `audioscribe_data` is still mounted at `/data`, ffmpeg
is present, memory at rest 67 MB of 1 GB. Compose again warned about the hand-made
`trustable_proxy` network and `trustable_audioscribe_data` volume (harmless). Staging and prod both
run 1.5.3. Rollback: `./deploy.sh prod --ref 4e7c916~1` is the docs merge, so use
`--ref 702c179` (last 1.5.2 master commit).
**Prompts used**: "Ja, deploy naar prod"

## [2026-12-08] — Release 1.5.3 to staging, real-Gemini long-file test

**Session**: claude/docs/log-1.5.3-staging
**Changed**: DOCUMENTATION.md, TEST.md
**Summary**: Merged PR #6 and ran `./deploy.sh staging --yes` from `origin/master` (`417614b`):
`REMOTE-DEPLOY-OK`, staging runs `v1.5.3` and is healthy. Then, inside the staging container
(its own key and `API_TOKEN`), posted a 21-minute two-voice test meeting (macOS `say`, Daniel +
Karen, a 47 s dialogue looped) to `/api/transcribe`: 2 chunks, 213 segments in 97 s,
`/health` max 73 ms throughout, 4 SSE keepalives. Speakers stay consistent across the 15:00 chunk
boundary and the offset timestamps line up with the loop. Test files removed from the container
afterwards. Prod still runs 1.5.2.
**Prompts used**: "Ja, merge en deploy"

## [2026-12-08] — Fix: long uploads froze prod (non-blocking ffmpeg split, v1.5.3)

**Session**: claude/fix/nonblocking-audio-split
**Changed**: transcriber.py, main.py, static/index.html, requirements.txt, test_transcriber.py, BUGS.md, BUILD.md, TEST.md, DOCUMENTATION.md
**Summary**: Prod logs showed an 85-minute upload freezing the whole server while pydub split
it on the event loop, close to the 1 GB memory limit (BUG-008). Chunking now runs one
streaming `ffmpeg -f segment` pass as an asyncio subprocess (16 kHz mono MP3 chunks, the
resolution Gemini uses anyway), ffprobe runs async, `/api/transcribe` cancels the job when
the client disconnects and sends SSE keepalives, and the frontend errors out when the stream
closes without a result. pydub removed from requirements. Bumped `APP_VERSION` to 1.5.3.
Tested in the linux/amd64 image with `--memory 1g` and an 85-minute 42 MB file: v1.5.2 was
OOM-killed mid-split; v1.5.3 peaked at 170 MB with `/health` answering in <5 ms throughout,
split into 6 chunks, and cleaned up ffmpeg + temp files on a mid-split disconnect. Not yet
deployed; a real-Gemini end-to-end run is still to do on staging.
Also found: `trustable-vps` and `trustable-contabo` are the same host (144.91.87.103),
as users `trustable` (no docker access) and `deploy`.
**Prompts used**: "processing van een audiofile lijkt niet te werken op productie, kun je eens kijken wat er mis gaat" / "ja, maak de fix en test het"

## [2026-11-24] — First AudioScribe deploy to Contabo prod (v1.5.2)

**Session**: claude/docs/log-contabo-prod-deploy
**Changed**: DOCUMENTATION.md
**Summary**: Merged PR #3 and ran `./deploy.sh prod --yes` from `origin/master` (`deb535a`) to
`trustable-contabo`. The image went over via `docker save | ssh docker load`, the container was
recreated and became healthy, and the run ended with `REMOTE-DEPLOY-OK`. It runs
`audioscribe:v1.5.2` (same version as before, rebuilt), the public `/health` reports `1.5.2`,
`audioscribe_data` is still mounted at `/data`, and the user table is intact. Compose warned that
the `trustable_proxy` network and `trustable_audioscribe_data` volume "were not created by compose"
(they were created by hand during the Hetzner→Contabo move); harmless.
**Prompts used**: "merge it and deploy to prod"

## [2026-11-24] — deploy.sh: local deploy to Contabo prod, no registry, file-based server steps

**Session**: claude/chore/local-deploy-contabo
**Changed**: deploy.sh, README.md, BUGS.md, DOCUMENTATION.md
**Summary**: Prod moved from Hetzner (`trustable-prod`) to the Contabo VPS
(`trustable-contabo`, 144.91.87.103), so `deploy.sh prod` now targets that alias
(override: `PROD_SSH_HOST`); staging is unchanged. Deploys run from Ewout's Mac only —
the repo has no GitHub Actions workflows. Modelled on trustable.nl's `scripts/deploy.sh`:
builds from a clean worktree of `--ref` (default `origin/master`, tag `v<APP_VERSION>` of
that ref, `TAG=` removed), `docker buildx --load` for linux/amd64, ships with
`docker save | gzip | ssh docker load` (no GHCR push/pull), uploads the server steps to
`/opt/trustable/.deploy/audioscribe-remote.sh` and runs them with `ssh -n`, requires
`REMOTE-DEPLOY-OK` and verifies the running tag; adds `--dry-run`, a confirmation prompt
(`--yes` skips it), a healthy-wait and one multiplexed ssh connection per host (Contabo's
sshd resets connection bursts). Server layout on Contabo checked read-only: same
`/opt/trustable` paths, overlay identical, `.env` has `AUDIOSCRIBE_IMAGE_TAG=v1.5.2`.
Also fixed the README key-rotation command, which left out the compose overlay (BUG-006).
No APP_VERSION bump: the app code is unchanged.
**Prompts used**: "Make AudioScribe's local deploy target the new Contabo production server and remove any remaining GitHub Actions deploy dependency." (task from the coordinating session)

## [2026-10-23] — Release 1.5.2 to prod

**Session**: claude/docs/log-1.5.2-prod
**Changed**: DOCUMENTATION.md
**Summary**: Deployed v1.5.2 with `./deploy.sh prod`. The host pull was again denied
by GHCR, so the image was copied over with the docker save/load fallback. The public
`/health` reports `1.5.2` and the served page has the new export naming. Staging and
prod both run 1.5.2. The old 1.5.1 image was pruned from prod. To roll back, deploy
from a checkout of the 1.5.1 commit (`30ef19f`): `deploy.sh` always rebuilds from the
working tree, so setting only `TAG=v1.5.1` would push today's code under the old tag.
**Prompts used**: "Deploy 1.5.2 to prod with deploy.sh"

## [2026-10-23] — Release 1.5.2 to staging

**Session**: claude/chore/release-1.5.2
**Changed**: main.py, DOCUMENTATION.md
**Summary**: Bumped `APP_VERSION` 1.5.1 → 1.5.2 so the export-filename change ships
under a new immutable tag instead of overwriting `v1.5.1` (which prod runs). Deployed
with `./deploy.sh staging`: the host pull worked, `/health` reports `1.5.2` and the
container is healthy. Prod is still on 1.5.1.
**Prompts used**: "Deploy this to staging with deploy.sh"

## [2026-10-23] — Name exported transcript/summary after the uploaded file

**Session**: claude/feat/output-filenames-match-input
**Changed**: static/index.html, FEATURES.md, DOCUMENTATION.md
**Summary**: Exports were always saved as `transcript.txt` / `summary.txt`. For an
uploaded file they now take its base name: `20261019 ewout-alex.m4a` →
`20261019 ewout-alex.txt` and `20261019 ewout-alex-summary.txt`. Live recordings have
no source file and keep the generic names.
**Prompts used**: "I want the outputfiles to have the same name as the input file, e.g. the name of the transcript file for '20261019 ewout-alex.m4a' must become '20261019 ewout-alex.txt' and the summary '20261019 ewout-alex-summary.txt'"

## [2026-10-23] — deploy.sh: fall back to docker save/load when the host cannot pull

**Session**: claude/fix/bump-fastapi-starlette-multipart
**Changed**: deploy.sh, README.md, DOCUMENTATION.md
**Summary**: Deploying v1.5.1 to prod failed at `compose pull` with `error from
registry: denied` — prod's GHCR login (left over from trustable's CI) cannot read the
audioscribe package; staging's can. `deploy_to_host` now checks `audioscribe.env`
first, tries the pull on the host, and on failure pulls the image locally for
`$PLATFORM` and streams it over SSH (`docker save | gzip | ssh … docker load`), then
starts it with `up -d --pull never`. Tested against prod: pull denied → image loaded
→ running container left untouched (same image), health `1.5.1`.
**Prompts used**: "Pas deploy.sh aan: als de pull op de host faalt, kopieer het image via docker save/load vanaf de Mac."

## [2026-10-23] — Security: bump FastAPI/Starlette/python-multipart, pin image tag (v1.5.1)

**Session**: claude/fix/bump-fastapi-starlette-multipart
**Changed**: requirements.txt, main.py, deploy.sh, README.md, DOCUMENTATION.md
**Summary**: Security review of the Trustable VPSes found the running image on
starlette 0.41.3 (14 advisories) and python-multipart 0.0.19 (12 advisories, mostly
DoS in multipart/header parsing). Multipart bodies are parsed before `require_auth`
runs, so the email login does not shield `/api/transcribe` from these. Bumped
fastapi 0.115.6 → 0.161.1, pinned starlette 1.9.0 and python-multipart 0.0.32;
pip-audit on the built image now reports no known vulnerabilities. `deploy.sh` now
deploys `v<APP_VERSION>` by default, refuses `latest`, and records the tag in
`/opt/trustable/.env` so the container can no longer silently drift to `:latest`.
Verified in a local container: unit tests (4/4), `/health`, index, 401 without auth,
authenticated upload streams SSE progress, form validation (422 on `speakers=99`).
Note: FastAPI warns that `@app.on_event("startup")` is deprecated (still works);
moving to a lifespan handler is a follow-up.
**Prompts used**: "Ja, werk FastAPI/starlette/python-multipart bij in ~/src/audioscribe, test het en zet een vaste image-tag in plaats van :latest."

## [2026-08-19] — Local user store + "not registered" support screen

**Session**: claude/feat/user-store-support
**Changed**: auth.py, main.py, static/index.html, README.md, deploy.sh, FEATURES.md
**Summary**: A code was only ever sent to an address in `ALLOWED_EMAILS`, but everyone
else got `{ok:true}` and a code field, so an unregistered person sat waiting for mail
that would never arrive. Two changes: the allowlist moved from an env var into a `users`
table in the existing SQLite DB, and unknown addresses are now told so and pointed at
`SUPPORT_EMAIL` (default support@trustable.nl).

`users` is seeded from `ALLOWED_EMAILS` **only while the table is empty**, so the switch
is invisible on the running deployment and a removal can't be resurrected by the next
restart. A CLI in `auth.py` (`list` / `add` / `remove`, run via `compose exec`) manages it
with no redeploy. `remove` also deletes that person's sessions and pending code, so
revocation is immediate rather than waiting out a 30-day cookie.

`request-otp` now returns `{ok:false, reason:"unknown_email", support_email}` for an
unregistered address. **This deliberately gives up the anti-enumeration property** the
endpoint used to have — a prober can now discover which addresses have access, bounded
by the existing 5/hour per-IP limit. Accepted as a trade for a usable dead-end message
on a small internal tool; recorded here because it was previously a considered decision
in the other direction.

Frontend gains a third login step (`unknown`) rendering a support panel plus a
"Request access" mailto with the attempted address prefilled. `resendCode` handles the
same response, so access revoked between the two steps lands on the support screen
instead of failing silently. The mailto target is left unencoded — some clients mishandle
a percent-encoded `to:`.

**Verified locally**: seeding, case-folding, seed-not-reapplied-after-removal, CLI
add/remove/list/duplicate/missing, unknown → `{ok:false}`, known → code → session, and
revoking a signed-in user immediately 401s their existing cookie. In the browser:
unknown address renders the support screen with a correct mailto, known address reaches
the code field and signs in, session cookie invisible to JS.

**Prompts used**:
- "ok the OTP works! now I want the system to only send an OTP when the email address
  was found in a local store. If the email address was not found, the user may send a
  request to support@trustable.nl."

## [2026-08-19] — Deployed the email sign-in to staging (it had never shipped)

**Session**: claude/ops/deploy-auth-staging
**Changed**: BUGS.md, DOCUMENTATION.md (no application code)
**Summary**: The sign-in feature was reported missing on staging. It was not a code
defect — the work merged to master on 2026-06-14 but `./deploy.sh staging` was never run,
so the VPS was still serving the pre-auth image from that date (`/health` still returned
`api_key_configured`, `/api/auth/me` 404'd). Deploying it surfaced a second problem: the
GHCR push was denied because the local classic PAT had expired (GitHub returned 401 on
`/user`, so it was dead rather than under-scoped). After re-authenticating `docker login
ghcr.io` on the dev machine, `./deploy.sh staging` completed: image pushed, overlay
scp'd, `trustable_audioscribe_data` volume created, container recreated healthy.

**Verified on staging**: `/health` no longer leaks `api_key_configured`; `/api/auth/me`
401s; anonymous `POST /api/transcribe` 401s (fail-closed confirmed in production
conditions); a non-allowlisted address gets `{ok:true}` with no mail sent and only a
"non-allowlisted" log line; `Auth database ready at /data/audioscribe.db`; the sign-in
screen renders in the browser in place of the old `window.prompt`.

**Not yet exercised**: a real SMTP send. Resend credentials are configured on staging but
no code has been emailed, so `MAIL_FROM=audioscribe@trustable.nl` is still unproven —
if trustable.nl is not a verified Resend domain, `request-otp` will 502.

**Prompts used**:
- "I was expecting a login feature on staging, but I dont see it"

## [2026-06-14] — Email one-time-code sign-in (replaces the API-token prompt)

**Session**: claude/feat/email-otp-auth
**Changed**: auth.py (new), main.py, static/index.html, Dockerfile, deploy.sh,
docker-compose.audioscribe.yml (new), README.md, FEATURES.md
**Summary**: Opening the app on a second laptop popped a raw `window.prompt` for an API
token — bad UX and weak security (one static shared secret in `localStorage`, sent as a
query param on the WebSocket so it landed in Caddy logs, and the app was **fully open**
whenever `API_TOKEN` was unset). Replaced with a proper sign-in.

**SSO decision**: trustable's cookie is scoped `domain=.trustable.nl, path=/`, so it
already reaches `/projects/audioscribe/*`, and trustable's `api` is on the same Docker
network — Caddy `forward_auth` would have worked. Rejected: trustable's login gates on an
admin/customer allowlist in its Postgres, so every Audioscribe user would need to be
provisioned there, and the gate would live in trustable's Caddyfile. Audioscribe is only
*hosted* under that domain, so it keeps its own gate and stays portable.

New `auth.py`: SQLite at `DATA_DIR/audioscribe.db` with `otp_codes` + `sessions`. Both
codes and session tokens are stored **sha256-hashed**, so a leaked DB can't be replayed.
6-digit codes, 10-min TTL, single-use, 5-attempt cap; sessions 30 days. Mail goes over
stdlib `smtplib` to Resend SMTP (no new dependency); with SMTP unset the code is logged
instead, which is how the flow was tested locally.

Endpoints: `request-otp` (always returns `{ok:true}` so the allowlist can't be probed;
5/hour rate limit), `verify-otp` (sets the httpOnly cookie), `me`, `logout`.
`require_token` → `require_auth`: session cookie **or** legacy `Bearer API_TOKEN`, now
using `secrets.compare_digest` and **failing closed** when neither is present. The
WebSocket authenticates from the cookie on the handshake — no secret in the URL at all.
`/health` no longer reports `api_key_configured`.

Frontend: new two-step login screen in the existing dark-warm design (email → 6-digit
code, autofocus, Enter-to-submit, auto-submit on the 6th digit, resend). Deleted
`promptForToken`/`TOKEN_KEY`/`authHeaders`; every fetch now sends `credentials:
'same-origin'` and any 401 bounces to the login screen. Added "Signed in as … · Sign out".

Storage is a named volume declared in a new `docker-compose.audioscribe.yml` **overlay**
shipped by `deploy.sh`, rather than in trustable's `docker-compose.yml` — that file is
scp'd (and overwritten) by trustable's own deploy workflow, so a change there would only
reach the VPS on trustable's next deploy and would put Audioscribe config in an unrelated
repo.

Verified locally end-to-end: fail-closed 401s, silent allowlist, wrong/expired/reused code
rejected, 5-attempt cap, hashes-not-plaintext at rest, legacy bearer still working, logout
invalidating the session; and in a real browser: full login, cookie invisible to JS,
empty localStorage, WebSocket opening on the cookie alone, session surviving reload.

**Prompts used**:
- "when I try to use the app on a different laptop, I get this message … we need to
  secure the app behind a password. Since the app is deployed under
  trustable.nl/projects/audioscribe, could we use the same authentication mechanism we
  use for the trustable website, or do we require the user to login separately. other
  than the hosting location there is no relationship between trustable and the app"
- "I have a trustable email provider and we can also use resend"

## [2026-06-14] — Near-real-time live transcript (faster diarization)

**Session**: claude/feat/live-transcript-realtime
**Changed**: main.py, static/index.html
**Summary**: After the stall fix, the whole recording was processed but live text barely
appeared during recording. Diagnosed via acoustic test (spoke into the mic through the
Mac speakers + browser instrumentation): the Live API instant caption is sparse/unreliable
in-browser (only ~2 fragments for 12s — likely the worklet's no-filter downsampling
aliases the audio, which the streaming ASR handles poorly while the batch diarizer is
robust to it), and the diarized transcript — though correct — only updated ~every 11s.
Fixes: (1) disable thinking on the diarization call (`ThinkingConfig(thinking_budget=0)`,
~2.5s→~1.7s); (2) tighten the diarize loop (sleep 1.5s, 1.5s new-audio threshold) → turns
now append ~every 3-4s; (3) mirror the latest diarized turn into the caption box so recent
text is always visible. Verified in the real browser with real speech: updates at
5.6/8.6/11.7/15.4/19.4s…, transcript box populated, caption shows recent text.

**Prompts used**:
- "the entire audio was processed but the live transcription was not showing in the text
  box. the interpreted texts must be appended to the recording as they become available in
  real time"

## [2026-06-14] — Fix: live recording stalled after ~1s (worklet socket flood)

**Session**: master (hotfix — committed directly; should have branched)
**Changed**: static/index.html, main.py
**Summary**: Live recording broke ~1s into real speech. Root cause: the AudioWorklet
posted every 128-sample render quantum (~375 tiny WebSocket frames/sec), each awaiting
`session.send_realtime_input` server-side; the read loop fell behind and the socket
stalled. Fix: the worklet now accumulates and emits ~250ms chunks (~4 frames/sec of
~8KB), matching the cadence proven in testing (verified in the real browser: 375/s → 4/s,
WS stays open). Backend hardening: a `gone` flag + `safe_send` (checks `WebSocketState`)
so nothing is sent after close; the final diarization runs only on an explicit client
stop (not on disconnect); the caption relay stops once the client is gone — fixes the
"Unexpected ASGI message 'websocket.send' after 'websocket.close'" error seen in logs.
Client also now surfaces an unexpected WS drop (shows code, pauses) instead of freezing.
Diagnosis ruled out: Caddy WS upgrade (fine), the model talking back (stays silent on
real speech), and the connection path (Python client holds 30s+).

**Prompts used**:
- "the recording starts correctly, but breaks off after 1 second."

## [2026-06-14] — Live meeting diarization (speaker-labelled live transcript)

**Session**: claude/feat/live-diarization
**Changed**: main.py, static/index.html, BUGS.md, FEATURES.md, TEST.md
**Summary**: Live meetings are now diarized (BUG-001 fixed). The Gemini Live API only
returns a flat input transcript, so `live_record` now ALSO buffers the raw PCM and a
background loop re-transcribes the full buffer every ~6s with `gemini-3.5-flash` (`_diarize_pcm`,
inline audio < ~6 min else Files API), emitting `diarized_transcript` events with
`Speaker 1/2/…` + mm:ss timestamps. Re-running on the whole buffer keeps speaker labels
self-consistent across updates. The Live session is kept only for the instant flat
caption (immediate feedback while speaking). Stop is now a handshake: client sends
`{"type":"stop"}` → server runs a final authoritative diarization → emits it + a `final`
event → client summarizes from the diarized turns. Client: `handleLiveMessage` handles
`diarized_transcript`/`final`, no longer commits flat "Speaker" turns; `stopAndSummarize`
awaits `waitForFinalDiarization()` (30s timeout). Researched/validated against the real
API: enumerated all 5 Live models (none diarize input transcription natively; 3.1-live
only does AUDIO out); batch `gemini-3.5-flash` diarizes a 2-speaker sample perfectly;
end-to-end live test showed an interim diarized update at +11s and a correct 3-turn final.
See BUG-003 for the long-meeting full-buffer-cost limitation.

**Prompts used**:
- "we do need diarization for the live meetings as well, which must be possible with the
  latest Gemini API's. please research further until you have a solution"

## [2026-06-14] — Fix: live transcription empty (wrong Live model)

**Session**: claude/fix/live-model-transcription
**Changed**: main.py, BUGS.md
**Summary**: Live recording showed no transcript as you spoke. Root cause: the earlier
"latest models everywhere" change set `LIVE_MODEL = gemini-3.1-flash-live-preview`, which
only supports AUDIO output and emits NO input-audio transcription — so `user_transcript`
events never fired. Verified by streaming real 16kHz speech PCM straight to the Live API:
`gemini-3.1-flash-live-preview` → `''`; `gemini-2.5-flash-native-audio-latest` →
"Hello, this is a test of the live transcription system." (and 3.1 rejects TEXT modality
entirely: 1007 "response modalities (TEXT) is not supported"). Reverted `LIVE_MODEL` to
`gemini-2.5-flash-native-audio-latest` — the only Live line that transcribes input. The
WebSocket path itself (app + Caddy proxy upgrade) was confirmed healthy during diagnosis.
Text/summarize/upload-transcription stay on `gemini-3.5-flash`.

**Prompts used**:
- "for the live conversation transcription: when I hit record, no text is being shown in
  the text box as I speak"

## [2026-06-14] — Upload review is a read-only document (no live-confirm controls)

**Session**: claude/feat/upload-document-review
**Changed**: static/index.html, FEATURES.md
**Summary**: The Review screen previously rendered identically for both sources, so a
pre-recorded **upload** inherited the whole live-meeting apparatus — the floating
read-aloud transport bar (play/Interrupt/speed/language), per-item Agree / Object & revise
buttons, the "confirm with the room" framing, the confirmed-count chip and progress bar —
none of which make sense when there's no room to read back to. Per user decision, the
upload review is now a clean document: a `doc = S.source === 'upload'` flag gates all of
that off. Upload shows H1 "Summary & transcript" + "Transcribed from <file>", then the
prose Summary, "Key points" (not "…to confirm"), action items, and the full diarized
transcript; cards are static (no jump/karaoke/agree/object) and full-brightness; exports
remain available in the transcript-panel header. The live flow is unchanged (transport,
Interrupt, agree/object, confirm chip all intact — verified).

**Prompts used**:
- "why am I seeing the button controls at the bottom of the page when I am reviewing a
  pre-recorded audio session?" → chose "Document, no controls"

## [2026-06-14] — Complete conversation summary above the points

**Session**: claude/feat/conversation-overview
**Changed**: main.py, static/index.html, FEATURES.md
**Summary**: Added a complete prose summary of the conversation at the top of the Review
screen, above the points to confirm. `/api/summarize-live` now also returns an `overview`
field (added to the structured schema + prompt as a required 1-3 paragraph narrative). The
frontend stores `S.overview` and renders it in a "Summary" card (Newsreader serif,
paragraph-split) above the point cards; when an overview is present the point-cards header
is relabelled "Key points to confirm" to disambiguate from the prose summary. Resets with
each new upload / live summarize / home.

**Prompts used**:
- "for the upload functionality ... I would like to see a complete summary of the
  conversation appearing above the points to agree on"

## [2026-06-14] — Transcription activity log + latest Gemini models everywhere

**Session**: claude/feat/transcription-activity-log (+ claude/chore/latest-gemini-models)
**Changed**: static/index.html, transcriber.py, main.py, FEATURES.md
**Summary**: (1) Added a small scrollable (~3-line) "Activity" log to the Review loading
state. The `/api/transcribe` SSE stream already emitted `progress` and `debug` events; the
frontend now captures both into `S.log`, renders them in a fixed-height monospace box
(id `asLog`) that auto-scrolls to the newest line, and resets it per run. Surfaces exactly
what the system is doing during upload transcription (connect, duration check, chunking,
upload, model call, segment count). (2) Moved every Gemini call to the latest model line —
verified available models against the live API: `transcriber.py` transcription
`gemini-2.5-flash` → `gemini-3.5-flash` (new `TRANSCRIBE_MODEL`); live conversation
`gemini-2.5-flash-native-audio-latest` → `gemini-3.1-flash-live-preview` (latest 3.x Live
model; there is no 3.x native-audio model — confirmed the new model accepts our
LiveConnectConfig). Summarize/amend were already on `gemini-3.5-flash`. No `2.5` refs left.

**Prompts used**:
- "why did it call gemini 2.5 flash, we need to be calling the latest gemini api's everywhere"
- "during the transcription of an uploaded audiofile, i need to be able to see what the
  system is doing, show a small section of 3 lines with the log (scrollable)"

## [2026-06-14] — Restore diarized transcript view + fix stale service worker

**Session**: claude/fix/restore-diarized-transcript
**Changed**: static/index.html, static/sw.js
**Summary**: Fixed two regressions from the redesign. (1) The upload flow routed straight
into the summary-only Review screen, hiding the original app's primary output — the full
**diarized, timestamped transcript**. Added a "Full transcript" panel to the Review
screen (speaker chips + timestamps, turn/speaker counts, expanded by default for uploads,
collapsed for live) with always-available Export transcript / Export summary buttons (no
longer gated on the "everyone's aligned" state). The SSE result now preserves each
segment's `timestamp` string. Empty results now show a clear "No speech could be
detected" message. (2) `sw.js` was cache-first on the HTML document with background
revalidate, so every deploy was invisible to returning users until a second reload —
switched the document/navigation requests to **network-first** (cache fallback offline)
and bumped `CACHE_NAME` to `audioscribe-v3`. This stale-cache behaviour was a major
contributor to "the new version doesn't work" after a deploy.

Diagnosis note: staging logs confirmed the backend transcribe pipeline (upload → Gemini
`gemini-2.5-flash` → diarization, chunking check) works end-to-end; the one failing test
returned 0 segments because Gemini judged that audio file distorted/silent — not a code
fault. The real issue was the UI hiding the transcript + the SW serving stale HTML.

**Prompts used**:
- "the original transcribe function (with diarization and chunking of larger files while
  maintaining the attribution of sentences to the same people in the conversation) does
  not seem to work now"

## [2026-06-14] — Live Conversation UI redesign (Audioscribe design card)

**Session**: claude/feat/audioscribe-design-redesign
**Changed**: main.py, requirements.txt, static/index.html, ../.claude/launch.json (new), PLAN.md/BUILD.md/FEATURES.md/TEST.md/BUGS.md (new scaffold)
**Summary**: Implemented the "warm dark, voice-first" Audioscribe design (fetched from
the Claude Design handoff bundle at design link `PRb-w-Im86T1ASM03E4SNg`). Full
frontend rewrite of `static/index.html` as a faithful vanilla-JS recreation of the
three-screen flow — Home (record orb + drag/drop upload), Live (reactive record orb,
animated waveform/pulse rings, live caption with speaker chip, real-time transcript,
participant rail), and Review (read-aloud summary with word-by-word karaoke
highlighting, agree / object-and-revise per item, floating transport bar, and a
"Listening to the room" sheet for spoken objections). Dark warm palette (#100F0D /
#E9A23B amber / #F4EFE6 cream), Hanken Grotesque + Newsreader serif + JetBrains Mono
via Google Fonts.

Backend (main.py, v1.5.0):
- Restored & re-developed the live-conversation endpoints that the 2026-06-13 rollback
  removed: `WS /api/live-record` (streams 16kHz Int16 PCM to the Gemini Live API
  `gemini-2.5-flash-native-audio-latest`, relays `user_transcript` / `model_text` /
  `audio_chunk` events; model is a silent observer), `POST /api/summarize-live`, and
  `POST /api/amend-summary`.
- Summarization now follows the new design: `summarize-live` returns **structured
  blocks** (`summary` points + `action` items with owner/due) via a Gemini structured-
  output schema on `gemini-3.5-flash`; `amend-summary` rewrites a single block from a
  participant's objection. Both share the model constant `TEXT_MODEL`.
- Original upload+transcription (`POST /api/transcribe`, SSE) is unchanged; the frontend
  now feeds its result segments into `summarize-live` so uploads land on the same Review
  screen.
- CSP updated to allow Google Fonts (`fonts.googleapis.com` style-src,
  `fonts.gstatic.com` font-src) + `ws:`/`wss:` connect-src + `blob:` worker/script for
  the PCM AudioWorklet. `google-genai` pin bumped 1.0.0 → 1.47.0 (Live API support).

Frontend live audio: in-browser AudioWorklet downsamples mic to 16kHz Int16 PCM and
streams it over the WebSocket; the assistant's 24kHz PCM replies are decoded and played
via Web Audio. Object → mic-captures the objection into the textarea (operator can also
type) → `amend-summary` → revised block + read-aloud resumes. Auth token (Bearer for
HTTP, `?token=` for WS), relative URLs (subpath-safe for `/projects/audioscribe`), and
service-worker registration preserved.

Verified locally (dummy key): all routes register, server healthy on v1.5.0, CSP header
correct, `summarize-live` empty-segments path returns `{blocks:[]}`. Frontend verified
in the preview — Home, Live, Review and the Listening sheet all render pixel-faithfully
to the design with zero console errors; karaoke highlight advances correctly. NOT yet
verified end-to-end against a real GEMINI_API_KEY (live mic→Gemini and upload→summarize
need a real key on the VPS).

**Prompts used**:
- "implement this design, use the latest gemini models (e.g. gemini 3.5 flash), maintain
  the original upload and transcription functionality (the summarization function should
  be according to the new design) and include/redevelop the live conversation logic.
  Here is the design: … PRb-w-Im86T1ASM03E4SNg … Implement: Audioscribe.dc.html"

## [2026-06-09] — Security hardening + Trustable VPS deployment

**Session**: claude/security-hardening-and-vps-deploy
**Changed**: main.py, requirements.txt, Dockerfile, static/index.html, .gitignore, README.md, deploy.sh (new), api-key-flow.drawio (new)
**Summary**: Hardened the API after a security review and moved deployment off
Google Cloud Run onto the Trustable.nl staging + prod VPSes (Docker + Caddy).
The Gemini key now lives only in `/opt/trustable/audioscribe.env` on each host
(no Secret Manager dependency).

Security changes (main.py):
- Bearer-token auth on `POST /api/transcribe` via the `API_TOKEN` env var
  (unset = open, for local dev only).
- Per-IP rate limiting with `slowapi` (`RATE_LIMIT`/hour, default 10).
- Generic client-facing error messages; full exceptions logged server-side only.
- Bounded `speakers` form field (`ge=1, le=20`).
- Removed the client-controlled `debug` flag.
- `SecurityHeadersMiddleware` (CSP, X-Frame-Options, X-Content-Type-Options,
  Referrer-Policy). NB: `BaseHTTPMiddleware` imports from `starlette.middleware.base`,
  not `fastapi.middleware.base`.

Frontend (static/index.html): one-time API-token prompt stored in localStorage,
sent as `Authorization: Bearer`; 401/429 handling; "Set API token" footer link.

Deployment:
- App is a profile-gated `audioscribe` service inside the trustable
  docker-compose stack on each VPS (profile keeps it invisible to trustable's
  own CI deploys). Caddy strips the `/projects/audioscribe` prefix
  (`flush_interval -1` for SSE).
- `deploy.sh` builds `linux/amd64` (VPSes are x86_64, dev machine is arm64),
  pushes to `ghcr.io/ewoutbarendregt/audioscribe`, then SSHes to the
  `trustable-staging` / `trustable-prod` aliases and runs
  `docker compose --profile audioscribe up -d`.
- Dockerfile: added `curl` (used by the container healthcheck), explicit COPY.
- Subpath fix: frontend now uses relative URLs (`api/transcribe`, `manifest.json`,
  `sw.js`) instead of absolute (`/api/...`), which bypassed the `/projects/audioscribe`
  prefix and hit the trustable web app (returned HTML → "Unexpected token '<'").
  Also fixed manifest `start_url` and the service worker (relative cache paths,
  `/api/` detection, cache bumped to v2).

Deployed and verified live on 2026-06-09: both hosts healthy, public `/health`
200, auth gate returns 401 without/with-wrong token.

**Prompts used**:
- "run a security check on this code, particularly around the google API and the API keys"
- "fix #1,2,3" then "fix # 4-7" (the numbered findings from the review)
- "how can we securely handle the Gemini API key in this project?"
- "we will deploy the application on the trustable staging vps ... under /projects/audioscribe and we will not use cloud run"
- "the trustable code is deployed to both staging and prod ... audioscribe also needs to be deployed to both"
- "I am no longer using secret manager" → removed all Secret Manager references
