# Instagram AI Companion

A private Instagram DM dropbox connected to Orbit. It stores owner-sent messages and
shared Reel references in SQLite, replies to text messages through Orbit's configured
language model, and provides a local searchable dashboard.

## Current implementation status

- [x] Signed Meta webhook verification (HMAC SHA-256).
- [x] Owner-only sender allowlist using the Instagram-scoped sender ID.
- [x] Durable SQLite inbox with duplicate-event protection.
- [x] Receive text and attachment events, including `ig_reel` shares when Meta delivers them.
- [x] Reply to owner text DMs using the same `ORBIT_LLM_PROVIDER` selection as Orbit.
- [x] Local dashboard with inbox search, counts, item status updates and "Ask Orbit".
- [ ] Automatic Reel video/audio understanding. A Reel share webhook can provide a
      reference/URL rather than a playable media file. The companion deliberately marks
      these as pending instead of pretending it watched the Reel. A separately authorized
      media acquisition/transcription route is required to complete this stage.
- [ ] Daily scheduled digest and richer task/idea extraction.

## Requirements

- Python environment that can run the existing FirstAI/Orbit project and its selected
  model provider.
- An Instagram Professional account and a Meta developer app configured for the
  Instagram messaging API. Meta app review/roles and permissions may be required.
- A public HTTPS callback URL for Meta. Keep the dashboard local.

## Configuration

Set these variables in the shell that launches the service. Never commit real values.

```sh
export ORBIT_LLM_PROVIDER=firstgpt
# OR set ORBIT_LLM_PROVIDER=ollama if Orbit is already configured for Ollama.
# export ORBIT_CHECKPOINT=checkpoints/firstgpt.best.pt

export IG_VERIFY_TOKEN='a-long-random-webhook-verification-token'
export IG_APP_SECRET='your-meta-app-secret'
export IG_ACCESS_TOKEN='your-instagram-messaging-access-token'
export IG_USER_ID='your-instagram-professional-account-id'
export IG_OWNER_IGSID='your-own-instagram-scoped-sender-id'
export IG_COMPANION_PORT=8768

python -m orbit.instagram_companion
```

The process listens on `127.0.0.1:8768`. Open
`http://127.0.0.1:8768` on the same device for the dashboard.

## Meta webhook setup

1. Configure the Meta app for the Instagram messaging product and connect the
   Professional Instagram account.
2. Configure the callback URL as `https://YOUR-HOST/webhook` and enter the exact
   `IG_VERIFY_TOKEN` value as the verify token.
3. Subscribe to the messaging webhook field required by the Instagram messaging
   product, including message events and attachment delivery where offered.
4. Use the sender's Instagram-scoped ID for `IG_OWNER_IGSID`. This is the ID Meta
   supplies for the account that sends a DM to the companion account; it is not the
   account username.
5. Test with a plain text DM first, then share a Reel.

The webhook endpoint verifies `X-Hub-Signature-256` using `IG_APP_SECRET`.
Only events from `IG_OWNER_IGSID` are stored or answered.

## Security

- Keep access tokens and app secrets in environment variables, not Git.
- The HTTP server binds to loopback. Expose only `/webhook` through your HTTPS
  tunnel/reverse proxy. Do not publish the dashboard or its `/api/*` endpoints.
- Use a tunnel route/path allowlist so public requests to `/`, `/api/items` and
  `/api/ask` are blocked.
- Treat shared content and message text as private personal data; protect the SQLite
  database and backups.
- This app does not read other personal Instagram conversations.

## API

- `GET /health` — process and model readiness.
- `GET /webhook` — Meta webhook verification.
- `POST /webhook` — signed Meta webhook events.
- `GET /` — local dashboard.
- `GET /api/items` — local inbox data.
- `POST /api/ask` — ask Orbit about the saved inbox.
- `PATCH /api/items/{id}` — update summary/category/status; status may be
  `received`, `processed`, `saved`, `done` or `needs_review`.

## Reel processing boundary

The webhook stores the Reel attachment type and any URL/reference Meta provides.
That does not guarantee the service can fetch the original video. Do not scrape
Instagram sessions or use private endpoints. The next implementation stage should use
a permitted media source (for example, an owner-provided downloadable media file or
an officially accessible media URL), then extract audio/transcript and key frames
before asking Orbit to summarise and classify it.
