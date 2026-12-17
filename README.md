# AI Meeting Intelligence Agent

Turn meeting audio into a structured summary, decisions, and action items — then email the follow-up.

**Repo:** [HarshaPriya19/AI_agents](https://github.com/HarshaPriya19/AI_agents)

Built as a hackathon project; cleaned up so anyone can clone it, add their own API keys, and run it locally. Each user brings their own Groq key and SMTP credentials — nothing is hosted as a shared live demo.

## What it does

1. **Upload audio** (`.wav`, `.mp3`, `.m4a`, `.flac`)
2. **Transcribe** locally with Whisper (optional speaker diarization via pyannote)
3. **Extract intelligence** with Groq (summary, decisions, action items with owners/deadlines)
4. **Review** action items against the transcript before sending
5. **Email** the summary + action items over SMTP
6. **Ask questions** about the meeting from the dashboard

## Quick start

### 1. Clone this repository

```bash
git clone https://github.com/HarshaPriya19/AI_agents.git
cd AI_agents
```

### 2. Prerequisites

- **Python 3.10+**
- **FFmpeg** on your PATH (needed for `.mp3` / `.m4a`; `.wav` can work without it)
  - Windows: `winget install FFmpeg` or download from https://ffmpeg.org
  - macOS: `brew install ffmpeg`
  - Linux: `sudo apt install ffmpeg`
- A free **[Groq API key](https://console.groq.com/keys)**

### 3. Install

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

macOS / Linux:

```bash
source venv/bin/activate
```

```bash
pip install -r requirements.txt
```

First install can take several minutes (`torch` + Whisper).

### 4. Configure environment

```bash
copy .env.example .env
```

On macOS / Linux: `cp .env.example .env`

Edit `.env` and set at least:

| Variable | Required | Purpose |
|----------|----------|---------|
| `GROQ_API_KEY` | **Yes** | Meeting summary, reviewer, Q&A |
| `SMTP_HOST`, `SMTP_USERNAME`, `SMTP_PASSWORD`, `EMAIL_FROM` | For email | Send summary via SMTP |
| `EMAIL_TO` | Recommended | Fallback recipient |
| `DIARIZATION_ENABLED` | Optional | Default `false` for easiest setup |

**Gmail:** enable 2FA, create an [App Password](https://myaccount.google.com/apppasswords), put that in `SMTP_PASSWORD`.

### 5. Run

```bash
python app.py
```

Open **http://127.0.0.1:5000/**

1. Enter your email on `/auth` (stored only in the browser)
2. Upload a short meeting recording
3. Click **Process Audio**
4. Review the dashboard, then **Send Email**

## Project structure

| File | Role |
|------|------|
| `app.py` | Flask API + static dashboard |
| `transcriber.py` | Whisper ASR + optional pyannote diarization |
| `llm_client.py` | Groq meeting intelligence + reviewer + Q&A |
| `workflows.py` | SMTP email delivery |
| `segmentation.py` | Lightweight topic timeline |
| `meeting_models.py` | Pydantic `MeetingReport` schema |
| `static/` | Dashboard UI |
| `.env.example` | Template for secrets (copy to `.env`) |

## API

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Dashboard |
| `GET` | `/auth` | Set delivery email (client-side) |
| `GET` | `/health` | Health + whether Groq/SMTP look configured |
| `POST` | `/process_audio` | Multipart upload field `file` (+ optional `user_email`) |
| `POST` | `/process_transcript` | JSON `{ "transcript": "..." }` |
| `POST` | `/execute_workflow` | JSON with `target: "email"`, report, transcript, optional `user_email` |
| `POST` | `/query_meeting` | Ask a question about the current meeting |

## Optional: speaker diarization

By default diarization is **off** (`DIARIZATION_ENABLED=false`). Transcription still works; speakers are labeled as a single speaker.

To enable:

1. Create a Hugging Face token
2. Accept the license for `pyannote/speaker-diarization-3.1` on Hugging Face
3. Set in `.env`:

```env
DIARIZATION_ENABLED=true
PYANNOTE_AUTH_TOKEN=hf_...
```

If diarization fails (gated model, network, etc.), the app **falls back** to single-speaker mode unless `DIARIZATION_STRICT=true`.

## Smoke test (transcript only)

Needs `GROQ_API_KEY` in `.env`:

```bash
python test_api.py
```

## Sample audio helper

Optional helper to generate a short WAV for local testing:

```bash
pip install pyttsx3
python download_sample_audio.py
```

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `GROQ_API_KEY is not set` | Copy `.env.example` → `.env` and add your key |
| Email not sent | Fill SMTP vars; for Gmail use an App Password |
| Only `.wav` works | Install FFmpeg and restart the terminal |
| Install / import errors with torch | Use Python 3.10–3.12; retry `pip install -r requirements.txt` |
| Process Audio is slow | Expected on CPU; use a short clip first (30–60s) |
| Diarization errors | Set `DIARIZATION_ENABLED=false` |
