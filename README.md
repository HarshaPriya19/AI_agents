# AI_agents

# AI Meeting Intelligence Agent

A Flask dashboard that turns meeting audio or a transcript into a summary, decisions, and action items, then can send a follow-up through Telegram, email, or a calendar reminder.

## Features
- **Audio → Insights pipeline (backend)**:
  - Local speech-to-text with Whisper
  - Optional speaker diarization with pyannote (fallback to single-speaker if gated/blocked)
  - Topic timeline segmentation with timestamps
  - Meeting intelligence extraction (summary, decisions, action items) using Groq
- **Automation workflows (backend)**:
  - Send meeting summary + action items to **Telegram**
  - Draft/send summary email via **SMTP**
  - Generate a calendar reminder JSON (ICS can be added later)
- **Reviewer Agent (Groq)**:
  - Audits action items vs speaker-attributed transcript and fixes owner/deadline mismatches before workflows execute
- **Dashboard (frontend)**:
  - Dark-themed UI with Summary, Timeline, Action Items table, Speaker Transcript, and a “Ask about this meeting” query bar
  - Lightweight `/auth` page (client-side) to capture user email for automatic delivery
- **Demo mode**:
  - Off by default. `DEMO_MODE` in `static/script.js` must be `true` before Process Audio fills the page with example text instead of calling the API.

## Project Structure
- `app.py` — Flask API (audio processing, workflows, query endpoint, serves frontend)
- `transcriber.py` — Whisper + diarization + transcript attribution + topic segmentation
- `llm_client.py` — Groq Meeting Intelligence engine + Reviewer agent + Q&A helper
- `workflows.py` — Telegram, Email (SMTP), and Calendar reminder logic
- `segmentation.py` — Lightweight topic segmentation logic
- `meeting_models.py` — Pydantic models for `MeetingReport`
- `static/` — Frontend (`index.html`, `styles.css`, `script.js`, `auth.html`)

## API Endpoints
- `GET /` — Dashboard UI
- `GET /auth` — Login/signup page (stores email locally in browser)
- `GET /health` — Health check
- `POST /process_audio` — Upload audio file (`multipart/form-data` with `file`)
- `POST /process_transcript` — JSON body with a `transcript` string
- `POST /execute_workflow` — Run workflow for `telegram` / `email` / `calendar`
- `POST /query_meeting` — Ask questions about the meeting (RAG-style Q&A)

## Setup

```bash
python -m venv venv
```

Windows: `venv\Scripts\activate`  
macOS or Linux: `source venv/bin/activate`

```bash
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000/

`requirements.txt` includes `torch`, `openai-whisper`, and `pyannote.audio` because `transcriber.py` imports them at startup.

## Environment variables

Required for the meeting report, reviewer, and query endpoints:

- `GROQ_API_KEY`
- `GROQ_MODEL` (optional, defaults to `llama-3.3-70b-versatile`)

Optional speaker diarization:

- `PYANNOTE_AUTH_TOKEN`
- `PYANNOTE_DIARIZATION_MODEL` (optional, defaults to `pyannote/speaker-diarization-3.1`)
- `DIARIZATION_ENABLED` (set `false` to skip diarization)
- `DIARIZATION_STRICT` (set `true` to fail instead of falling back to a single speaker)

Optional email after processing audio:

- `AUTO_EMAIL_ON_PROCESS_AUDIO=true`
- `SMTP_HOST`, `SMTP_PORT`, `SMTP_USERNAME`, `SMTP_PASSWORD`, `EMAIL_FROM`

Gmail needs an app password.

Optional Telegram:

- `TELEGRAM_BOT_TOKEN`
- `TELEGRAM_CHAT_ID`
