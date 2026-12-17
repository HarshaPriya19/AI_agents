import os
import tempfile
import warnings

from dotenv import load_dotenv
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename

# pyannote.audio may emit very verbose torchcodec/FFmpeg warnings on Windows
# during import. These are non-fatal for our in-memory audio path, but they can
# obscure Flask's startup URL in the console.
warnings.filterwarnings(
    "ignore",
    message=r".*torchcodec is not installed correctly.*",
    category=UserWarning,
)

load_dotenv()

from llm_client import (
    extract_meeting_report,
    review_and_fix_meeting_report,
    answer_meeting_question,
)
from segmentation import segment_transcript_by_topic
from transcriber import transcribe_and_diarize
from meeting_models import MeetingReport
from workflows import send_email_draft


def create_app() -> Flask:
    app = Flask(__name__, static_folder="static", static_url_path="")
    CORS(app)
    # Cap uploads so a huge file does not take down a local demo machine.
    app.config["MAX_CONTENT_LENGTH"] = int(os.getenv("MAX_UPLOAD_MB", "50")) * 1024 * 1024

    @app.route("/health", methods=["GET"])
    def health() -> tuple[dict, int]:
        return {
            "status": "ok",
            "groq_configured": bool(os.getenv("GROQ_API_KEY")),
            "smtp_configured": bool(os.getenv("SMTP_HOST") and (os.getenv("EMAIL_FROM") or os.getenv("SMTP_USERNAME"))),
        }, 200

    @app.route("/")
    def index() -> "tuple[str, int] | str":
        """Serve the main dashboard HTML."""
        return send_from_directory(app.static_folder, "index.html")

    @app.route("/auth")
    def auth() -> "tuple[str, int] | str":
        """Lightweight sign-in page (stores delivery email in the browser)."""
        return send_from_directory(app.static_folder, "auth.html")

    @app.route("/process_audio", methods=["POST"])
    def process_audio():
        """
        Accept an audio file, run local ASR (+ optional diarization),
        then extract a MeetingReport via Groq.
        """
        if "file" not in request.files:
            return jsonify({"error": "No file part in request under field name 'file'."}), 400

        file_storage = request.files["file"]
        if not file_storage or file_storage.filename == "":
            return jsonify({"error": "No selected file."}), 400

        if not os.getenv("GROQ_API_KEY"):
            return jsonify(
                {
                    "error": "GROQ_API_KEY is not set. Copy .env.example to .env and add your key."
                }
            ), 500

        user_email = (request.form.get("user_email") or "").strip()

        filename = secure_filename(file_storage.filename)
        _, ext = os.path.splitext(filename.lower())
        if ext not in {".mp3", ".wav", ".m4a", ".flac"}:
            return jsonify({"error": "Unsupported audio format. Use .mp3, .wav, .m4a, or .flac."}), 400

        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            temp_path = tmp.name
            file_storage.save(temp_path)

        try:
            transcription_result = transcribe_and_diarize(temp_path)
            attributed_transcript = transcription_result.attributed_transcript

            if not attributed_transcript.strip():
                return jsonify(
                    {
                        "error": "Transcription produced empty text. Try a clearer recording or a .wav file."
                    }
                ), 500

            report = extract_meeting_report(attributed_transcript)

            segments_payload = [
                {
                    "start_timestamp": seg.start_timestamp,
                    "end_timestamp": seg.end_timestamp,
                    "topic_summary": seg.topic_summary,
                }
                for seg in transcription_result.topic_segments
            ]

            auto_email_enabled = (os.getenv("AUTO_EMAIL_ON_PROCESS_AUDIO") or "").strip().lower() in {
                "1",
                "true",
                "yes",
                "on",
            }
            email_result = None
            if auto_email_enabled:
                email_result_obj = send_email_draft(report, to_address=user_email or None)
                email_result = {
                    "success": email_result_obj.success,
                    "details": email_result_obj.details,
                }

            return (
                jsonify(
                    {
                        "meeting_report": report.model_dump(),
                        "topic_segments": segments_payload,
                        "speaker_attributed_transcript": attributed_transcript,
                        "diarization_status": transcription_result.diarization_status,
                        "diarization_error": transcription_result.diarization_error,
                        "auto_email_result": email_result,
                    }
                ),
                200,
            )
        except Exception as exc:  # noqa: BLE001
            return jsonify({"error": str(exc)}), 500
        finally:
            try:
                os.remove(temp_path)
            except OSError:
                pass

    @app.route("/process_transcript", methods=["POST"])
    def process_transcript():
        """Accept raw text and return a MeetingReport plus topic segments."""
        if not os.getenv("GROQ_API_KEY"):
            return jsonify(
                {
                    "error": "GROQ_API_KEY is not set. Copy .env.example to .env and add your key."
                }
            ), 500

        data = request.get_json(silent=True) or {}
        transcript = data.get("transcript") or data.get("text") or ""

        if not isinstance(transcript, str) or not transcript.strip():
            return jsonify({"error": "Field 'transcript' (non-empty string) is required."}), 400

        try:
            report = extract_meeting_report(transcript)
        except Exception as exc:  # noqa: BLE001
            return jsonify({"error": str(exc)}), 500

        segments = segment_transcript_by_topic(transcript)
        segments_payload = [
            {
                "start_timestamp": seg.start_timestamp,
                "end_timestamp": seg.end_timestamp,
                "topic_summary": seg.topic_summary,
            }
            for seg in segments
        ]

        return (
            jsonify(
                {
                    "meeting_report": report.model_dump(),
                    "topic_segments": segments_payload,
                    "speaker_attributed_transcript": transcript,
                }
            ),
            200,
        )

    @app.route("/execute_workflow", methods=["POST"])
    def execute_workflow():
        """
        Review action items against the transcript, then email the summary.

        Expected JSON payload:
        {
            "meeting_report": { ... MeetingReport JSON ... },
            "target": "email",
            "speaker_attributed_transcript": "...",
            "user_email": "optional@example.com"
        }
        """
        if not os.getenv("GROQ_API_KEY"):
            return jsonify(
                {
                    "error": "GROQ_API_KEY is not set. Copy .env.example to .env and add your key."
                }
            ), 500

        data = request.get_json(silent=True) or {}
        target = (data.get("target") or "email").lower()
        report_payload = data.get("meeting_report") or {}
        transcript = data.get("speaker_attributed_transcript") or ""
        user_email = (data.get("user_email") or data.get("to_email") or "").strip() or None

        if target != "email":
            return jsonify({"error": "Only the 'email' workflow is supported."}), 400

        if not transcript or not isinstance(transcript, str):
            return jsonify({"error": "'speaker_attributed_transcript' (non-empty string) is required."}), 400

        try:
            report = MeetingReport.model_validate(report_payload)
        except Exception as exc:  # noqa: BLE001
            return jsonify({"error": f"Invalid MeetingReport payload: {exc}"}), 400

        try:
            reviewed_report = review_and_fix_meeting_report(transcript, report)
        except Exception as exc:  # noqa: BLE001
            return jsonify({"error": f"Reviewer agent failed: {exc}"}), 500

        try:
            result = send_email_draft(reviewed_report, to_address=user_email)
        except Exception as exc:  # noqa: BLE001
            return jsonify({"error": f"Workflow execution failed: {exc}"}), 500

        return jsonify(
            {
                "target": target,
                "meeting_report": reviewed_report.model_dump(),
                "workflow_result": {
                    "success": result.success,
                    "details": result.details,
                },
            }
        ), 200

    @app.route("/query_meeting", methods=["POST"])
    def query_meeting():
        """Q&A over the current meeting report + transcript."""
        if not os.getenv("GROQ_API_KEY"):
            return jsonify(
                {
                    "error": "GROQ_API_KEY is not set. Copy .env.example to .env and add your key."
                }
            ), 500

        data = request.get_json(silent=True) or {}
        question = (data.get("question") or "").strip()
        meeting_report = data.get("meeting_report") or {}
        transcript = data.get("speaker_attributed_transcript") or ""
        topic_segments = data.get("topic_segments") or []

        if not question:
            return jsonify({"error": "Field 'question' (non-empty string) is required."}), 400

        if not isinstance(transcript, str) or not transcript.strip():
            return jsonify(
                {"error": "'speaker_attributed_transcript' (non-empty string) is required."}
            ), 400

        try:
            answer = answer_meeting_question(
                question=question,
                meeting_report=meeting_report,
                transcript=transcript,
                topic_segments=topic_segments,
            )
        except Exception as exc:  # noqa: BLE001
            return jsonify({"error": str(exc)}), 500

        return jsonify({"answer": answer}), 200

    @app.errorhandler(413)
    def too_large(_err):
        max_mb = os.getenv("MAX_UPLOAD_MB", "50")
        return jsonify({"error": f"File too large. Max upload size is {max_mb} MB."}), 413

    return app


if __name__ == "__main__":
    application = create_app()
    port = int(os.getenv("PORT", "5000"))
    debug = (os.getenv("FLASK_DEBUG") or "false").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    application.run(host="0.0.0.0", port=port, debug=debug)
