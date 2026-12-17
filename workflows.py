from __future__ import annotations

import os
import smtplib
from dataclasses import dataclass
from email.message import EmailMessage
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

from meeting_models import MeetingReport, ActionItem

load_dotenv()


@dataclass
class WorkflowResult:
    """
    Generic envelope for workflow executions so the API can return
    a consistent payload regardless of the downstream provider.
    """

    success: bool
    details: Dict[str, Any]


def _format_action_items_for_text(action_items: List[ActionItem]) -> str:
    lines: List[str] = []
    for idx, item in enumerate(action_items, start=1):
        lines.append(
            f"{idx}. Task: {item.task}\n"
            f"   Owner: {item.owner}\n"
            f"   Deadline: {item.deadline}"
        )
    return "\n".join(lines) if lines else "No explicit action items were identified."


def _compose_email_body(report: MeetingReport) -> str:
    body_lines = [
        "Dear team,",
        "",
        "Here is a concise summary of our recent meeting, including key decisions and concrete action items.",
        "",
        "Summary",
        "-------",
        report.summary,
        "",
        "Key Decisions",
        "-------------",
    ]

    body_lines.extend(["- " + d for d in (report.decisions or ["No major decisions recorded."])])
    body_lines.append("")
    body_lines.append("Action Items")
    body_lines.append("------------")

    if report.action_items:
        for idx, item in enumerate(report.action_items, start=1):
            body_lines.append(
                f"{idx}. {item.task} "
                f"(Owner: {item.owner}; Deadline: {item.deadline})"
            )
    else:
        body_lines.append("No explicit action items were identified.")

    body_lines.append("")
    body_lines.append("Best regards,")
    body_lines.append("Meeting Intelligence Agent")
    return "\n".join(body_lines)


def send_email_draft(
    report: MeetingReport,
    to_address: Optional[str] = None,
) -> WorkflowResult:
    """
    Compose and send a meeting summary email via SMTP.

    Required environment variables to actually send:
    - SMTP_HOST
    - EMAIL_FROM (or SMTP_USERNAME)
    - EMAIL_TO (used if to_address is not provided)

    Optional:
    - SMTP_PORT (default 587)
    - SMTP_USERNAME
    - SMTP_PASSWORD
    """
    subject = "Meeting Summary and Action Items"
    body = _compose_email_body(report)

    smtp_host = (os.getenv("SMTP_HOST") or "").strip()
    smtp_port = int(os.getenv("SMTP_PORT", "587"))
    smtp_username = (os.getenv("SMTP_USERNAME") or "").strip() or None
    smtp_password = (os.getenv("SMTP_PASSWORD") or "").strip() or None
    from_address = (os.getenv("EMAIL_FROM") or smtp_username or "").strip() or None
    resolved_to = (to_address or os.getenv("EMAIL_TO") or "").strip() or None

    email_payload = {
        "from": from_address,
        "to": resolved_to,
        "subject": subject,
        "body": body,
        "action_items_preview": _format_action_items_for_text(report.action_items)[:1500],
    }

    missing: List[str] = []
    if not smtp_host:
        missing.append("SMTP_HOST")
    if not from_address:
        missing.append("EMAIL_FROM (or SMTP_USERNAME)")
    if not resolved_to:
        missing.append("recipient email (EMAIL_TO env or user_email from /auth)")

    if missing:
        return WorkflowResult(
            success=False,
            details={
                "reason": "Email draft created but was not sent. Missing configuration: "
                + ", ".join(missing),
                "email": email_payload,
            },
        )

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = from_address
    msg["To"] = resolved_to
    msg.set_content(body)

    try:
        with smtplib.SMTP(smtp_host, smtp_port, timeout=30) as server:
            server.starttls()
            if smtp_username and smtp_password:
                server.login(smtp_username, smtp_password)
            server.send_message(msg)
    except Exception as exc:  # noqa: BLE001
        return WorkflowResult(
            success=False,
            details={
                "reason": f"SMTP send failed: {exc}",
                "email": email_payload,
            },
        )

    return WorkflowResult(
        success=True,
        details={
            "provider": "smtp",
            "host": smtp_host,
            "port": smtp_port,
            "from": from_address,
            "to": resolved_to,
            "subject": subject,
        },
    )
