"""
LUMO Platform — Honest Transactional Email Service
Parent Organization: ProjectX Hub (https://projectxhub.in)
Founder & Owner: Prince Verma

If SMTP_ENABLED=false, returns an explicit honest status (`SMTP_NOT_CONFIGURED`)
instead of silently pretending an email was sent.
"""

from __future__ import annotations

import smtplib
from email.message import EmailMessage

from app.core.config import get_settings

settings = get_settings()


class EmailService:
    @staticmethod
    def send_transactional_email(
        recipient_email: str,
        subject: str,
        plain_body: str,
    ) -> str:
        """
        Send an email via configured SMTP or honestly report `SMTP_NOT_CONFIGURED`.
        Returns the delivery status code string.
        """
        if not settings.SMTP_ENABLED:
            return "SMTP_NOT_CONFIGURED"

        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = settings.SMTP_FROM_EMAIL
        msg["To"] = recipient_email
        msg.set_content(plain_body)

        with smtplib.SMTP(
            settings.SMTP_HOST, settings.SMTP_PORT, timeout=10
        ) as server:
            if settings.SMTP_USE_TLS:
                server.starttls()
            if settings.SMTP_USER and settings.SMTP_PASSWORD:
                server.login(settings.SMTP_USER, settings.SMTP_PASSWORD)
            server.send_message(msg)

        return "SENT"
