"""Transactional email service for password recovery."""

from __future__ import annotations

import logging
import smtplib
from email.message import EmailMessage

from app.core.config import Settings

logger = logging.getLogger("pathdsp.email")


class EmailService:
    """Sends password recovery emails via SMTP when configured."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @property
    def is_configured(self) -> bool:
        return bool(
            self.settings.smtp_host
            and self.settings.smtp_from
        )

    def send_password_reset(self, to_email: str, reset_token: str) -> bool:
        """Send password reset link if SMTP is configured; returns True if sent."""
        if not self.is_configured:
            logger.warning(
                "Password reset requested for %s, but SMTP is not configured.", to_email
            )
            return False

        reset_link = f"{self.settings.frontend_base_url.rstrip('/')}/#/reset-password?token={reset_token}"
        msg = EmailMessage()
        msg["Subject"] = "PathDSP-X Password Reset"
        msg["From"] = str(self.settings.smtp_from)
        msg["To"] = to_email
        msg.set_content(
            f"A password reset was requested for your PathDSP-X account.\n\n"
            f"Reset link (expires in 30 minutes):\n{reset_link}\n\n"
            f"If you did not request this, you can safely ignore this email."
        )

        with smtplib.SMTP(str(self.settings.smtp_host), self.settings.smtp_port, timeout=10) as server:
            server.starttls()
            if self.settings.smtp_user and self.settings.smtp_password:
                server.login(self.settings.smtp_user, self.settings.smtp_password)
            server.send_message(msg)
        return True
