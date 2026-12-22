"""SMTP driver: the only module that opens a mail connection. Blocking; run in a thread."""

import smtplib
import ssl
from email.message import EmailMessage

from app.mail.config import MailSettings, SmtpSecurity


def compose(settings: MailSettings, recipient: str, subject: str, body: str) -> EmailMessage:
    message = EmailMessage()
    message["From"] = str(settings.smtp_from)
    message["To"] = recipient
    message["Subject"] = subject
    message.set_content(body)
    return message


def _connect(settings: MailSettings, context: ssl.SSLContext) -> smtplib.SMTP:
    if settings.smtp_security is SmtpSecurity.TLS:
        return smtplib.SMTP_SSL(
            settings.smtp_host,
            settings.smtp_port,
            timeout=settings.smtp_timeout_seconds,
            context=context,
        )
    return smtplib.SMTP(
        settings.smtp_host, settings.smtp_port, timeout=settings.smtp_timeout_seconds
    )


def send(settings: MailSettings, message: EmailMessage) -> None:
    # System trust store; SSL_CERT_FILE adds a test authority.
    context = ssl.create_default_context()
    with _connect(settings, context) as server:
        if settings.smtp_security is SmtpSecurity.STARTTLS:
            # Raises when the server does not offer it: never fall back to plaintext.
            server.starttls(context=context)
        if settings.smtp_username is not None:
            server.login(settings.smtp_username, settings.smtp_password.get_secret_value())
        server.send_message(message)
