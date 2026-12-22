"""SMTP driver: the only module that opens a mail connection. Blocking; run in a thread."""

import contextlib
import smtplib
import ssl
from email.message import EmailMessage

from app.mail.config import MailSettings, SmtpSecurity

# The first status code that means "do not try again".
PERMANENT_REPLY = 500


class MailError(Exception):
    """Carries only an exception class name: SMTP messages quote addresses."""


class ServerUnavailable(MailError):
    """Connection, TLS, sign-in or sender: no mail can go out until it is fixed."""


class RecipientRefused(MailError):
    """The server will never accept this one mail."""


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


def _ready(settings: MailSettings) -> smtplib.SMTP:
    """A connected, encrypted and signed-in session."""
    # System trust store; SSL_CERT_FILE adds a test authority.
    context = ssl.create_default_context()
    server = _connect(settings, context)
    try:
        if settings.smtp_security is SmtpSecurity.STARTTLS:
            # Raises when the server does not offer it: never fall back to plaintext.
            server.starttls(context=context)
        if settings.smtp_username is not None:
            server.login(settings.smtp_username, settings.smtp_password.get_secret_value())
    except BaseException:
        server.close()
        raise
    return server


def _refusal_codes(error: smtplib.SMTPException) -> list[int]:
    if isinstance(error, smtplib.SMTPRecipientsRefused):
        return [code for code, _ in error.recipients.values()]
    return [error.smtp_code] if isinstance(error, smtplib.SMTPDataError) else []


def send(settings: MailSettings, message: EmailMessage) -> None:
    """Send one mail.

    Raises ServerUnavailable, RecipientRefused, or the underlying error when only this
    mail failed and may succeed later.
    """
    try:
        server = _ready(settings)
    except OSError as error:  # SMTPException is a subclass.
        raise ServerUnavailable(type(error).__name__) from None

    try:
        server.send_message(message)
    except (smtplib.SMTPRecipientsRefused, smtplib.SMTPDataError) as error:
        if all(code >= PERMANENT_REPLY for code in _refusal_codes(error)):
            raise RecipientRefused(type(error).__name__) from None
        raise
    except (smtplib.SMTPSenderRefused, smtplib.SMTPServerDisconnected) as error:
        raise ServerUnavailable(type(error).__name__) from None
    except smtplib.SMTPException:
        raise
    except OSError as error:
        raise ServerUnavailable(type(error).__name__) from None
    else:
        # The mail is accepted: a failing goodbye must not send it again.
        with contextlib.suppress(OSError):
            server.quit()
    finally:
        server.close()
