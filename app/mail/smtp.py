"""SMTP driver: the only module that opens a mail connection. Blocking; run in a thread."""

import contextlib
import smtplib
import ssl
from email.message import EmailMessage
from enum import StrEnum

from app.mail.config import MailSettings, SmtpSecurity

# The first status code that means "do not try again".
PERMANENT_REPLY = 500


class SmtpStep(StrEnum):
    """Where in the conversation a send failed."""

    CONNECT = "connect"
    STARTTLS = "starttls"
    AUTH = "auth"
    EHLO = "ehlo"
    MAIL = "mail"
    RCPT = "rcpt"
    DATA = "data"
    SEND = "send"  # the connection failed somewhere while sending


class MailError(Exception):
    """Carries an exception class name, the step and the status code.

    Never the server's text: SMTP messages quote addresses.
    """

    def __init__(self, reason: str, step: SmtpStep | None = None, code: int | None = None):
        super().__init__(reason)
        self.step = step
        self.code = code


class ServerUnavailable(MailError):
    """Connection, TLS, sign-in or sender: no mail can go out until it is fixed."""


class RecipientRefused(MailError):
    """The server will never accept mail for this recipient."""


class ReplyRefused(MailError):
    """A refusal at another step. Our account may be the cause, so the mail is retried."""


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
    step, server = SmtpStep.CONNECT, None
    try:
        server = _connect(settings, context)
        if settings.smtp_security is SmtpSecurity.STARTTLS:
            # Raises when the server does not offer it: never fall back to plaintext.
            step = SmtpStep.STARTTLS
            server.starttls(context=context)
        if settings.smtp_username is not None:
            step = SmtpStep.AUTH
            server.login(settings.smtp_username, settings.smtp_password.get_secret_value())
    except BaseException as error:
        if server is not None:
            server.close()
        if isinstance(error, OSError):  # SMTPException is a subclass.
            code = getattr(error, "smtp_code", None)
            raise ServerUnavailable(type(error).__name__, step, code) from None
        raise
    return server


def send(settings: MailSettings, message: EmailMessage) -> None:
    """Send one mail.

    Raises ServerUnavailable, RecipientRefused, ReplyRefused, or the underlying error
    when only this mail failed and may succeed later.
    """
    server = _ready(settings)
    try:
        server.send_message(message)
    except smtplib.SMTPRecipientsRefused as error:
        # One recipient per mail. Only here does a 5xx mean "never".
        code = min(code for code, _ in error.recipients.values())
        if code >= PERMANENT_REPLY:
            raise RecipientRefused(type(error).__name__, SmtpStep.RCPT, code) from None
        raise
    except smtplib.SMTPDataError as error:
        if error.smtp_code >= PERMANENT_REPLY:
            name = type(error).__name__
            raise ReplyRefused(name, SmtpStep.DATA, error.smtp_code) from None
        raise
    except smtplib.SMTPSenderRefused as error:
        name = type(error).__name__
        raise ServerUnavailable(name, SmtpStep.MAIL, error.smtp_code) from None
    except smtplib.SMTPHeloError as error:
        raise ReplyRefused(type(error).__name__, SmtpStep.EHLO, error.smtp_code) from None
    except smtplib.SMTPServerDisconnected as error:
        raise ServerUnavailable(type(error).__name__, SmtpStep.SEND) from None
    except smtplib.SMTPException:
        raise
    except OSError as error:
        raise ServerUnavailable(type(error).__name__, SmtpStep.SEND) from None
    else:
        # The mail is accepted: a failing goodbye must not send it again.
        with contextlib.suppress(OSError):
            server.quit()
    finally:
        server.close()
