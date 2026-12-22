"""SMTP driver: the only module that opens a mail connection. Blocking; run in a thread."""

import contextlib
import smtplib
import socket
import ssl
import threading
from email.message import EmailMessage
from enum import StrEnum

from app.mail.config import MailSettings, SmtpSecurity

# The first status code that means "do not try again".
PERMANENT_REPLY = 500
# A send takes about ten replies. All of it gets this many step timeouts, which at the
# longest SMTP_TIMEOUT_SECONDS is still well inside the mailer's lease.
SEND_TIMEOUT_STEPS = 4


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


class _Deadline:
    """Cuts the connection when one send has taken too long in all.

    The socket timeout restarts with every byte, so it cannot bound a slow server.
    """

    def __init__(self, seconds: float):
        self.expired = False
        self._socket: socket.socket | None = None
        self._lock = threading.Lock()
        self._timer = threading.Timer(seconds, self._expire)
        self._timer.daemon = True

    def __enter__(self) -> "_Deadline":
        self._timer.start()
        return self

    def __exit__(self, *args) -> None:
        self._timer.cancel()
        with self._lock:
            if self._socket is not None:
                self._socket.close()
                self._socket = None

    def watch(self, sock: socket.socket) -> None:
        # A duplicate still reaches the connection after TLS has wrapped the original.
        with self._lock:
            self._socket = sock.dup()
            if self.expired:
                self._cut()

    def _expire(self) -> None:
        with self._lock:
            self.expired = True
            self._cut()

    def _cut(self) -> None:
        if self._socket is not None:
            with contextlib.suppress(OSError):
                self._socket.shutdown(socket.SHUT_RDWR)


class _Watched(smtplib.SMTP):
    """Hands the raw socket to the deadline before anything is read from it."""

    def __init__(self, deadline: _Deadline, host: str, port: int, **options):
        self.deadline = deadline
        super().__init__(host, port, **options)

    def _get_socket(self, host, port, timeout):
        sock = super()._get_socket(host, port, timeout)
        self.deadline.watch(sock)
        return sock


class _WatchedTls(smtplib.SMTP_SSL, _Watched):
    """TLS from the first byte; the socket is watched before the handshake."""

    def __init__(self, deadline: _Deadline, host: str, port: int, **options):
        self.deadline = deadline
        smtplib.SMTP_SSL.__init__(self, host, port, **options)


def _connect(settings: MailSettings, context: ssl.SSLContext, deadline: _Deadline) -> smtplib.SMTP:
    address = (deadline, settings.smtp_host, settings.smtp_port)
    if settings.smtp_security is SmtpSecurity.TLS:
        return _WatchedTls(*address, timeout=settings.smtp_timeout_seconds, context=context)
    return _Watched(*address, timeout=settings.smtp_timeout_seconds)


def _ready(settings: MailSettings, deadline: _Deadline) -> smtplib.SMTP:
    """A connected, encrypted and signed-in session."""
    # System trust store; SSL_CERT_FILE adds a test authority.
    context = ssl.create_default_context()
    step, server = SmtpStep.CONNECT, None
    try:
        server = _connect(settings, context, deadline)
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


def _deliver(settings: MailSettings, message: EmailMessage, deadline: _Deadline) -> None:
    server = _ready(settings, deadline)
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
        # The mail is accepted: nothing after this may report it as unsent.
        with contextlib.suppress(Exception):
            server.quit()
    finally:
        server.close()


def send_budget(settings: MailSettings) -> float:
    """Seconds one whole send may take, however many replies it waits for."""
    return SEND_TIMEOUT_STEPS * settings.smtp_timeout_seconds


def _is_refusal(error: Exception) -> bool:
    """A 5xx the server did say: the clock does not change what it means."""
    return isinstance(error, MailError) and (error.code or 0) >= PERMANENT_REPLY


def send(settings: MailSettings, message: EmailMessage) -> None:
    """Send one mail within `send_budget`.

    Returns once the server has accepted the message, even past the budget. A 5xx reply
    keeps its meaning too; any other failure past the budget is ServerUnavailable.

    Raises ServerUnavailable, RecipientRefused, ReplyRefused, or the underlying error
    when only this mail failed and may succeed later.
    """
    with _Deadline(send_budget(settings)) as deadline:
        try:
            _deliver(settings, message, deadline)
        except Exception as error:
            if not deadline.expired or _is_refusal(error):
                raise
            # Whatever the cut connection looked like, the server was too slow.
            step = getattr(error, "step", None) or SmtpStep.SEND
            raise ServerUnavailable("TimeoutError", step) from None
