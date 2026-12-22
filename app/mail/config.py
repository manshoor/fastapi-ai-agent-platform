"""Mailer settings. Only `python -m app.mail.worker` reads them."""

from enum import StrEnum
from typing import Self

from pydantic import EmailStr, Field, SecretStr, field_validator, model_validator

from app.config import DatabaseSettings, SettingsRule


class SmtpSecurity(StrEnum):
    # Both verify the server certificate; there is no plaintext mode.
    STARTTLS = "starttls"
    TLS = "tls"


class MailSettings(DatabaseSettings):
    db_pool_size: int = Field(default=2, ge=1)
    smtp_host: str = Field(min_length=1)
    smtp_port: int = Field(default=587, ge=1, le=65535)
    smtp_security: SmtpSecurity = SmtpSecurity.STARTTLS
    smtp_username: str | None = None
    smtp_password: SecretStr | None = None
    smtp_from: EmailStr
    smtp_timeout_seconds: float = Field(default=10, gt=0, le=30)
    # When set, mails carry a link beside the code.
    email_link_base_url: str | None = None
    mail_poll_seconds: float = Field(default=2, gt=0, le=60)

    @field_validator("smtp_username", "smtp_password", "email_link_base_url", mode="before")
    @classmethod
    def empty_is_unset(cls, value: object) -> object:
        return None if value == "" else value

    @field_validator("email_link_base_url")
    @classmethod
    def require_https(cls, value: str | None) -> str | None:
        if value is not None and not value.startswith("https://"):
            raise ValueError("EMAIL_LINK_BASE_URL must start with https://")
        return value

    @model_validator(mode="after")
    def validate_login(self) -> Self:
        if (self.smtp_username is None) != (self.smtp_password is None):
            raise SettingsRule("Set both SMTP_USERNAME and SMTP_PASSWORD, or neither")
        # SMTP sign-in is ASCII only; anything else would fail at every send.
        if self.smtp_username is not None:
            password = self.smtp_password.get_secret_value()
            if not (self.smtp_username.isascii() and password.isascii()):
                raise SettingsRule("SMTP_USERNAME and SMTP_PASSWORD must be ASCII")
        return self
