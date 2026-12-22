"""Accounts: registration, login, refresh, sign-out, password change and deletion.

    login     read hash -> failure limit -> Argon2 (no transaction) -> lock user
              -> hash unchanged -> new refresh family
    password  Argon2 as above -> lock user -> hash unchanged -> new hash, revoke all
    delete    Argon2 -> lock user -> revoke all -> items in batches -> user row
    register  invite mode: check invite -> Argon2 -> claim invite -> insert user

Access tokens are stateless and last until they expire. Sign-out, password change and
deletion revoke refresh tokens at once.
"""

from datetime import timedelta
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Form, HTTPException, Request, Response, status
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError
from sqlalchemy import delete, insert, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app import tokens
from app.config import RegistrationMode, Settings
from app.db import get_session
from app.invites import claim_invite, forget_address, is_usable, set_invite_user
from app.mail.codes import EmailKind, drop_waiting_mail, queue_email, void_codes
from app.models import Item, User
from app.schemas import (
    AccountDeleteRequest,
    PasswordChangeRequest,
    RefreshRequest,
    RegisterRequest,
    TokenResponse,
    UserResponse,
)
from app.security import (
    PasswordService,
    create_access_token,
    get_current_user_id,
    hold_user,
    lock_user,
    require_user,
)
from app.throttle import FailureKind, add_failure, check_failures

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])
Session = Annotated[AsyncSession, Depends(get_session)]
Owner = Annotated[UUID, Depends(get_current_user_id)]

INVALID_INVITE = "Invalid invite"
WRONG_PASSWORD = "Invalid password"
# Items go in batches so no delete statement nears the database timeout.
DELETE_BATCH_ITEMS = 1000


def _invalid_credentials() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )


def _invalid_invite() -> HTTPException:
    return HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=INVALID_INVITE)


def _no_content() -> Response:
    return Response(status_code=status.HTTP_204_NO_CONTENT)


def _token_response(user_id: UUID, refresh_token: str, settings: Settings) -> TokenResponse:
    return TokenResponse(
        access_token=create_access_token(user_id, settings),
        token_type="bearer",
        expires_in=settings.auth_token_ttl_seconds,
        refresh_token=refresh_token,
    )


async def _check_throttle(session: AsyncSession, settings: Settings, user_id: UUID) -> None:
    await check_failures(
        session,
        user_id,
        FailureKind.PASSWORD,
        settings.auth_password_failure_limit,
        settings.auth_password_failure_window_seconds,
    )


async def _record_failure(session: AsyncSession, settings: Settings, user_id: UUID) -> None:
    # The account may have been deleted while Argon2 ran.
    if await lock_user(session, user_id) is None:
        return
    await add_failure(
        session, user_id, FailureKind.PASSWORD, settings.auth_password_failure_window_seconds
    )
    await session.commit()


async def _confirm_password(
    request: Request, session: AsyncSession, user_id: UUID, password: str
) -> str:
    """The stored hash once the signed-in user's password checks out."""
    settings: Settings = request.app.state.settings
    await require_user(session, user_id)
    await _check_throttle(session, settings, user_id)
    password_hash = await session.scalar(select(User.password_hash).where(User.id == user_id))
    # No transaction stays open while Argon2 runs.
    await session.rollback()

    passwords: PasswordService = request.app.state.passwords
    if password_hash is not None and await passwords.verify(password, password_hash):
        return password_hash
    await _record_failure(session, settings, user_id)
    # 403, not 401: the access token is fine.
    raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=WRONG_PASSWORD)


async def _lock_confirmed(session: AsyncSession, user_id: UUID, confirmed_hash: str) -> None:
    """Lock the user and refuse if the password changed after it was verified."""
    if await hold_user(session, user_id) != confirmed_hash:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=WRONG_PASSWORD)


@router.post("/register", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
async def register(payload: RegisterRequest, request: Request, session: Session) -> UserResponse:
    settings: Settings = request.app.state.settings
    email = str(payload.email)
    invite_only = settings.auth_registration_mode is RegistrationMode.INVITE

    # The invite is checked before anything that could tell whether the email exists, and
    # before Argon2, so a bad code costs no hashing.
    if invite_only:
        if payload.invite_code is None or not await is_usable(session, payload.invite_code, email):
            raise _invalid_invite()
        await session.rollback()

    passwords: PasswordService = request.app.state.passwords
    # Hashing happens before the next statement acquires a DB connection.
    password_hash = await passwords.hash(payload.password)
    try:
        invite_id = None
        if invite_only:
            invite_id = await claim_invite(session, payload.invite_code, email)
            if invite_id is None:
                raise _invalid_invite()
        result = await session.execute(
            insert(User)
            .values(email=email, password_hash=password_hash)
            .returning(User.id, User.email, User.created_at)
        )
        user = result.one()
        if invite_id is not None:
            await set_invite_user(session, invite_id, user.id)
        if settings.auth_email_verification_required:
            await queue_email(session, user.id, EmailKind.VERIFY)
        await session.commit()
    except IntegrityError as error:
        await session.rollback()
        original = error.orig
        constraint_error = original.__cause__ or original
        if (
            getattr(original, "sqlstate", None) == "23505"
            and getattr(constraint_error, "constraint_name", None) == "uq_users_email"
        ):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Email already registered",
            ) from error
        raise
    return UserResponse(id=user.id, email=user.email, created_at=user.created_at)


@router.post("/login", response_model=TokenResponse)
async def login(
    request: Request,
    session: Session,
    username: Annotated[str, Form()],
    password: Annotated[str, Form(min_length=12, max_length=128)],
) -> TokenResponse:
    # Reuse registration's exact email normalization and password bounds before
    # any hashing. The global request-body limit also bounds raw form parsing.
    try:
        credentials = RegisterRequest(email=username, password=password)
    except ValidationError as error:
        errors = []
        for entry in error.errors(include_input=False, include_context=False, include_url=False):
            field = "username" if entry["loc"] == ("email",) else "password"
            errors.append({**entry, "loc": ("body", field)})
        raise RequestValidationError(errors) from error

    result = await session.execute(
        select(User.id, User.password_hash).where(User.email == str(credentials.email))
    )
    user = result.one_or_none()
    settings: Settings = request.app.state.settings
    if user is not None:
        # 429 before Argon2 runs, so a throttled account costs no hashing. Unknown emails
        # are never counted: nobody can fill the counter of an account that does not exist.
        await _check_throttle(session, settings, user.id)
    # Neither the real nor the dummy verification holds an open transaction.
    await session.rollback()

    passwords: PasswordService = request.app.state.passwords
    password_hash = user.password_hash if user is not None else passwords.dummy_hash
    verified = await passwords.verify(credentials.password, password_hash)
    if user is not None and not verified:
        await _record_failure(session, settings, user.id)
    if not verified or user is None:
        raise _invalid_credentials()

    # A password change or deletion may have committed while Argon2 ran: check again under
    # the lock, so its revocation cannot be followed by a new refresh token.
    if await lock_user(session, user.id) != password_hash:
        raise _invalid_credentials()
    lifetime = timedelta(seconds=settings.auth_refresh_token_ttl_seconds)
    refresh_token = await tokens.start_family(session, user.id, lifetime)
    await session.commit()
    return _token_response(user.id, refresh_token, settings)


@router.post("/refresh", response_model=TokenResponse)
async def refresh(payload: RefreshRequest, request: Request, session: Session) -> TokenResponse:
    rotated = await tokens.rotate_refresh(session, payload.refresh_token)
    # Commit either way: reuse ends the login.
    await session.commit()
    if rotated is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )
    user_id, refresh_token = rotated
    return _token_response(user_id, refresh_token, request.app.state.settings)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
async def logout(payload: RefreshRequest, session: Session) -> Response:
    await tokens.revoke_token_family(session, payload.refresh_token)
    await session.commit()
    return _no_content()


@router.post("/logout-all", status_code=status.HTTP_204_NO_CONTENT)
async def logout_all(owner_id: Owner, session: Session) -> Response:
    await hold_user(session, owner_id)
    await tokens.revoke_all(session, owner_id)
    await session.commit()
    return _no_content()


@router.post("/password", status_code=status.HTTP_204_NO_CONTENT)
async def change_password(
    payload: PasswordChangeRequest, request: Request, owner_id: Owner, session: Session
) -> Response:
    confirmed_hash = await _confirm_password(request, session, owner_id, payload.current_password)
    passwords: PasswordService = request.app.state.passwords
    new_hash = await passwords.hash(payload.new_password)

    await _lock_confirmed(session, owner_id, confirmed_hash)
    await session.execute(update(User).where(User.id == owner_id).values(password_hash=new_hash))
    await tokens.revoke_all(session, owner_id)
    await void_codes(session, owner_id, EmailKind.RESET)
    await drop_waiting_mail(session, owner_id, EmailKind.RESET)
    await session.commit()
    return _no_content()


@router.delete("/me", status_code=status.HTTP_204_NO_CONTENT)
async def delete_account(
    payload: AccountDeleteRequest, request: Request, owner_id: Owner, session: Session
) -> Response:
    confirmed_hash = await _confirm_password(request, session, owner_id, payload.password)

    # Sign out first: a delete that stops part-way leaves no session that can be refreshed.
    await _lock_confirmed(session, owner_id, confirmed_hash)
    await tokens.revoke_all(session, owner_id)
    # Before the user row goes: a registration holding one of these invites cannot
    # deadlock with this transaction.
    await forget_address(session, owner_id)
    await session.commit()

    # Cached item details expire within CACHE_TTL_MS (at most 5 s).
    batch = select(Item.id).where(Item.owner_id == owner_id).limit(DELETE_BATCH_ITEMS)
    while True:
        removed = await session.execute(delete(Item).where(Item.id.in_(batch)))
        await session.commit()
        if removed.rowcount < DELETE_BATCH_ITEMS:
            break

    # The cascade removes everything else the user owns, including items created meanwhile.
    await session.execute(delete(User).where(User.id == owner_id))
    await session.commit()
    return _no_content()
