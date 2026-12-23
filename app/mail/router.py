"""Email verification and self-service password reset.

`forgot` and `resend` answer before touching the database, so a known and an unknown
address take the same time. The lookup runs afterwards and waits for a slot; a crash or
a burst longer than the wait can drop it, and the user asks again.
"""

import asyncio
import logging
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, Response, status
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.datastructures import State

from app import tokens
from app.db import get_session
from app.mail.codes import (
    EmailKind,
    code_owner,
    drop_waiting_mail,
    queue_email,
    spend_code,
    void_codes,
)
from app.models import User
from app.schemas import AcceptedResponse, CodeRequest, EmailRequest, ResetRequest
from app.security import PasswordService, get_current_user_id, hold_user, lock_user
from app.throttle import FailureKind, clear_failures

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/auth", tags=["auth"])
Session = Annotated[AsyncSession, Depends(get_session)]
Owner = Annotated[UUID, Depends(get_current_user_id)]

ACCEPTED_DETAIL = "If the account exists, an email is on its way"
INVALID_CODE = "Invalid or expired code"
# Lookups running at once per process, so a flood cannot take the database pool.
REQUEST_SLOTS = 4
# How long an accepted request waits for one before it is dropped.
REQUEST_WAIT_SECONDS = 10


def _invalid_code() -> HTTPException:
    return HTTPException(status.HTTP_400_BAD_REQUEST, detail=INVALID_CODE)


async def _queue_for(session: AsyncSession, email: str, kind: EmailKind) -> None:
    user = (
        await session.execute(select(User.id, User.email_verified_at).where(User.email == email))
    ).one_or_none()
    if user is None or (kind is EmailKind.VERIFY and user.email_verified_at is not None):
        return
    # The lock makes parallel requests count the hourly limit one after another.
    if await lock_user(session, user.id) is None:
        return
    await queue_email(session, user.id, kind)
    await session.commit()


async def _request_mail(state: State, email: str, kind: EmailKind) -> None:
    slots: asyncio.Semaphore = state.mail_requests
    try:
        async with asyncio.timeout(REQUEST_WAIT_SECONDS):
            await slots.acquire()
    except TimeoutError:
        state.mail_dropped += 1
        # A total since this process started.
        logger.warning("Mail request dropped: busy count=%d", state.mail_dropped)
        return

    try:
        async with state.session_factory() as session:
            await _queue_for(session, email, kind)
    except Exception as error:
        # The response has gone; database errors can quote the address.
        logger.error("Mail request failed exception=%s", type(error).__name__)
    finally:
        slots.release()


def _accept(
    request: Request, background: BackgroundTasks, payload: EmailRequest, kind: EmailKind
) -> AcceptedResponse:
    background.add_task(_request_mail, request.app.state, str(payload.email), kind)
    return AcceptedResponse(detail=ACCEPTED_DETAIL)


@router.post("/password/forgot", response_model=AcceptedResponse, status_code=202)
async def forgot_password(
    payload: EmailRequest, request: Request, background: BackgroundTasks
) -> AcceptedResponse:
    return _accept(request, background, payload, EmailKind.RESET)


@router.post("/email/resend", response_model=AcceptedResponse, status_code=202)
async def resend_verification(
    payload: EmailRequest, request: Request, background: BackgroundTasks
) -> AcceptedResponse:
    return _accept(request, background, payload, EmailKind.VERIFY)


# Signed in: a mail click alone must not verify an account someone else registered with
# this address and holds the password for.
@router.post("/email/verify", status_code=status.HTTP_204_NO_CONTENT)
async def verify_email(payload: CodeRequest, owner_id: Owner, session: Session) -> Response:
    await hold_user(session, owner_id)
    # Another account's code is refused like an unknown one, and stays unspent.
    if await code_owner(session, payload.code, EmailKind.VERIFY) != owner_id:
        raise _invalid_code()
    if not await spend_code(session, payload.code, EmailKind.VERIFY):
        raise _invalid_code()
    await session.execute(
        update(User)
        .where(User.id == owner_id, User.email_verified_at.is_(None))
        .values(email_verified_at=func.clock_timestamp())
    )
    await session.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/password/reset", status_code=status.HTTP_204_NO_CONTENT)
async def reset_password(payload: ResetRequest, request: Request, session: Session) -> Response:
    # A bad code is refused before Argon2 runs.
    user_id = await code_owner(session, payload.code, EmailKind.RESET)
    if user_id is None:
        raise _invalid_code()
    await session.rollback()

    passwords: PasswordService = request.app.state.passwords
    new_hash = await passwords.hash(payload.new_password)
    if await lock_user(session, user_id) is None:
        raise _invalid_code()
    if not await spend_code(session, payload.code, EmailKind.RESET):
        raise _invalid_code()

    # The code proves control of the address, so it also verifies it.
    await session.execute(
        update(User)
        .where(User.id == user_id)
        .values(
            password_hash=new_hash,
            email_verified_at=func.coalesce(User.email_verified_at, func.clock_timestamp()),
        )
    )
    await tokens.revoke_all(session, user_id)
    # A newer mail may be mid-send: its drafted code must not start working after this.
    await void_codes(session, user_id, EmailKind.RESET)
    await drop_waiting_mail(session, user_id, EmailKind.RESET)
    await clear_failures(session, user_id, FailureKind.PASSWORD)
    await session.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
