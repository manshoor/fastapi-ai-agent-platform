"""Operator commands: ``python -m app.admin <group> <command>``.

    invite create [--email ADDRESS] [--days N]
    invite list
    invite revoke ID
    status

Each group adds its own parser in `_parser` and sets `run`, an async function of
(session, arguments) that returns the exit code. Only database settings are needed.
"""

import argparse
import asyncio
import json
import sys
from datetime import timedelta
from uuid import UUID

from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import DatabaseSettings
from app.db import create_engine, create_session_factory
from app.invites import create_invite, list_invites, revoke_invite
from app.schemas import EmailRequest
from app.status import read_status

DEFAULT_INVITE_DAYS = 7
MAX_INVITE_DAYS = 90


async def _create(session: AsyncSession, arguments: argparse.Namespace) -> int:
    created = await create_invite(
        session, email=arguments.email, lifetime=timedelta(days=arguments.days)
    )
    await session.commit()
    # The only time the code exists outside the recipient's hands.
    print(f"id: {created.id}")
    print(f"code: {created.code}")
    print(f"expires: {created.expires_at.isoformat()}")
    return 0


def _state(row) -> str:
    if row.used_at is not None:
        return "used"
    if row.revoked_at is not None:
        return "revoked"
    return "expired" if row.expired else "open"


async def _list(session: AsyncSession, arguments: argparse.Namespace) -> int:
    for row in await list_invites(session):
        print(f"{row.id}  {_state(row)}  {row.expires_at.isoformat()}  {row.email or '-'}")
    return 0


async def _revoke(session: AsyncSession, arguments: argparse.Namespace) -> int:
    if not await revoke_invite(session, arguments.id):
        print("No open invite has that id", file=sys.stderr)
        return 1
    await session.commit()
    print("Revoked")
    return 0


async def _status(session: AsyncSession, arguments: argparse.Namespace) -> int:
    found = await read_status(session)
    # One line: scripts/prod_status.py reads the last line of the output.
    print(json.dumps(found))
    return 1 if found["alerts"] else 0


def _email(value: str) -> str:
    try:
        return str(EmailRequest(email=value).email)
    except ValidationError:
        raise argparse.ArgumentTypeError("not an email address") from None


def _days(value: str) -> int:
    days = int(value)
    if not 1 <= days <= MAX_INVITE_DAYS:
        raise argparse.ArgumentTypeError(f"must be 1 to {MAX_INVITE_DAYS}")
    return days


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m app.admin")
    groups = parser.add_subparsers(required=True)

    invite = groups.add_parser("invite", help="invite codes").add_subparsers(required=True)
    create = invite.add_parser("create", help="create one single-use invite")
    create.add_argument("--email", type=_email, help="only this address may use it")
    create.add_argument("--days", type=_days, default=DEFAULT_INVITE_DAYS)
    create.set_defaults(run=_create)
    invite.add_parser("list", help="newest invites").set_defaults(run=_list)
    revoke = invite.add_parser("revoke", help="stop an unused invite")
    revoke.add_argument("id", type=UUID)
    revoke.set_defaults(run=_revoke)
    groups.add_parser("status", help="queue ages and failures").set_defaults(run=_status)
    return parser


async def _execute(arguments: argparse.Namespace) -> int:
    engine = create_engine(DatabaseSettings())
    try:
        async with create_session_factory(engine)() as session:
            return await arguments.run(session, arguments)
    finally:
        await engine.dispose()


def main(argv: list[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    try:
        return asyncio.run(_execute(arguments))
    except Exception as error:
        # Database errors can carry the connection string: print the class only.
        print(f"Command failed: {type(error).__name__}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
