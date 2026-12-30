"""Restore a backup into an empty database and start the app.

    sudo python3 scripts/prod_restore.py <commit> <snapshot|latest>
    sudo python3 scripts/prod_restore.py <commit> --folder <a kept backup folder>

The checkout must be at the commit, as for a deploy. See docs/restore.md.

    check --> verify and pull images --> fetch, check manifest --> new JWT_SECRET
          --> stop edge and app --> db must be empty --> dump + clean-up, one transaction
          --> migrate --> start app --> probe sign-up --> start edge --> smoke --> record

Unfinished rewrites, unsent mail, codes and logins do not survive: scripts/prod_restore.sql.

A run that is stopped can be run again. The load's own transaction writes the backup's
digest into the database's comment, so it is there only if the load committed. A database
with tables is accepted only with that comment and no release.env, which every finished
deploy or restore writes.

Standard library only: it runs on the server's own Python.
"""

import argparse
import os
import secrets
import shlex
import sys
from pathlib import Path
from runpy import run_path

backup = run_path(str(Path(__file__).with_name("prod_backup.py")))
deploy = backup["deploy"]
DeployError = deploy["DeployError"]

CLEAN_UP = Path(__file__).with_name("prod_restore.sql")
# Printed by the release's own image: the schema revisions it can upgrade from.
REVISIONS = (
    "from alembic.config import Config; from alembic.script import ScriptDirectory\n"
    "for r in ScriptDirectory.from_config(Config('alembic.ini')).walk_revisions():\n"
    "    print(r.revision)\n"
)
COMMENT = (
    "SELECT coalesce(shobj_description(oid, 'pg_database'), '') FROM pg_database"
    " WHERE datname = current_database()"
)
TABLES = (
    "SELECT count(*) FROM information_schema.tables"
    " WHERE table_schema NOT IN ('pg_catalog', 'information_schema')"
)


class _Restorer(deploy["_Deployer"]):
    def _query(self, release: Path, query: str) -> str:
        command = ["psql", "-U", "app", "-d", "app", "-At", "-c", query]
        return self._compose(release, *deploy["EXEC"], "db", *command).strip()

    def _check_empty(self, release: Path, digest: str) -> bool:
        """True when there is nothing yet; False when this backup is already loaded."""
        if self._query(release, TABLES) == "0":
            return True
        comment = self._query(release, COMMENT)
        # release.env means a deploy or restore finished since: the data is live.
        if comment.startswith("restore:") and not self.current.exists():
            _, loaded, created = comment.split(":", 2)
            if loaded == digest:
                return False
            raise DeployError(
                f"the database holds an unfinished restore of the backup made {created}: "
                "run again with that snapshot, or remove the postgres_data volume"
            )
        raise DeployError(
            "the database is not empty. A restore never overwrites data: "
            "remove the postgres_data volume first, if that is what you mean"
        )

    def _rotate_jwt_secret(self) -> None:
        """Access tokens from before the restore stop working."""
        path = self.config / "prod.env"
        lines = [
            f"JWT_SECRET={secrets.token_hex(32)}" if line.startswith("JWT_SECRET=") else line
            for line in path.read_text().splitlines()
        ]
        scratch = path.with_name("prod.env.tmp")
        handle = os.open(scratch, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, deploy["PRIVATE_FILE"])
        with os.fdopen(handle, "w") as file:
            file.write("\n".join(lines) + "\n")
        scratch.replace(path)

    def restore(self, commit: str, snapshot: str, folder: Path | None) -> None:
        self._check_commit(commit)
        self._check_checkout(commit)
        self._check_host()
        self.stack = self._files_of(commit)
        app = self._verified(deploy["IMAGE"], commit)
        database = self._verified(deploy["POSTGRES_IMAGE"], commit)
        self._prepare(deploy["_Release"](app=app, migrate=app, postgres=database))

        fetched = folder is None
        restored = False
        try:
            folder = folder or backup["fetch_snapshot"](self, self.candidate, snapshot)
            self._load(folder)
            restored = True
        finally:
            # A fetched dump holds every account in the clear: it goes however this ends.
            # A folder the operator gave stays until it has been restored.
            if (fetched or restored) and (self.state / "restore").is_dir():
                backup["empty_folder"](self.state / "restore")

    def _load(self, folder: Path) -> None:
        # Everything that can be refused without a database, before the site is touched.
        manifest = backup["read_manifest"](folder)
        command = ["run", "--rm", "--no-deps", "migrate", "python", "-c", REVISIONS]
        if manifest["head"] not in self._compose(self.candidate, *command).split():
            raise DeployError("the backup's schema is newer than this release: use a newer commit")
        digest = manifest["sha256"]
        deploy["_say"](f"Restoring the backup made {manifest['created']}", sys.stdout)
        # A stopped database of this server is started as recorded and looked into first.
        looked = self.current if self.current.exists() else self.candidate
        if self.current.exists() and not self._database_runs(self.current):
            running = deploy["_read_release"](self.current)
            candidate = self.stack
            self.stack = self._files_of(running.app.commit)
            self._up(self.current, "--no-deps", "db")
            self.stack = candidate
        if self._database_runs(looked):
            self._check_empty(self.candidate, digest)

        self._rotate_jwt_secret()
        self.switching = True
        self._stop(self.candidate, "edge", *deploy["APP_SERVICES"])
        self._up(self.candidate, "--no-deps", "db")
        # A killed run's load may not have ended: looking now would find the database empty.
        backup["await_load"](self, self.candidate)
        empty = self._check_empty(self.candidate, digest)
        if empty:
            backup["check_contents"](self, self.candidate, folder, manifest)
        # Nothing to go back to from here: a failure leaves the site offline. Moved before
        # the load, so that release.env never stands beside a half-finished restore.
        if self.current.exists():
            self.current.replace(self.state / "release.before-restore.env")
        if empty:
            comment = f"restore:{digest}:{manifest['created']}"
            clean_up = CLEAN_UP.read_text()
            backup["load_dump"](self, self.candidate, folder, manifest, clean_up, comment)

        self._up(self.candidate, "--no-deps", "redis", "kafka")
        self._compose(self.candidate, "run", "--rm", "--no-deps", "topic-init")
        self._compose(self.candidate, "run", "--rm", "--no-deps", "migrate")
        self._switch()


def main(argv: list[str], run=backup["_run"], fetch=deploy["_fetch"], project: str = "") -> int:
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("--config-dir", type=Path, default=deploy["CONFIG_DIR"])
    parser.add_argument("commit")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("snapshot", nargs="?")
    source.add_argument("--folder", type=Path)
    args = parser.parse_args(argv)
    restorer = None
    try:
        if not deploy["COMMIT"].fullmatch(args.commit):
            raise DeployError("give the full 40-character commit")
        restorer = _Restorer(args.config_dir, run, fetch, project or deploy["PROJECT"])
        # No prune while a snapshot is being restored. Taken before the deploy lock, in the
        # order of every path that holds two: restore-test, backup, deploy.
        lock = restorer.state / "restore-test.lock"
        with backup["_waiting_lock"](lock, backup["LONG_WAIT_SECONDS"]):
            with deploy["_one_at_a_time"](restorer.state), deploy["_stop_signals"](restorer.stop):
                restorer.restore(args.commit, args.snapshot, args.folder)
    except (DeployError, OSError, ValueError) as error:
        deploy["_say"](f"FAIL: {error}", sys.stderr)
        if restorer and restorer.switching:
            again = f"sudo python3 scripts/prod_restore.py {shlex.join(argv)}"
            deploy["_say"](f"The site may be offline. Run again: {again}", sys.stderr)
        return 1
    deploy["_say"](f"DONE: restore {args.commit}", sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
