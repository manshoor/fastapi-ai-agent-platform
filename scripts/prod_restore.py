"""Restore a backup into an empty database and start the app.

    sudo python3 scripts/prod_restore.py <commit> <snapshot|latest>
    sudo python3 scripts/prod_restore.py <commit> --folder <a kept backup folder>

The checkout must be at the commit, as for a deploy. See docs/restore.md.

    check --> verify and pull images --> fetch, check manifest --> new JWT_SECRET
          --> stop edge and app --> db must be empty --> dump + clean-up, one transaction
          --> migrate --> start app --> probe sign-up --> start edge --> smoke --> record

Unfinished rewrites, unsent mail, codes and logins do not survive: scripts/prod_restore.sql.

A run that is stopped can be run again. <state>/restore.started names the backup whose
load was begun; a database that has tables is accepted only with that mark.

Standard library only: it runs on the server's own Python.
"""

import argparse
import os
import secrets
import shlex
import shutil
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
TABLES = (
    "SELECT count(*) FROM information_schema.tables"
    " WHERE table_schema NOT IN ('pg_catalog', 'information_schema')"
)


class _Restorer(deploy["_Deployer"]):
    @property
    def marker(self) -> Path:
        return self.state / "restore.started"

    def _check_empty(self, digest: str) -> bool:
        """True when there is nothing yet; False when this backup is already loaded."""
        query = ["psql", "-U", "app", "-d", "app", "-At", "-c", TABLES]
        count = self._compose(self.candidate, "exec", "-T", "db", *query).strip()
        if count == "0":
            return True
        if self.marker.exists() and self.marker.read_text().strip() == digest:
            return False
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

        # Everything that can be refused without a database, before the site is touched.
        folder = folder or backup["fetch_snapshot"](self, self.candidate, snapshot)
        manifest = backup["read_manifest"](folder)
        command = ["run", "--rm", "--no-deps", "migrate", "python", "-c", REVISIONS]
        if manifest["head"] not in self._compose(self.candidate, *command).split():
            raise DeployError("the backup's schema is newer than this release: use a newer commit")
        digest = manifest["sha256"]
        if self._database_runs(self.candidate):
            self._check_empty(digest)

        self._rotate_jwt_secret()
        self.switching = True
        self._compose(self.candidate, "stop", "edge", *deploy["APP_SERVICES"])
        self._up(self.candidate, "--no-deps", "db")
        if self._check_empty(digest):
            backup["check_contents"](self, self.candidate, folder, manifest)
            self.marker.write_text(digest + "\n")
            clean_up = CLEAN_UP.read_text()
            backup["load_dump"](self, self.candidate, folder, manifest, clean_up)

        # Nothing to go back to: a failure from here on leaves the site offline.
        if self.current.exists():
            self.current.replace(self.state / "release.before-restore.env")
        self._up(self.candidate, "--no-deps", "redis", "kafka")
        self._compose(self.candidate, "run", "--rm", "--no-deps", "topic-init")
        self._compose(self.candidate, "run", "--rm", "--no-deps", "migrate")
        self._switch()
        self.marker.unlink()
        shutil.rmtree(self.state / "restore", ignore_errors=True)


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
