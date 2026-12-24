# Backups, checks and timers

## Once, on the server

1. Fill in `/etc/fastapi/restic.env` (repository and password) and `status.env`
   (`ALERT_TO`, optionally `PING_URL`). Keep the restic password somewhere else too.
2. After the first deploy: `sudo python3 scripts/prod_backup.py init`
3. `sudo python3 scripts/prod_backup.py run`
4. `sudo python3 scripts/prod_restore_test.py`
5. `sudo python3 scripts/prod_backup.py prune`
6. Install the timers:

```bash
sudo cp docker/systemd/fastapi-* /etc/systemd/system/
```

```bash
sudo systemctl daemon-reload
```

```bash
for t in backup prune restore-test status certs; do sudo systemctl enable --now fastapi-$t.timer; done
```

The timers run the scripts saved with the running release, in `/var/lib/fastapi/current`.

| Timer | When (UTC) |
|---|---|
| backup | daily 02:30 |
| restore test | Sunday 03:30 |
| prune: 14 daily and 8 weekly are kept | Sunday 04:30 |
| certificate renewal | 05:00 and 17:00 |
| status | every 5 minutes |

## How uploads work

A dump stays on the server until the repository lists it. Each run sends every kept dump,
newest first, even when it cannot make a new one. A snapshot carries the time of its dump,
so `latest` is the newest data. restic saves a snapshot even when it
could not read a file, so a snapshot gets the tag `complete` only once both files are seen in
it whole. `latest`, `list`, the restore test and the retention count only those, and the dump
stays on the server until then. The prune removes untagged snapshots after 14 days. The alert after 26 hours means that the newest backup off
the server is older than that.

A killed restic leaves its lock on the repository. The nightly backup and the prune run
`restic unlock` first, which removes a lock only once it is 30 minutes old, never a live
one. So a rerun within 30 minutes of the kill can fail on the lock and keep its dump; the
next one after that completes. A run, by hand or by timer, ends itself within 12 hours
(backup), 10 (prune) or 5 (restore test), an hour before its unit would.

## What is not covered

- Up to 24 hours of changes are lost in a restore.
- Without `PING_URL`, nothing reports a server that is down, a timer that stopped or SMTP
  that no longer works.
- The count of refused mail starts again when a deploy recreates the mailer.
- A deleted account stays in the backups for up to 8 weeks.
- After a rollback to a release from before the backups, the nightly backup fails.
- `/etc/fastapi` is not backed up: keep its values in a password manager.
