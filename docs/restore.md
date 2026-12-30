# Restore from a backup

A restore goes into an empty database only. You lose what changed after the backup, up to
24 hours.

## What a restore changes

- Every login and mailed code stops working.
- Unfinished rewrites fail. One whose call to OpenAI had started is marked
  `needs_reconciliation`. None runs again.
- Unsent mail is dropped. Unused invites are revoked: create new ones.

## What it cannot repair

- A password changed after the backup is the old one again.
- An account deleted after the backup is back. Delete it again.
- Items and rewrites made or changed after the backup are gone.
- The daily rewrite counts are those of the backup.

## Steps, on a new server

1. Set the server up as for a first deploy ([production.md](production.md), "Server"):
   Docker, `gh` 2.68 or newer from GitHub's repository, a clone of the repository.
2. `sudo python3 scripts/init_prod_env.py --domain <domain>`
3. Fill in `openai.env`, `mail.env` and `restic.env` in `/etc/fastapi`. `restic.env` needs
   the same repository and password as before.
4. Point DNS at the server, then
   `sudo python3 scripts/prod_certs.py issue --agree-tos --email <you>`.
5. `sudo python3 scripts/prod_backup.py list` shows the snapshots.
6. `git checkout --detach <commit>`: the release that ran before, or a newer one.
7. `sudo python3 scripts/prod_restore.py <commit> <snapshot id>`. It opens the site at the end.
   Give the id, not `latest`: a newer snapshot may appear between two runs.
8. `sudo python3 scripts/prod_status.py --print`
9. Tell every user to reset their password. A password they changed after the backup is the
   old one again, and whoever knew the old one can sign in until they do.
10. Delete the accounts that were deleted after the backup, and send new invites.
11. Take a backup and test it: `sudo python3 scripts/prod_backup.py run`, then
    `sudo python3 scripts/prod_restore_test.py`. **Do not run `init`**: the repository
    exists. **Do not run `prune`**: see "Keep the snapshot you restored from".
12. Install the timers: step 6 of [backup.md](backup.md). Without them this server takes no
    backups and sends no alerts. Then hold the prune timer, as below.

## Keep the snapshot you restored from

The prune, each Sunday 04:30 UTC, keeps only the last backup of each day. A later backup on
the same UTC day, such as the one in step 11, makes it delete the earlier one. Hold it until
you are satisfied with the restored data: [not run]

```bash
sudo systemctl disable --now fastapi-prune.timer
```

Then start it again. It may prune at once, if a Sunday passed meanwhile: [not run]

```bash
sudo systemctl enable --now fastapi-prune.timer
```

Backups go on while it is held. A long hold raises the "no prune" alert.

## On the same server

The database must be empty, so its volume has to go first. This deletes the current data:
make a backup of it, or be sure you do not need it.

First hold the prune timer: see "Keep the snapshot you restored from".

1. `sudo python3 scripts/prod_backup.py run`, if the database still answers.
2. Stop the stack: `sudo docker compose -p fastapi-prod down`. Never add `-v`.
3. `sudo docker volume rm fastapi-prod_postgres_data`
4. Continue from step 5 above. The timers are already installed; skip step 12.

## If a restore stops

Run the same command again. If the backup was already loaded, it is not loaded twice.

If it fails because the repository is locked, a killed restic left its lock. A restore does
not remove it. Once the lock is 30 minutes old, run this and then the restore again. It
leaves a live lock alone; never add `--remove-all`. On a server that already runs a
release, with `dc` from [production.md](production.md), "The `dc` shortcut": [not run]

```bash
dc --profile ops run --rm restic unlock
```

On a new server `dc` does not work yet. From `/opt/fastapi`: [not run]

```bash
sudo docker compose -p fastapi-prod --env-file /etc/fastapi/prod.env -f compose.prod.yaml --profile ops run --rm restic unlock
```
