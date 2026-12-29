# Production guide

One server, Docker Compose, the files of `compose.prod.yaml`. Accounts, items and rewrites
are on. RAG and the assistant are off.

Backups, timers and their gaps: [backup.md](backup.md). Restore: [restore.md](restore.md).

## How far each command is tested

No command here has run on Linux or on a real server. Each block is marked:

- **[stand-in]** run on a developer Mac against this Compose file with stand-in images, a
  test certificate authority, a fake OpenAI and SMTP, and other paths and ports. `sudo`,
  the fixed paths and the image signature checks were replaced.
- **[not run]** never run.

## Before the launch day

- Set `FIRST_RELEASE` (below). While it is empty, every deploy and rollback is refused.
- Have ready: a Hetzner account, the domain, an OpenAI key made for this app, an SMTP
  account with a verified sender, and an S3 bucket with its own key pair.

### `FIRST_RELEASE`

The oldest commit the server may run. It must contain the backup scripts: after a rollback
to an older one, the nightly backup fails. Use the merge commit of pull request 33, or a
later commit of `main`. Run this on your own computer, not on the server: it needs a `gh`
that is signed in. [not run]

```bash
gh pr view 33 --repo manshoor/fastapi-ai-agent-platform --json mergeCommit --jq .mergeCommit.oid
```

On a branch, put all 40 characters into this line of `scripts/prod_deploy.py`, keeping its
form, then open a pull request and merge it:

```python
FIRST_RELEASE = "<40-character commit>"
```

The server reads the line from `origin/main`. Deploy that merge or a later commit.

## DNS

One `A` record for the API host name to the server's IPv4 address. **No `AAAA` record**:
remove any the provider added. [not run]

```bash
dig +short A api.example.com
```

```bash
dig +short AAAA api.example.com
```

The first prints the server's address, the second nothing. [not run]

## Server

Ubuntu 24.04. All of this section is [not run].

- **At least 8 GB of RAM.** Size by the container limits, not by use: the services that stay
  up may take 5440 MiB together, deploys, backups and restore tests add containers of up to
  512 MiB each, and the system needs its own. One 20-user load test, not on a server, used
  about 905 MiB.
- SSH with keys only. In `/etc/ssh/sshd_config.d/10-keys.conf` set `PasswordAuthentication no`
  and `PermitRootLogin prohibit-password`, then `sudo systemctl reload ssh`. Keep the first
  session open until a second one has signed in.
- Firewall: use the **Hetzner Cloud Firewall**, inbound TCP 22, 80 and 443 only. `ufw` on
  the server does not filter the ports Docker publishes.
- Security updates: `sudo apt install unattended-upgrades`. The clock must be synchronised
  (`timedatectl` says so): tokens and certificates depend on it.
- Docker Engine 25 or newer with the Compose and buildx plugins, from
  [Docker's apt repository](https://docs.docker.com/engine/install/ubuntu/). Compose 2.39.3
  or newer is recommended: an older one lets a plain `dc exec` enter a `compose run`
  container that happens to be running. The scripts ask for the service's own container, so
  they run with 2.30 or newer.
- `git`, `openssl`, `python3` (3.12).
- `gh` 2.68.0 or newer, from
  [GitHub's apt repository](https://github.com/cli/cli/blob/trunk/docs/install_linux.md).
  **Not Ubuntu's own package**: 24.04 ships 2.45.0, which cannot verify the images, and the
  deploy refuses it. Check with `gh --version`. No `gh auth login` is needed: the check was
  run logged out with 2.108.0 on a Mac; for 2.68.0 this is read from its source, not run.

```bash
sudo git clone https://github.com/manshoor/fastapi-ai-agent-platform.git /opt/fastapi
```

Every `scripts/` command below runs from `/opt/fastapi`.

## Secrets: where each one goes

All files are in `/etc/fastapi`, mode 600, typed on the server, without quotes. None goes
into git, a chat or a ticket. Keep a copy of each in a password manager.

| File | Holds | Read by |
|---|---|---|
| `prod.env` | domain, database password, `JWT_SECRET` (generated) | Compose |
| `openai.env` | `OPENAI_API_KEY` | worker |
| `mail.env` | `SMTP_HOST`, `SMTP_FROM`, `SMTP_PORT`, `SMTP_SECURITY`, user and password | mailer, alerts |
| `restic.env` | repository, `RESTIC_PASSWORD`, S3 key pair | backups |
| `status.env` | `ALERT_TO`, optional `PING_URL` | status check |

Without the restic password the backups cannot be read.

## First deploy

1. Create the folders and generated secrets. [stand-in]

```bash
sudo python3 scripts/init_prod_env.py --domain api.example.com
```

2. Fill in `openai.env`, `mail.env`, `restic.env` and `status.env`.
3. Test the certificate request, then get the certificate. Ports 80 and 443 and the DNS
   record must be in place. [stand-in, against a test certificate authority]

```bash
sudo python3 scripts/prod_certs.py check --agree-tos
```

```bash
sudo python3 scripts/prod_certs.py issue --agree-tos --email you@example.com
```

4. Deploy a commit of `main` for which CI published images. [stand-in]

```bash
sudo git fetch origin main
```

```bash
sudo git checkout --detach <commit>
```

```bash
sudo python3 scripts/prod_deploy.py deploy <commit>
```

The site answers once the smoke test passes. The script then watches for 30 seconds for a
service that keeps restarting, and ends with `DONE: deploy <commit>`.

5. **First alert email**, before any backup exists. It must arrive at `ALERT_TO` and name
   `backup`, `restore-test` and `prune`. The command ends with status 1. [not run]

```bash
sudo python3 scripts/prod_status.py
```

6. **First backup**, then the **first restore test**, then the first prune. `run` and
   `prune` are [stand-in]; the restore test is [stand-in] with a fake restic; `init` is
   [not run].

```bash
sudo python3 scripts/prod_backup.py init
```

```bash
sudo python3 scripts/prod_backup.py run
```

```bash
sudo python3 scripts/prod_restore_test.py
```

```bash
sudo python3 scripts/prod_backup.py prune
```

7. Run the status check again: an "all clear" mail must arrive. [not run]

```bash
sudo python3 scripts/prod_status.py
```

8. Install the timers: step 6 of [backup.md](backup.md). [not run]

## The `dc` shortcut

Used below to reach the running stack. Type it once per shell. [stand-in]

```bash
dc() { sudo docker compose -p fastapi-prod --env-file /etc/fastapi/prod.env --env-file /var/lib/fastapi/release.env -f /var/lib/fastapi/current/compose.prod.yaml "$@"; }
```

Never run `dc up` or `dc down -v` by hand: releases go through `prod_deploy.py`, and `-v`
deletes the database.

## First invites

Sign-up needs a single-use invite. The code is shown once. [stand-in]

```bash
dc exec api python -m app.admin invite create --email person@example.com
```

```bash
dc exec api python -m app.admin invite list
```

```bash
dc exec api python -m app.admin invite revoke <id>
```

Without `--email` any address can use it. `--days` sets its life (7, at most 90). The person
registers with `email`, `password` and `invite_code` (see the README, "Invite-only
registration"), then verifies the address with the mailed code before rewrites work.

## Day to day

[stand-in]

```bash
sudo python3 scripts/prod_status.py --print
```

```bash
dc ps
```

```bash
dc logs --since 1h mailer
```

```bash
dc restart mailer
```

## Upgrade

[stand-in, with locally built images]

```bash
sudo git fetch origin main
```

```bash
sudo git checkout --detach <commit>
```

```bash
sudo python3 scripts/prod_deploy.py deploy <commit>
```

Then install the timer units of the new commit: a release may have changed them. [not run]

```bash
sudo cp docker/systemd/fastapi-* /etc/systemd/system/
```

```bash
sudo systemctl daemon-reload
```

The site is down while the app restarts. The database is dumped to
`/var/lib/fastapi/backups` first. A failure after the migration starts the previous app
again. Add `--postgres` to move the database image too, and `--recreate-stores` when the
script says a release would recreate `db`, `redis` or `kafka`.

A release that adds an app service or changes a `networks:` entry: check `dc ps` after it.

## Rollback

Moves the app only. The database and its schema stay. [stand-in]

```bash
sudo git checkout --detach <older commit>
```

```bash
sudo python3 scripts/prod_deploy.py rollback <older commit>
```

The commit that runs now is in `/var/lib/fastapi/release.env`, as `APP_COMMIT`.

## When a deploy does not finish

| Message | What to do |
|---|---|
| `the database runs ... not the recorded` | Run the repair command it prints, then deploy again |
| `the mailer would not start with mail.env` | Fix the setting named above the message |
| `<service> keeps restarting` | `dc logs --since 10m <service>`, fix, deploy again |
| `holds the lock` | Wait: a command of a stopped run ends by itself. Most steps end within two hours, a restic step within 12, a restore's load only when it is done |
| `the site is offline` or a killed run | Run the same command again: it first serves the recorded release |
| `the certificate ends within a day` | Run the `prod_certs.py issue` command it prints, then deploy |

**A kill part way through a deploy** (`kill -9`, a power cut, a reboot) can leave the site
offline. It stays offline: no timer and no restart policy brings it back. Run the same
deploy command again. That first rerun can fail with `exited (137)`: run the same command
once more.

When systemd stops a unit during `pg_dump` or a load, `deploy.lock` can be free while the
work ends inside the database container: wait a few minutes before you deploy.

While a deploy has left the edge stopped (`/var/lib/fastapi/edge.stopped`),
`prod_certs.py` keeps the app stopped and the site answers 502. Do not delete the file.

## Restore

Follow [restore.md](restore.md). Two rules:

- One restic repository per server. A second server, a test one included, gets its own:
  `latest` picks the newest backup in it, and the prune treats all of it as one history.
- A restore needs an empty database: no tables and no views.

`prod_backup.py list` shows only snapshots tagged `complete`, the ones seen to hold the whole
dump. A restore refuses any other.

A dump that is cut but agrees with its manifest is refused only after `JWT_SECRET` has been
changed and the database started. No data is written: run again with an older snapshot.

A restore first waits, up to 3 hours, for a running prune or restore test. A load has no
time limit. If it says the load `may still be running`, wait until
`dc exec db flock /tmp/load.lock true` returns before you do anything else.

Passwords changed after the dump was made go back to the
old ones: tell every user to reset.

## Changing a secret

In every case: edit the file, then apply it as below. "Recorded commit" is `APP_COMMIT` in
`release.env`, checked out in `/opt/fastapi`.

**OpenAI key, SMTP settings.** Revoke the old key at the provider after the deploy. [stand-in]

```bash
sudo python3 scripts/prod_deploy.py deploy <recorded commit>
```

If it answers `older than the database schema` (after a rollback), use `rollback` with the
same commit.

**`JWT_SECRET`.** Make a new one, put it in `prod.env`, deploy as above. Every access token
stops working at once; clients get a new one with their refresh token. If a refresh token
may be stolen too, the user changes their password. [stand-in]

```bash
openssl rand -hex 32
```

**Database password.** Never put it in a command: it would show in the process list and in
logs. The site has errors between `\password` and the end of the deploy.

Make one, and put it in `prod.env` as `POSTGRES_PASSWORD`, in an editor. [not run]

```bash
openssl rand -hex 24
```

Then set it in the database: type `\password app` at the prompt, paste it twice, then
`\q`. [not run]

```bash
dc exec db psql -U app -d app
```

Deploy. [stand-in]

```bash
sudo python3 scripts/prod_deploy.py deploy <recorded commit> --recreate-stores
```

**S3 key pair.** Edit `restic.env`, run `sudo python3 scripts/prod_backup.py run`, then
delete the old pair. [not run]

**Restic password.** This changes it in the repository and asks for the new one. Put the new
one in `restic.env` at once: until then backups fail. [not run]

```bash
dc --profile ops run --rm restic key passwd
```

**`ALERT_TO`, `PING_URL`.** Edit `status.env`. The next run reads it. [not run]

## Alerts

One mail when a problem starts, one a day while it lasts, one when it clears. The same
lines: `sudo journalctl -u fastapi-status` [not run].

| Alert | Means | Do |
|---|---|---|
| `site` | `/health/ready` through the edge fails | `dc ps`, `dc logs --since 10m edge api` |
| `container-<name>` | that service is not running or unhealthy | `dc logs --since 10m <name>`, `dc restart <name>` |
| `container-list` | Docker does not answer | `sudo systemctl status docker` |
| `app` | database or API down, or nothing deployed | `dc logs --since 10m db api` |
| `mail-waiting` | mail unsent for 15 minutes | check the SMTP password, `dc logs mailer` |
| `mail-refused` | the mail server refused recipients | check the sender is verified and the provider's bounce list |
| `mail-log` | the mailer's log cannot be read | `dc ps mailer` |
| `rewrite-waiting` | a rewrite waits over 5 minutes | `dc logs worker dispatcher kafka` |
| `events-unpublished` | events do not reach Kafka | `dc logs dispatcher kafka` |
| `rewrite-unknown` | a call to OpenAI ended without a known result, last 24 h | check OpenAI usage; it is never retried; the user may ask again, which may charge again. Clears after a day |
| `rewrites-failing` | over 5 failures in an hour | `dc logs worker`; check the OpenAI key, credit and status page |
| `certificate` | under 21 days left | `sudo python3 scripts/prod_certs.py renew`, `journalctl -u fastapi-certs`. See below |
| `backup` | no upload for 26 hours | `journalctl -u fastapi-backup`, then `prod_backup.py run`. A locked repository: see below |
| `restore-test` | none passed for 8 days | `journalctl -u fastapi-restore-test`, then `prod_restore_test.py` |
| `prune` | old backups were not pruned for 8 days | `journalctl -u fastapi-prune`, then `prod_backup.py prune` |
| `disk` | under 10 GiB free | `df -h`, `sudo docker system df`; old images and `backups/nightly` |
| `lock` | `deploy.lock` is held for over an hour: a deploy, restore, backup or certificate run is stuck, or a large restore is still loading | `ps aux \| grep prod_`; see the run's terminal. The outside ping stops until it clears |
| `check-<name>` | that check itself broke | run `prod_status.py --print` and read the journal |

**A locked repository.** A killed backup or prune leaves a lock. The next backup or prune
removes it once it is 30 minutes old. A rerun before that waits up to 30 minutes for the
lock, can then fail and keeps its dump. To
remove it by hand, run the same plain `unlock`, which leaves a live lock alone. Never add
`--remove-all`. [not run]

```bash
dc --profile ops run --rm restic unlock
```

While a deploy has left the edge stopped, the certificate timer does not start it, so there
is **no renewal until the next deploy**. The `certificate` alert comes 21 days before the
end.

A dump that crawls can hold `deploy.lock` for up to 3 hours: no deploy starts until it
ends.

**Codes that never work.** If people receive codes that never work, the mail server is
confirming too slowly. The mailer gives up after `SMTP_TIMEOUT_SECONDS` (30, the maximum),
takes the mail as unsent and sends it again with a new code, which voids the one that
arrived. `dc logs mailer` shows `step=send` failures. Ask the mail provider.

`FAIL: cannot send the alert` in the journal means the alert mail did not go out. Nothing
else reports that, or a server that is down, unless `PING_URL` is set.

The daily rewrite limit is not an alert. Its use is in `dc exec api python -m app.admin status`.

## The `audit` job fails on launch day

The server and the published images are not affected. The new commit gets no images, so it
cannot be deployed; an older published commit still can.

1. Read the job's log: `OPEN <package> <version> <link>`, or exit 2 for an OSV outage.
2. Outage: run the failed job again. [not run]

```bash
gh run rerun <run id> --failed
```

3. A finding with a fixed version: upgrade on a branch, open a pull request. [not run]

```bash
uv lock --upgrade-package <package>
```

   A package pinned in `pyproject.toml` needs its pin changed there first.
4. No fixed version: see "Dependency audit" in the README for the ignore entry.
5. Cannot wait: deploy the last commit that was published. A rollback or deploy of a
   published commit does not run the audit.

## Not proven

- Linux, a real server, the systemd units, the firewall and SSH steps.
- Real OpenAI, real SMTP (no mail has been delivered), real S3 with restic.
- A real Let's Encrypt certificate and its renewal.
- Data surviving a server restart, a full disk, a large database.
- A concurrent user load on this server. No capacity figure exists for it.
