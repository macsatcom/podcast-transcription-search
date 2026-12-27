# Database backup and restore (download / upload)

## Why

The user wants to protect the database against mistakes (like the 412 looped
transcripts) without command-line or Docker steps.

## Decisions (user)

- Download / upload only: no backups stored or listed on the server, no schedule.
- Restore replaces the whole database and needs typing `RESTORE` to confirm.

## Design

- Settings gets a "Backup" card: **Download backup** and **Restore from file**.
- `GET /api/backup/download`: `pg_dump -Fc` (custom format, usable with plain
  `pg_restore` in an emergency) into a temp file in the data volume, then streamed
  as `podcast-backup-YYYY-MM-DD.dump` and deleted. Dumping first means a failed
  dump returns an error instead of a silently truncated download.
- `POST /api/backup/restore` (multipart `file`, `confirm=RESTORE`):
  1. Upload streamed to a temp file; validated with `pg_restore --list` (must
     contain this app's `episodes` table and `alembic_version`). A backup whose
     alembic revision this app doesn't know (newer app) is rejected. The database
     is untouched until validation passes.
  2. Refused (409) while episodes are processing or a re-embed runs.
  3. Scheduler and portals are paused; the app's connections are closed and other
     sessions on the database terminated.
  4. `pg_restore --clean --if-exists --no-owner --single-transaction`: the restore is
     one transaction, so a failure leaves the current database exactly as it was
     (this replaces the separate safety copy from the conversation: same guarantee,
     no extra disk use).
  5. `alembic upgrade head` (older backups are brought up to date), then the
     scheduler and portals resume.
- Image: `postgresql-client-16` from the PostgreSQL apt repo (matches the server).

## Approaches

- pg_dump/pg_restore in the app image (chosen): standard format, fast, atomic restore.
- Python-level table copy: no extra package, but a custom format nobody else can
  restore and no atomic schema replace.
- Running the tools in the db container: needs the Docker socket in the app, which
  is a security hole.
