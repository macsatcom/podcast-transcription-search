# Queue: reset failed episodes

Why: the Failed list is full of old, no longer relevant errors (mostly from times the
self-hosted whisper server was down).

Decision (user): clearing a failure resets the episode to `new` **with hold**: the failed
attempt is deleted and nothing re-queues it automatically; it waits until processed
manually. Same state as the 412 looped transcripts.

UI: a Reset button per failed row and "Reset all failed (N)" with a confirm, acting on all
failed episodes, not only the 20 shown. API: `POST /api/episodes/reset-batch`
(`episode_ids`, `hold`) and `POST /api/queue/reset-failed`; both use
`app/services/episode_reset.reset_episode`.

Approaches considered: dismiss-only (hide, keep status) and both buttons; the user chose
reset-with-hold.
