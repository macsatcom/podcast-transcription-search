function relTime(iso) {
  if (!iso) return null;
  const diff = Math.round((new Date(iso) - Date.now()) / 1000);
  const abs = Math.abs(diff);
  let text;
  if (abs < 60) text = abs + ' s';
  else if (abs < 3600) text = Math.round(abs / 60) + ' min';
  else if (abs < 86400) text = Math.round(abs / 3600) + ' h';
  else text = Math.round(abs / 86400) + ' d';
  return diff < 0 ? text + ' ago' : 'in ' + text;
}

function sourceHealth(s) {
  if (!s.consecutive_failures) return 'OK';
  let retry = '';
  if (s.next_retry_at) retry = new Date(s.next_retry_at) <= Date.now() ? ' – retry pending' : ' – retry ' + relTime(s.next_retry_at);
  return 'Failing (' + s.consecutive_failures + '×)' + retry;
}

function syncAll() {
  return {
    status: null, starting: false, error: '', _timer: null, _awaitingSince: null,
    get running() {
      return this.starting || this._awaitingSince !== null || (this.status && this.status.running);
    },
    get errorText() { return this.error || (this.status && this.status.error ? 'Sync failed: ' + this.status.error : ''); },
    get summary() {
      if (!this.status) return '';
      const last = this.status.sources
        .map(s => s.last_success_at).filter(Boolean).sort().pop();
      const parts = [];
      parts.push(last ? 'Last synced ' + relTime(last) : 'Never synced');
      if (this.status.next_scheduled_at) parts.push('next check ' + relTime(this.status.next_scheduled_at));
      return parts.join(' · ');
    },
    async load() {
      try {
        const r = await fetch('/api/sync/status');
        if (!r.ok) throw new Error('HTTP ' + r.status);
        this.status = await r.json();
      } catch (e) {
        this.error = 'Could not load sync status.';
        this._awaitingSince = null;
        this._stop();
        return false;
      }
      if (this._awaitingSince !== null) {
        // After a 202 the task may not have marked itself running yet; wait until
        // it reports a run started at/after the click, or give up after 10 s.
        const started = this.status.started_at ? new Date(this.status.started_at).getTime() : 0;
        if (started >= this._awaitingSince - 1000 || Date.now() - this._awaitingSince > 10000) this._awaitingSince = null;
      }
      return true;
    },
    _stop() { if (this._timer) { clearInterval(this._timer); this._timer = null; } },
    _poll() {
      if (this._timer || !this.running) return;
      this._timer = setInterval(async () => {
        if (!(await this.load()) || !this.running) this._stop();
      }, 2000);
    },
    async init() {
      if (await this.load()) this._poll();
    },
    async start() {
      this.starting = true; this.error = '';
      const clickedAt = Date.now();
      try {
        const r = await fetch('/api/sync', { method: 'POST' });
        if (r.status === 202) this._awaitingSince = clickedAt;
        else if (r.status === 409) this.error = 'Sync already in progress';
        else this.error = 'Sync failed to start.';
      } catch (e) {
        this.error = 'Sync failed to start: network error.';
      }
      try {
        await this.load();
      } finally {
        this.starting = false;
      }
      this._poll();
    },
  };
}
