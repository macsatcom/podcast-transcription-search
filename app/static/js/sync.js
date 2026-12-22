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
  const retry = s.next_retry_at ? ' – retry ' + relTime(s.next_retry_at) : '';
  return 'Failing (' + s.consecutive_failures + '×)' + retry;
}

function syncAll() {
  return {
    status: null, starting: false, error: '', _timer: null,
    get running() { return this.starting || (this.status && this.status.running); },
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
      const r = await fetch('/api/sync/status');
      if (r.ok) this.status = await r.json();
      if (this.status && this.status.running) this._poll();
    },
    _poll() {
      if (this._timer) return;
      this._timer = setInterval(async () => {
        await this.load();
        if (!this.status || !this.status.running) { clearInterval(this._timer); this._timer = null; }
      }, 2000);
    },
    async start() {
      this.starting = true; this.error = '';
      const r = await fetch('/api/sync', { method: 'POST' });
      if (r.status === 409) this.error = 'Sync already in progress';
      else if (!r.ok) this.error = 'Sync failed to start.';
      await this.load();
      this.starting = false;
      this._poll();
    },
  };
}
