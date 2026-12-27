function savedSearchesPanel() {
  return {
    items: [], query: '', mode: 'fts', error: '',
    async init() { await this.load(); },
    async load() {
      const r = await fetch('/api/saved-searches');
      this.items = r.ok ? await r.json() : [];
    },
    async add() {
      this.error = '';
      const r = await fetch('/api/saved-searches', { method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ query: this.query, mode: this.mode }) });
      if (!r.ok) { this.error = 'Could not save (empty query, over 500 characters, or 50 searches already).'; return; }
      this.query = ''; await this.load();
    },
    async remove(s) { await fetch('/api/saved-searches/' + s.id, { method: 'DELETE' }); await this.load(); },
  };
}

function costsPanel() {
  return {
    months: [], thisMonth: 0, cap: null, capped: false, budget: '', error: '', message: '',
    usd(v) { return '$' + Number(v || 0).toFixed(2); },
    get summary() {
      return 'This month: ' + this.usd(this.thisMonth) + (this.cap ? ' of ' + this.usd(this.cap) : ' (no cap)');
    },
    async init() { await this.load(); this.budget = this.cap ? String(this.cap) : ''; },
    async load() {
      this.error = '';
      try {
        const r = await fetch('/api/costs?months=6');
        if (!r.ok) throw new Error('HTTP');
        const data = await r.json();
        this.months = data.months; this.thisMonth = data.this_month; this.cap = data.cap; this.capped = data.capped;
      } catch (err) {
        this.error = 'Could not load costs.';
      }
    },
    async saveBudget() {
      const r = await fetch('/api/settings', { method: 'PUT', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ monthly_budget_usd: this.budget.trim() }) });
      this.message = r.ok ? 'Saved' : 'Budget must be a non-negative number';
      if (r.ok) await this.load();
    },
  };
}

function portalManager() {
  return {
    showForm: false, editing: null, portals: [], podcasts: [],
    form: { title: '', port: 9001, description: '', podcast_ids: [], background_image: '', secondary_image: '', enabled: true, auth_enabled: false, auth_username: '', auth_password: '' },

    async loadPortals() {
      const [pr, pdr] = await Promise.all([fetch('/api/portals'), fetch('/api/podcasts')]);
      this.portals = await pr.json();
      this.podcasts = (await pdr.json()).filter(p => p.media_type !== 'ebook' && p.ready_count > 0);
    },

    togglePodcast(id) {
      const idx = this.form.podcast_ids.indexOf(id);
      if (idx > -1) this.form.podcast_ids.splice(idx, 1);
      else this.form.podcast_ids.push(id);
    },

    editPortal(p) {
      this.editing = p.id;
      this.form = {
        title: p.title, port: p.port, description: p.description || '',
        podcast_ids: [...(p.podcast_ids || [])],
        background_image: p.background_image || '',
        secondary_image: p.secondary_image || '',
        enabled: p.enabled || false,
        auth_enabled: p.auth_enabled || false,
        auth_username: p.auth_username || '',
        auth_password: '',
      };
      this.showForm = true;
    },

    async createPortal() {
      const r = await fetch('/api/portals', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(this.form) });
      if (r.ok) {
        const data = await r.json();
        if (this.form.background_image || this.form.secondary_image) {
          await this._uploadImages(data.id);
        }
      }
      this.showForm = false; this.form = { title: '', port: 9001, description: '', podcast_ids: [], background_image: '', secondary_image: '', enabled: true, auth_enabled: false, auth_username: '', auth_password: '' };
      await this.loadPortals();
    },

    async updatePortal() {
      const r = await fetch('/api/portals/' + this.editing, { method: 'PUT', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(this.form) });
      if (!r.ok) { const err = await r.json().catch(() => ({})); alert('Update failed: ' + (err.detail || r.status)); return; }
      if (r.ok && (this.form.background_image || this.form.secondary_image)) {
        await this._uploadImages(this.editing);
      }
      this.showForm = false; this.editing = null;
      this.form = { title: '', port: 9001, description: '', podcast_ids: [], background_image: '', secondary_image: '', enabled: true, auth_enabled: false, auth_username: '', auth_password: '' };
      await this.loadPortals();
    },

    async _uploadImages(portalId) {
      for (const type of ['background', 'secondary']) {
        const url = this.form[type + '_image'];
        if (url && (url.startsWith('http://') || url.startsWith('https://'))) {
          const blob = await fetch(url).then(r => r.blob()).catch(() => null);
          if (blob) {
            const fd = new FormData();
            fd.append('file', blob, type + '.jpg');
            await fetch('/api/portals/' + portalId + '/upload-image?image_type=' + type, { method: 'POST', body: fd });
          }
        }
      }
    },

    async togglePortal(p) { await fetch('/api/portals/' + p.id + '/' + (p.running ? 'stop' : 'start'), { method: 'POST' }); await this.loadPortals(); },
    async toggleBoot(p) {
      await fetch('/api/portals/' + p.id, { method: 'PUT', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({enabled: !p.enabled}) });
      p.enabled = !p.enabled;
    },
    async deletePortal(p) { await fetch('/api/portals/' + p.id, { method: 'DELETE' }); await this.loadPortals(); },
  };
}

function adminView() {
  return {
    apiKey: '', transcriptionModel: '', summarizationModel: '', embeddingModel: '', embeddingDimensions: '', embeddingQueryPrefix: '', selfHostedUrl: '', rerankModel: '', rerankPortal: false,
    notify: { url: '', hint: '', onReady: false, busy: false, status: '', ok: false },
    absUrl: '', absApiKey: '', apiKeySet: false, apiKeyHint: '', absApiKeyHint: '', absStatus: '', absOk: false, savingAbs: false,
    saveStatus: '', modelSaveStatus: '', saving: false,
    models: { transcription: [], chat: [], embedding: [] }, modelsLoaded: false, modelsLoading: false, loadError: '',
    semanticThreshold: 0.65,
    maxConcurrent: '',
    auth: { enabled: false, username: '', password: '', hasPassword: false, saving: false, status: '', ok: false },
    _initialEmbeddingModel: '',
    _initialThreshold: 0.40,
    reembed: { status: 'idle', progress: '0/0', target_model: '', eta_seconds: null, cost_so_far: null, previous_model: null, previous_dimensions: null },
    confirm: { open: false, action: 'save', target: '', chunks: 0, episodes: 0, tokens: 0, cost: null, budgetRemaining: null, exceedsBudget: false },
    cutoverMessage: '',
    _initialEmbeddingDimensions: '',
    _statusTimer: null,
    qualityStats: [], qualityLoading: false,

    async loadSettings() {
      const r = await fetch('/api/settings');
      const data = await r.json();
      const orKey = data.openrouter_api_key || {};
      this.apiKey = '';
      this.apiKeySet = !!orKey.is_set;
      this.apiKeyHint = orKey.hint || '';
      this.selfHostedUrl = data.self_hosted_whisper_url || '';
      this.absUrl = data.abs_url || '';
      this.absApiKey = '';
      this.absApiKeyHint = (data.abs_api_key || {}).hint || '';
      this.notify.url = '';
      this.notify.hint = (data.notify_url || {}).hint || '';
      this.notify.onReady = data.notify_on_ready === 'true';

      if (this.apiKeySet) {
        await this.fetchModels();
        await this.$nextTick();
      }

      this.transcriptionModel = data.transcription_model || '';
      this.summarizationModel = data.summarization_model || '';
      this.embeddingModel = data.embedding_model || '';
      this.rerankModel = data.rerank_model || '';
      this.embeddingDimensions = data.embedding_dimensions || '';
      this.embeddingQueryPrefix = data.embedding_query_prefix || '';
      this.rerankPortal = data.rerank_portal === 'true';
      this.maxConcurrent = data.max_concurrent_processing || '';
      this._initialEmbeddingModel = this.embeddingModel;
      this._initialEmbeddingDimensions = this.embeddingDimensions;

      const threshold = parseFloat(data.semantic_distance_threshold);
      if (!isNaN(threshold)) this.semanticThreshold = threshold;
      this._initialThreshold = this.semanticThreshold;

      try {
        const ar = await fetch('/api/settings/auth');
        if (ar.ok) {
          const adata = await ar.json();
          this.auth.enabled = !!adata.enabled;
          this.auth.username = adata.username || '';
          this.auth.hasPassword = !!adata.username;
        }
      } catch (e) { /* ignore */ }

      await this.refreshReembedStatus();
    },

    async loadStatus() {
      await this.refreshReembedStatus();
      this.loadQualityStats();
    },

    async loadQualityStats() {
      this.qualityLoading = true;
      try {
        const r = await fetch('/api/episodes/quality-stats');
        if (r.ok) this.qualityStats = await r.json();
      } catch (e) { /* non-fatal */ }
      this.qualityLoading = false;
    },

    async saveAuth() {
      this.auth.saving = true; this.auth.status = ''; this.auth.ok = false;
      const body = { enabled: this.auth.enabled, username: this.auth.username };
      if (this.auth.password) body.password = this.auth.password;
      const r = await fetch('/api/settings/auth', {
        method: 'PUT', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body),
      });
      if (r.ok) {
        this.auth.ok = true; this.auth.status = 'Saved!';
        this.auth.password = '';
        this.auth.hasPassword = this.auth.hasPassword || !!this.auth.username;
        setTimeout(() => this.auth.status = '', 2000);
      } else {
        let detail = 'Error saving';
        try { detail = (await r.json()).detail || detail; } catch (e) {}
        this.auth.status = detail;
      }
      this.auth.saving = false;
    },

    async saveNotify() {
      this.notify.busy = true; this.notify.status = ''; this.notify.ok = false;
      const body = { notify_on_ready: this.notify.onReady ? 'true' : 'false' };
      if (this.notify.url) body.notify_url = this.notify.url;
      const r = await fetch('/api/settings', { method: 'PUT', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body) });
      if (r.ok) {
        this.notify.ok = true; this.notify.status = 'Saved!';
        if (this.notify.url) { this.notify.hint = this.notify.url.length >= 8 ? '…' + this.notify.url.slice(-4) : ''; this.notify.url = ''; }
      } else { this.notify.status = 'Error saving'; }
      this.notify.busy = false;
    },

    async testNotify() {
      this.notify.busy = true; this.notify.status = ''; this.notify.ok = false;
      try {
        const r = await fetch('/api/settings/notify/test', { method: 'POST' }); const data = await r.json();
        if (data.ok) { this.notify.status = 'Test sent'; this.notify.ok = true; }
        else { this.notify.status = 'Error: ' + (data.error || 'Unknown'); }
      } catch (e) { this.notify.status = 'Request failed'; }
      this.notify.busy = false;
    },

    async saveAndTestAbs() {
      this.savingAbs = true; this.absStatus = ''; this.absOk = false;
      const body = {};
      if (this.absUrl) body.abs_url = this.absUrl;
      if (this.absApiKey) body.abs_api_key = this.absApiKey;
      await fetch('/api/settings', { method: 'PUT', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body) });
      try {
        const r = await fetch('/api/settings/abs/test'); const data = await r.json();
        if (data.ok) { this.absStatus = 'Connection OK'; this.absOk = true; }
        else { this.absStatus = 'Error: ' + (data.error || 'Unknown'); }
      } catch (e) { this.absStatus = 'Request failed'; }
      this.savingAbs = false;
    },

    async saveSettings() {
      this.saving = true; this.saveStatus = ''; this.loadError = '';
      const body = {};
      if (this.apiKey) body.openrouter_api_key = this.apiKey;
      if (this.selfHostedUrl) body.self_hosted_whisper_url = this.selfHostedUrl;
      const r = await fetch('/api/settings', { method: 'PUT', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body) });
      if (r.ok) { this.saveStatus = 'Saved!'; await this.fetchModels(); setTimeout(() => this.saveStatus = '', 2000); }
      else { this.saveStatus = 'Error saving'; }
      this.saving = false;
    },

    async fetchModels() {
      this.modelsLoading = true; this.loadError = '';
      try {
        const r = await fetch('/api/settings/models');
        if (!r.ok) throw new Error('Failed to load models');
        this.models = await r.json(); this.modelsLoaded = true;
      } catch (e) { this.loadError = 'Could not load models. Is your API key valid?'; }
      this.modelsLoading = false;
    },

    async saveModels() {
      const embeddingChanged =
        (this.embeddingModel && this.embeddingModel !== this._initialEmbeddingModel) ||
        this.embeddingDimensions !== this._initialEmbeddingDimensions;

      if (embeddingChanged) {
        await this.openEstimate('save', this.embeddingModel, this.embeddingDimensions);
        return;
      }

      await this._writeModels();
    },

    async openEstimate(action, model, dimensions) {
      const params = new URLSearchParams();
      if (model) params.set('target_model', model);
      if (dimensions) params.set('dimensions', dimensions);
      try {
        const r = await fetch('/api/settings/reembed/estimate?' + params.toString());
        if (!r.ok) throw new Error('estimate failed');
        const est = await r.json();
        this.confirm = {
          open: true,
          action,
          target: est.target_model + ' (' + est.target_dimensions + ')',
          chunks: est.chunks || 0,
          episodes: est.episodes || 0,
          tokens: est.estimated_tokens || 0,
          cost: est.estimated_cost,
          budgetRemaining: est.budget_remaining,
          exceedsBudget: !!est.exceeds_budget,
        };
      } catch (e) {
        this.modelSaveStatus = 'Could not estimate re-embed scope.';
        this.cutoverMessage = 'Could not estimate re-embed scope.';
      }
    },

    async startReembed() {
      await this.openEstimate('start', '', '');
    },

    async finishCutover() {
      this.cutoverMessage = 'Finishing…';
      try {
        const r = await fetch('/api/settings/reembed/finish', { method: 'POST' });
        const data = await r.json();
        this.cutoverMessage = r.ok
          ? (data.legacy_3072_index ? 'The 3072 index is kept (still in use).' : 'Legacy 3072 index dropped.') + ' VACUUM runs in the background.'
          : (data.detail || 'Finish failed');
        await this.refreshReembedStatus();
      } catch (e) { this.cutoverMessage = 'Finish failed'; }
    },

    reembedStatusLabel() {
      return { idle: 'idle', running: 'running', paused: 'paused (budget)', interrupted: 'interrupted (restart)', error: 'error' }[this.reembed.status] || this.reembed.status;
    },

    formatEta(seconds) {
      if (seconds < 60) return seconds + ' s';
      if (seconds < 3600) return Math.round(seconds / 60) + ' min';
      return (seconds / 3600).toFixed(1) + ' h';
    },

    async _writeModels() {
      const body = {};
      if (this.transcriptionModel) body.transcription_model = this.transcriptionModel;
      if (this.summarizationModel) body.summarization_model = this.summarizationModel;
      if (this.embeddingModel) body.embedding_model = this.embeddingModel;
      if (this.selfHostedUrl) body.self_hosted_whisper_url = this.selfHostedUrl;
      body.semantic_distance_threshold = String(this.semanticThreshold);
      body.rerank_model = this.rerankModel.trim();
      body.embedding_dimensions = this.embeddingDimensions;
      body.embedding_query_prefix = this.embeddingQueryPrefix;
      body.rerank_portal = this.rerankPortal ? 'true' : 'false';
      body.max_concurrent_processing = this.maxConcurrent;
      const r = await fetch('/api/settings', {
        method: 'PUT',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(body),
      });
      if (r.status === 409) {
        this.modelSaveStatus = (await r.json()).detail;
      } else if (r.ok) {
        this.modelSaveStatus = 'Saved!';
        setTimeout(() => this.modelSaveStatus = '', 2000);
        this._initialEmbeddingModel = this.embeddingModel;
        this._initialEmbeddingDimensions = this.embeddingDimensions;
        this._initialThreshold = this.semanticThreshold;
        await this.refreshReembedStatus();
      } else {
        this.modelSaveStatus = 'Error saving';
      }
    },

    async confirmReembed() {
      this.confirm.open = false;
      if (this.confirm.action === 'start') {
        try {
          const r = await fetch('/api/settings/reembed/start', { method: 'POST' });
          const data = await r.json();
          this.cutoverMessage = r.ok
            ? (data.started ? 'Re-embed started.' : 'A re-embed is already running.')
            : (data.detail || 'Could not start');
        } catch (e) { this.cutoverMessage = 'Could not start'; }
        await this.refreshReembedStatus();
        return;
      }
      await this._writeModels();
    },

    cancelConfirm() {
      this.confirm.open = false;
      if (this.confirm.action === 'save') {
        this.embeddingModel = this._initialEmbeddingModel;
        this.embeddingDimensions = this._initialEmbeddingDimensions;
      }
    },

    async cancelReembed() {
      await fetch('/api/settings/reembed/cancel', { method: 'POST' });
      await this.refreshReembedStatus();
    },

    async refreshReembedStatus() {
      try {
        const r = await fetch('/api/settings/reembed/status');
        if (!r.ok) return;
        this.reembed = await r.json();
      } catch (e) { /* ignore */ }

      if (this._statusTimer) {
        clearTimeout(this._statusTimer);
        this._statusTimer = null;
      }
      if (this.reembed.status === 'running' || this.reembed.vacuum === 'running') {
        this._statusTimer = setTimeout(() => this.refreshReembedStatus(), 3000);
      }
    },
  };
}

function backupPanel() {
  return {
    downloading: false, busy: false, fileName: '', confirmText: '', status: '', ok: false,

    async restoreBackup() {
      const file = this.$refs.file.files[0];
      if (!file || this.confirmText !== 'RESTORE') return;
      this.busy = true; this.status = ''; this.ok = false;
      const form = new FormData();
      form.append('file', file);
      form.append('confirm', this.confirmText);
      try {
        const r = await fetch('/api/backup/restore', { method: 'POST', body: form });
        const data = await r.json().catch(() => ({}));
        if (r.ok) {
          this.ok = true; this.status = 'Restored. Reloading…';
          setTimeout(() => window.location.reload(), 1500);
        } else {
          this.status = data.detail || ('Restore failed (' + r.status + ')');
        }
      } catch (e) { this.status = 'Restore failed: ' + e; }
      this.busy = false;
    },
  };
}
