// Shared helpers for rendering untrusted transcript/chunk/snippet text via x-html.
(function () {
  function escapeHtml(s) {
    return String(s == null ? '' : s)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  // Splits the raw text on the terms, escapes every piece, and wraps matches in <mark>.
  function highlightText(text, terms) {
    const raw = String(text == null ? '' : text);
    const parts = (terms || [])
      .filter((t) => t)
      .map((t) => String(t).replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
    if (!parts.length) return escapeHtml(raw);
    // A capturing split puts matched terms at odd indices.
    return raw
      .split(new RegExp('(' + parts.join('|') + ')', 'gi'))
      .map((piece, i) => (i % 2 ? '<mark>' + escapeHtml(piece) + '</mark>' : escapeHtml(piece)))
      .join('');
  }

  window.escapeHtml = escapeHtml;
  window.highlightText = highlightText;
})();
