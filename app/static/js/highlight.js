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

  // Escapes text first, then wraps each (escaped, regex-escaped) term in <mark>.
  function highlightText(text, terms) {
    const safe = escapeHtml(text);
    const parts = (terms || [])
      .filter((t) => t)
      .map((t) => escapeHtml(t).replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
    if (!parts.length) return safe;
    return safe.replace(new RegExp('(' + parts.join('|') + ')', 'gi'), '<mark>$1</mark>');
  }

  window.escapeHtml = escapeHtml;
  window.highlightText = highlightText;
})();
