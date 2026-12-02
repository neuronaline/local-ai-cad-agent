export function escapeHTML(str) {
  return String(str ?? '').replace(/[&<>"']/g, c => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#039;'
  }[c]));
}

export function generateUUID() {
  return typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
    ? crypto.randomUUID()
    : `${Date.now()}-${Math.random().toString(36).slice(2, 11)}`;
}

export async function api(url, options = {}) {
  const response = await fetch(url, options);
  const isJson = (response.headers.get('content-type') || '').includes('application/json');
  const body = isJson ? await response.json().catch(() => ({})) : await response.text();
  if (!response.ok) {
    const message = (isJson && body && body.error) || `Request failed (${response.status})`;
    throw new Error(message);
  }
  return body;
}

export function triggerBlobDownload(blob, filename) {
  const blobUrl = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = blobUrl;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(blobUrl), 10000);
}

export function flashButtonFeedback(button, tempText, { className = 'success', duration = 1500, resetText = null } = {}) {
  if (!button) return;
  const label = button.querySelector('.copy-label') || button.querySelector('span') || (button.childElementCount === 0 ? button : null);
  if (!label) return;
  const original = resetText ?? button._originalFeedbackText ?? label.textContent;
  button._originalFeedbackText = original;
  if (className) button.classList.add(className);
  label.textContent = tempText;
  if (button._feedbackTimeout) clearTimeout(button._feedbackTimeout);
  button._feedbackTimeout = setTimeout(() => {
    if (className) button.classList.remove(className);
    label.textContent = original;
    button._feedbackTimeout = null;
    button._originalFeedbackText = null;
  }, duration);
}

export async function copyTextToClipboard(text, buttonEl = null) {
  if (!text) return false;
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
    } else {
      const textarea = document.createElement('textarea');
      textarea.value = text;
      textarea.style.position = 'fixed';
      textarea.style.opacity = '0';
      document.body.appendChild(textarea);
      textarea.focus();
      textarea.select();
      document.execCommand('copy');
      textarea.remove();
    }
    if (buttonEl) {
      flashButtonFeedback(buttonEl, 'Copied!', { className: 'copied', duration: 1500 });
    }
    return true;
  } catch (err) {
    console.error('Failed to copy to clipboard:', err);
    return false;
  }
}

export function formatCompactTokens(value, { snapContextLimit = false } = {}) {
  const n = Number(value);
  if (!Number.isFinite(n) || n < 0) return '—';
  if (n >= 999_500) {
    if (snapContextLimit) {
      if (Math.abs(n - 1_048_576) < 20_000) return '1M';
      if (Math.abs(n - 2_097_152) < 30_000) return '2M';
    }
    const decimals = snapContextLimit ? 1 : 2;
    return `${(n / 1_000_000).toFixed(decimals).replace(/\.?0+$/, '')}M`;
  }
  if (n >= 100_000) return `${Math.round(n / 1000)}k`;
  if (n >= 10_000) {
    if (snapContextLimit) {
      return `${(Math.round((n / 1000) * 10) / 10).toFixed(1).replace(/\.0$/, '')}k`;
    }
    return `${Math.round(n / 1000)}k`;
  }
  if (n >= 1_000) return `${(n / 1000).toFixed(1).replace(/\.0$/, '')}k`;
  return String(Math.round(n));
}

export function formatShortDate(iso, { includeTime = false, relative = false } = {}) {
  if (!iso) return '—';
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return '—';
  if (relative) {
    const now = new Date();
    const diffMs = now - date;
    // Allow up to 60s of forward clock skew; genuinely future dates fall back to absolute formatting.
    if (diffMs >= -60_000) {
      if (diffMs <= 0) return includeTime ? 'Just now' : 'Today';
      const diffMins = Math.floor(diffMs / 60000);
      if (includeTime && diffMins < 1) return 'Just now';
      if (includeTime && diffMins < 60) return `${diffMins}m ago`;
      const todayStart = new Date(now.getFullYear(), now.getMonth(), now.getDate());
      const dateStart = new Date(date.getFullYear(), date.getMonth(), date.getDate());
      const calDays = Math.round((todayStart - dateStart) / 86400000);
      if (calDays <= 0) {
        if (includeTime) {
          const diffHours = Math.max(1, Math.floor(diffMins / 60));
          return `${diffHours}h ago`;
        }
        return 'Today';
      }
      if (calDays === 1) return 'Yesterday';
      if (calDays < 7) return `${calDays} days ago`;
    }
  }
  const datePart = date.toLocaleDateString('en-US', { year: 'numeric', month: 'short', day: 'numeric' });
  if (!includeTime) return datePart;
  const timePart = date.toLocaleTimeString('en-US', { hour: 'numeric', minute: '2-digit' });
  return `${datePart} · ${timePart}`;
}

export function registerOpenScadHighlight() {
  if (typeof window === 'undefined' || typeof window.hljs === 'undefined') return false;
  if (window.hljs.getLanguage('openscad')) return true;
  window.hljs.registerLanguage('openscad', (hljs) => ({
    name: 'OpenSCAD',
    aliases: ['scad'],
    keywords: {
      keyword: 'module function if else for intersection_for let each assert echo include use',
      literal: 'true false undef PI',
      built_in:
        'union difference intersection hull minkowski render children parent_module ' +
        'translate rotate scale resize mirror multmatrix color offset projection ' +
        'linear_extrude rotate_extrude surface import ' +
        'cube sphere cylinder polyhedron circle square polygon text ' +
        'abs sign sin cos tan acos asin atan atan2 floor round ceil ln log pow sqrt exp ' +
        'rands min max concat lookup str chr ord search version version_num norm cross len ' +
        'is_undef is_bool is_num is_string is_list is_function ' +
        'cuboid cyl tube prismoid rect_tube regular_prism torus attachable attach position align anchor ' +
        'up down left right fwd back xrot yrot zrot xmove ymove zmove xflip yflip zflip xcopies ycopies zcopies ' +
        'rot_copies grid_copies diff tag tag_scope rounding_edge_mask chamfer_edge_mask threaded_rod threaded_nut',
    },
    contains: [
      hljs.C_LINE_COMMENT_MODE,
      hljs.C_BLOCK_COMMENT_MODE,
      hljs.QUOTE_STRING_MODE,
      {
        className: 'meta',
        begin: /\b(?:include|use)(?=\s*<)/,
        end: /$/,
        keywords: { keyword: 'include use' },
        contains: [
          { className: 'string', begin: /<[^>\n]+>/, endsParent: true },
        ],
      },
      {
        className: 'variable.language',
        begin: /\$[a-zA-Z_][a-zA-Z0-9_]*/,
      },
      {
        className: 'title.function',
        beginKeywords: 'module function',
        end: /\(/,
        excludeEnd: true,
        contains: [hljs.UNDERSCORE_TITLE_MODE],
      },
      {
        className: 'number',
        begin: /(?:\b\d+(?:\.\d*)?|\B\.\d+)(?:[eE][+-]?\d+)?\b/,
      },
    ],
  }));
  return true;
}

export async function checkPreflight(bannerEl = document.querySelector('#preflight-banner')) {
  if (!bannerEl) return;
  try {
    const checks = await api('/api/preflight');
    const issues = [];
    if (!checks.api_key) {
      issues.push(`API key missing for provider <strong>${escapeHTML(checks.provider || 'configured')}</strong>${checks.gcloud_error ? ` (${escapeHTML(checks.gcloud_error)})` : ''}`);
    }
    if (!checks.openscad_installed) {
      issues.push('<strong>OpenSCAD</strong> binary not found on system PATH');
    }
    if (checks.workspace_writable === false) {
      issues.push('CAD workspace directory is not writable');
    }
    if (checks.bwrap_installed === false) {
      issues.push('<strong>bubblewrap (bwrap)</strong> sandbox is not installed');
    }
    if (checks.python_packages === false) {
      issues.push('Missing required Python packages (numpy, Pillow)');
    }
    if (issues.length > 0) {
      bannerEl.innerHTML = `
        <div class="preflight-content">
          <span class="preflight-icon" aria-hidden="true">⚠</span>
          <div class="preflight-text">
            <strong>System Preflight Warning:</strong>
            <ul class="preflight-list">
              ${issues.map(iss => `<li>${iss}</li>`).join('')}
            </ul>
          </div>
        </div>
      `;
      bannerEl.hidden = false;
    } else {
      bannerEl.hidden = true;
    }
  } catch {
    // Non-blocking
  }
}

