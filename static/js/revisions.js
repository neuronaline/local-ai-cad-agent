import {
  api,
  escapeHTML,
  copyTextToClipboard,
  formatShortDate,
  registerOpenScadHighlight,
} from './utils.js';
import { isCodeDirty, setRestoreInFlight } from './editor.js';

const historyDrawer = document.querySelector('#history-drawer');
const historyBackdrop = document.querySelector('#history-backdrop');
const revisionsContent = document.querySelector('#revisions-content');
const historyBtn = document.querySelector('#history-btn');
const historyCloseBtn = document.querySelector('#history-close');

const inspectModal = document.querySelector('#revision-inspect-modal');
const inspectTitle = document.querySelector('#revision-inspect-title');
const inspectMeta = document.querySelector('#revision-inspect-meta');
const inspectTabDiff = document.querySelector('#rev-inspect-tab-diff');
const inspectTabCode = document.querySelector('#rev-inspect-tab-code');
const inspectCopyBtn = document.querySelector('#rev-inspect-copy');
const inspectCloseBtn = document.querySelector('#rev-inspect-close');
const inspectBody = document.querySelector('#revision-inspect-body');

let currentGetProject = () => '';
let currentOnRestoreSuccess = async () => {};
let currentAddMessage = () => {};

let inspectState = {
  project: '',
  rev: null,
  mode: 'diff',
  diffText: null,
  codeText: null,
  rawCopyText: '',
};

export function isRevisionInspectOpen() {
  return Boolean(inspectModal && !inspectModal.hidden);
}

export function closeRevisionInspectModal() {
  if (!inspectModal) return;
  inspectModal.hidden = true;
  inspectModal.setAttribute('aria-hidden', 'true');
}

export function isRevisionsDrawerOpen() {
  return Boolean(historyDrawer && !historyDrawer.hidden);
}

export function closeRevisionsDrawer() {
  if (historyDrawer) historyDrawer.hidden = true;
  if (historyBackdrop) historyBackdrop.hidden = true;
  historyBtn?.setAttribute('aria-pressed', 'false');
  historyBtn?.setAttribute('aria-expanded', 'false');
}

export function openRevisionsDrawer() {
  if (!historyDrawer) return;
  historyDrawer.hidden = false;
  if (historyBackdrop) historyBackdrop.hidden = false;
  historyBtn?.setAttribute('aria-pressed', 'true');
  historyBtn?.setAttribute('aria-expanded', 'true');
  loadRevisions();
}

function setInspectCopyText(text) {
  inspectState.rawCopyText = text || '';
  if (inspectCopyBtn) inspectCopyBtn.disabled = !inspectState.rawCopyText;
}

function renderDiffContent(rawDiff) {
  if (!rawDiff || !rawDiff.trim()) {
    setInspectCopyText('');
    inspectBody.innerHTML = '<div class="panel-empty">No diff (initial revision or identical to parent).</div>';
    return;
  }
  setInspectCopyText(rawDiff);
  const pre = document.createElement('pre');
  pre.className = 'revision-modal-pre revision-diff-view';
  const lines = rawDiff.replace(/\r?\n$/, '').split('\n');
  for (const line of lines) {
    const div = document.createElement('div');
    div.className = 'diff-line';
    if (line.startsWith('+++ ') || line.startsWith('--- ')) div.classList.add('diff-file');
    else if (line.startsWith('+')) div.classList.add('diff-add');
    else if (line.startsWith('-')) div.classList.add('diff-del');
    else if (line.startsWith('@@')) div.classList.add('diff-hunk');
    else div.classList.add('diff-ctx');
    div.textContent = line || ' ';
    pre.appendChild(div);
  }
  inspectBody.replaceChildren(pre);
}

function renderCodeContent(source) {
  setInspectCopyText(source);
  if (!source) {
    inspectBody.innerHTML = '<div class="panel-empty">No source code stored for this revision.</div>';
    return;
  }
  const pre = document.createElement('pre');
  pre.className = 'revision-modal-pre revision-code-view';
  const code = document.createElement('code');
  code.className = 'language-openscad';
  registerOpenScadHighlight();
  if (typeof window !== 'undefined' && window.hljs && window.hljs.getLanguage('openscad')) {
    code.innerHTML = window.hljs.highlight(source, { language: 'openscad', ignoreIllegals: true }).value;
  } else {
    code.textContent = source;
  }
  pre.appendChild(code);
  inspectBody.replaceChildren(pre);
}

async function renderInspectMode(mode) {
  if (!inspectModal || !inspectBody || !inspectState.rev) return;
  inspectState.mode = mode;
  inspectTabDiff?.classList.toggle('active', mode === 'diff');
  inspectTabDiff?.setAttribute('aria-selected', String(mode === 'diff'));
  inspectTabCode?.classList.toggle('active', mode === 'code');
  inspectTabCode?.setAttribute('aria-selected', String(mode === 'code'));

  const { project, rev } = inspectState;
  const isCurrentRequest = () => (
    inspectState.project === project
    && inspectState.rev?.id === rev.id
    && inspectState.mode === mode
  );

  if (mode === 'diff') {
    if (inspectState.diffText !== null) {
      renderDiffContent(inspectState.diffText);
      return;
    }
    setInspectCopyText('');
    inspectBody.innerHTML = '<div class="panel-loading">Loading diff…</div>';
    try {
      const diffData = await api(`/api/projects/${encodeURIComponent(project)}/revisions/${encodeURIComponent(rev.id)}/diff`);
      if (!isCurrentRequest()) return;
      inspectState.diffText = diffData.diff || '';
      renderDiffContent(inspectState.diffText);
    } catch (err) {
      if (!isCurrentRequest()) return;
      setInspectCopyText('');
      inspectBody.innerHTML = `<div class="panel-error">Error loading diff: ${escapeHTML(err.message)}</div>`;
    }
    return;
  }

  if (inspectState.codeText !== null) {
    renderCodeContent(inspectState.codeText);
    return;
  }
  setInspectCopyText('');
  inspectBody.innerHTML = '<div class="panel-loading">Loading source code…</div>';
  try {
    const revDetail = await api(`/api/projects/${encodeURIComponent(project)}/revisions/${encodeURIComponent(rev.id)}`);
    if (!isCurrentRequest()) return;
    inspectState.codeText = revDetail.source || '';
    renderCodeContent(inspectState.codeText);
  } catch (err) {
    if (!isCurrentRequest()) return;
    setInspectCopyText('');
    inspectBody.innerHTML = `<div class="panel-error">Error loading code: ${escapeHTML(err.message)}</div>`;
  }
}

function openRevisionInspectModal(project, rev, mode = 'diff') {
  if (!inspectModal) return;
  const sameRev = inspectState.project === project && inspectState.rev?.id === rev.id;
  if (!sameRev) {
    inspectState = {
      project,
      rev,
      mode,
      diffText: null,
      codeText: null,
      rawCopyText: '',
    };
  }
  if (inspectTitle) inspectTitle.textContent = `Revision ${(rev.id || '').slice(0, 8)}`;
  if (inspectMeta) {
    inspectMeta.textContent = rev.created_at ? formatShortDate(rev.created_at, { includeTime: true }) : '';
  }
  inspectModal.hidden = false;
  inspectModal.setAttribute('aria-hidden', 'false');
  renderInspectMode(mode);
}

export async function loadRevisions() {
  const project = currentGetProject();
  if (!project || !revisionsContent) return;
  revisionsContent.replaceChildren();
  const loading = document.createElement('div');
  loading.className = 'revision-loading';
  loading.textContent = 'Loading revisions…';
  revisionsContent.appendChild(loading);

  try {
    const data = await api(`/api/projects/${encodeURIComponent(project)}/revisions?limit=25`);
    const revisions = data.revisions || [];
    revisionsContent.replaceChildren();
    if (revisions.length === 0) {
      const empty = document.createElement('div');
      empty.className = 'revision-empty';
      empty.textContent = 'No revisions yet. Revisions are created as the model is generated or edited.';
      revisionsContent.appendChild(empty);
      return;
    }
    const list = document.createElement('ul');
    list.className = 'revision-list';
    for (const rev of revisions) {
      const item = document.createElement('li');
      item.className = 'revision-item';
      if (rev.is_active) item.classList.add('active');

      const header = document.createElement('div');
      header.className = 'revision-header';

      const revId = document.createElement('span');
      revId.className = 'revision-id';
      revId.textContent = (rev.id || '').slice(0, 8);

      const badgesWrap = document.createElement('div');
      badgesWrap.className = 'revision-badges';

      // Origin badge
      const kind = rev.origin?.kind || rev.origin?.source || '';
      let badgeType = 'default';
      let badgeText = kind || 'System';
      if (kind === 'agent' || kind === 'agent_edit') {
        badgeType = 'agent';
        badgeText = 'Agent';
      } else if (kind === 'user_editor' || kind === 'user_edit' || kind === 'user') {
        badgeType = 'user';
        badgeText = 'Manual';
      } else if (kind === 'build_repair' || kind === 'recovery' || kind === 'repair') {
        badgeType = 'repair';
        badgeText = 'Repair';
      } else if (kind === 'import' || kind === 'imported') {
        badgeType = 'import';
        badgeText = 'Import';
      } else if (kind === 'restore') {
        badgeType = 'default';
        badgeText = 'Restore';
      }
      const originBadge = document.createElement('span');
      originBadge.className = `rev-badge badge-origin badge-origin-${badgeType}`;
      originBadge.textContent = badgeText;
      badgesWrap.appendChild(originBadge);

      // LKG badge
      if (rev.is_last_known_good) {
        const lkgBadge = document.createElement('span');
        lkgBadge.className = 'rev-badge badge-lkg';
        lkgBadge.title = 'Last Known Good';
        lkgBadge.textContent = '★ LKG';
        badgesWrap.appendChild(lkgBadge);
      }

      // Status badge
      const revStatus = document.createElement('span');
      revStatus.className = 'revision-status';
      revStatus.dataset.status = rev.build_status || 'not_run';
      revStatus.textContent = rev.build_status || 'not_run';
      badgesWrap.appendChild(revStatus);

      header.append(revId, badgesWrap);
      item.appendChild(header);

      const meta = document.createElement('div');
      meta.className = 'revision-meta';
      meta.textContent = rev.created_at ? formatShortDate(rev.created_at, { includeTime: true }) : '';
      item.appendChild(meta);

      // Metrics line if available
      if (rev.metrics) {
        const metricsEl = document.createElement('div');
        metricsEl.className = 'revision-metrics';
        let dims = '';
        if (Array.isArray(rev.metrics.dimensions_mm)) {
          dims = `${rev.metrics.dimensions_mm.map(d => Number(d).toFixed(1)).join('×')}mm`;
        } else if (rev.metrics.dimensions_mm && typeof rev.metrics.dimensions_mm === 'object') {
          const { x = 0, y = 0, z = 0 } = rev.metrics.dimensions_mm;
          dims = `${Number(x).toFixed(1)}×${Number(y).toFixed(1)}×${Number(z).toFixed(1)}mm`;
        }
        const vol = rev.metrics.volume_mm3 != null ? `${(rev.metrics.volume_mm3 / 1000).toFixed(1)}cm³` : '';
        const parts = [dims, vol].filter(Boolean);
        if (parts.length) {
          metricsEl.textContent = parts.join(' · ');
          item.appendChild(metricsEl);
        }
      }

      // Error snippet if failed
      if (rev.error) {
        const errEl = document.createElement('div');
        errEl.className = 'revision-error-box';
        errEl.textContent = rev.error;
        item.appendChild(errEl);
      }

      // Actions row
      const actions = document.createElement('div');
      actions.className = 'revision-actions';

      const restore = document.createElement('button');
      restore.type = 'button';
      restore.className = 'quiet';
      restore.textContent = rev.is_active ? 'Active' : 'Restore';
      restore.disabled = Boolean(rev.is_active);
      restore.addEventListener('click', async () => {
        if (isCodeDirty() && !window.confirm(
          'The editor has unsaved changes. Restoring this revision replaces them. Continue?'
        )) return;
        restore.disabled = true;
        setRestoreInFlight(true);
        try {
          const res = await api(`/api/projects/${encodeURIComponent(project)}/revisions/${encodeURIComponent(rev.id)}/restore`, {method: 'POST'});
          if (res && res.ok === false) {
            currentAddMessage(`Restore partial failure: ${res.error}`, 'error');
          }
          closeRevisionsDrawer();
          await currentOnRestoreSuccess();
        } catch (error) {
          currentAddMessage(error.message, 'error');
        } finally {
          setRestoreInFlight(false);
          restore.disabled = Boolean(rev.is_active);
        }
      });
      actions.appendChild(restore);

      const diffBtn = document.createElement('button');
      diffBtn.type = 'button';
      diffBtn.className = 'quiet';
      diffBtn.textContent = 'Diff';
      diffBtn.addEventListener('click', () => openRevisionInspectModal(project, rev, 'diff'));
      actions.appendChild(diffBtn);

      const codeBtn = document.createElement('button');
      codeBtn.type = 'button';
      codeBtn.className = 'quiet';
      codeBtn.textContent = 'Code';
      codeBtn.addEventListener('click', () => openRevisionInspectModal(project, rev, 'code'));
      actions.appendChild(codeBtn);

      item.appendChild(actions);
      list.appendChild(item);
    }
    revisionsContent.appendChild(list);
  } catch (error) {
    revisionsContent.replaceChildren();
    const errorEl = document.createElement('div');
    errorEl.className = 'revision-empty';
    errorEl.textContent = `Failed to load revisions: ${error.message}`;
    revisionsContent.appendChild(errorEl);
  }
}

export function initRevisions({ getProject, onRestoreSuccess, addMessage }) {
  currentGetProject = getProject;
  currentOnRestoreSuccess = onRestoreSuccess;
  currentAddMessage = addMessage;

  historyBtn?.addEventListener('click', () => {
    if (isRevisionsDrawerOpen()) {
      closeRevisionsDrawer();
    } else {
      openRevisionsDrawer();
    }
  });

  historyCloseBtn?.addEventListener('click', closeRevisionsDrawer);
  historyBackdrop?.addEventListener('click', closeRevisionsDrawer);

  inspectTabDiff?.addEventListener('click', () => renderInspectMode('diff'));
  inspectTabCode?.addEventListener('click', () => renderInspectMode('code'));
  inspectCloseBtn?.addEventListener('click', closeRevisionInspectModal);
  inspectModal?.addEventListener('click', (e) => {
    if (e.target === inspectModal) closeRevisionInspectModal();
  });
  inspectCopyBtn?.addEventListener('click', async () => {
    if (!inspectState.rawCopyText) return;
    await copyTextToClipboard(inspectState.rawCopyText, inspectCopyBtn);
  });
}

