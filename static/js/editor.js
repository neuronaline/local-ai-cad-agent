import { api, escapeHTML, flashButtonFeedback, copyTextToClipboard, registerOpenScadHighlight } from './utils.js';

let currentGetProject = () => '';
let currentViewer = null;
let currentOnBuildSuccess = null;
let currentAddMessage = () => {};

const viewerPanel = document.querySelector('.viewer-panel');
const viewTab3d = document.querySelector('#view-tab-3d');
const viewTabCode = document.querySelector('#view-tab-code');
const codeDirtyDot = document.querySelector('#code-dirty-dot');
const codeView = document.querySelector('#code-view');
const viewerContainer = document.querySelector('#viewer');
const codeEditor = document.querySelector('#code-editor');
const codeHighlight = document.querySelector('#code-highlight');
const codeHighlightInner = codeHighlight?.querySelector('code') || null;
const codeGutter = document.querySelector('#code-gutter');
const codeStats = document.querySelector('#code-stats');
const saveCodeBtn = document.querySelector('#save-code-btn');
const btnCodeBuild = document.querySelector('#btn-code-build');
const buildBtn = document.querySelector('#build-btn');
const copyCodeBtn = document.querySelector('#copy-code-btn');

let codeDirty = false;
// True while this tab's own PUT is in flight: its ``revision_updated`` echo
// can arrive before the response clears ``codeDirty``.
let saveInFlight = false;
let restoreInFlight = false;
// Set while the file could not be shown; nothing typed then may replace it.
let loadFailed = false;
let loadSequence = 0;
let lastGutterLineCount = 0;
const REMOTE_CONFLICT_NOTE = ' · remote revision saved, unsaved edits kept';

export function isCodeDirty() {
  return codeDirty;
}

export function syncCodeScroll() {
  if (!codeEditor) return;
  if (codeGutter) codeGutter.scrollTop = codeEditor.scrollTop;
  if (codeHighlight) {
    codeHighlight.scrollTop = codeEditor.scrollTop;
    codeHighlight.scrollLeft = codeEditor.scrollLeft;
  }
}

export function updateCodeHighlight({ syncScroll = true } = {}) {
  if (!codeHighlightInner || !codeEditor) return;
  const source = codeEditor.value || '';
  if (!source) {
    codeHighlightInner.textContent = '';
    if (syncScroll) syncCodeScroll();
    return;
  }
  const trailing = source.endsWith('\n') ? `${source} ` : source;
  registerOpenScadHighlight();
  if (typeof window !== 'undefined' && window.hljs && window.hljs.getLanguage('openscad')) {
    codeHighlightInner.innerHTML = window.hljs.highlight(trailing, { language: 'openscad', ignoreIllegals: true }).value;
  } else {
    codeHighlightInner.innerHTML = escapeHTML(trailing);
  }
  if (syncScroll) syncCodeScroll();
}

export function updateCodeGutter({ syncScroll = true } = {}) {
  if (!codeGutter || !codeEditor) return;
  const lineCount = (codeEditor.value || '').split('\n').length;
  if (lineCount !== lastGutterLineCount) {
    let nums = '';
    for (let i = 1; i <= lineCount; i++) {
      nums += `<div>${i}</div>`;
    }
    codeGutter.innerHTML = nums;
    lastGutterLineCount = lineCount;
  }
  if (syncScroll) syncCodeScroll();
}

export function updateCodeStats() {
  if (!codeStats || !codeEditor) return;
  const lines = codeEditor.value ? codeEditor.value.split('\n').length : 0;
  const chars = codeEditor.value.length;
  codeStats.textContent = `${lines} lines · ${chars} chars${codeDirty ? ' (unsaved)' : ''}`;
  if (codeDirtyDot) codeDirtyDot.hidden = !codeDirty;
  updateCodeGutter({ syncScroll: false });
  updateCodeHighlight({ syncScroll: false });
  syncCodeScroll();
}

/**
 * React to a ``revision_updated`` event: reload a clean editor, or keep the
 * user's unsaved edits and flag the conflict. Returns true only the first
 * time a conflict is flagged for the current dirty session.
 */
export function handleRemoteRevision() {
  if (saveInFlight) return false;
  if (!codeDirty) {
    loadModelCode();
    return false;
  }
  // The user has just agreed to let this restore replace the unsaved text.
  if (restoreInFlight) return false;
  if (!codeStats || codeStats.textContent.endsWith(REMOTE_CONFLICT_NOTE)) return false;
  codeStats.textContent += REMOTE_CONFLICT_NOTE;
  return true;
}

function applyReadOnly() {
  if (codeEditor) codeEditor.readOnly = restoreInFlight || loadFailed;
}

/** While a restore runs, the editor takes no input that the restored text would overwrite. */
export function setRestoreInFlight(active) {
  restoreInFlight = active;
  applyReadOnly();
}

function showCode(code, problem = '') {
  codeEditor.value = code;
  codeDirty = false;
  loadFailed = Boolean(problem);
  // The empty editor's "not found" hint would be wrong for a file that cannot be read.
  codeEditor.placeholder = problem ? '' : '// No model.scad found';
  applyReadOnly();
  updateCodeStats();
  if (problem && codeStats) codeStats.textContent = problem;
}

/**
 * Fill the editor from disk. Unless ``force`` is set, text that is unsaved or
 * changed during the request stays, and only the latest request may apply.
 */
export async function loadModelCode({ force = false } = {}) {
  const project = currentGetProject();
  if (!project || !codeEditor) return;
  const sequence = ++loadSequence;
  const before = codeEditor.value;
  const outdated = () => !force && (sequence !== loadSequence || codeDirty || codeEditor.value !== before);
  try {
    const data = await api(`/api/projects/${encodeURIComponent(project)}/code`);
    if (!outdated() && data.ok) showCode(data.code || '');
  } catch (error) {
    if (!outdated()) showCode('', error.message);
  }
}

export async function saveModelCode() {
  const project = currentGetProject();
  if (!project || !codeEditor || !codeDirty) return true;
  const sent = codeEditor.value;
  saveInFlight = true;
  try {
    const res = await api(`/api/projects/${encodeURIComponent(project)}/code`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ code: sent }),
    });
    if (res.ok) {
      // Anything typed while the request ran is still unsaved.
      codeDirty = codeEditor.value !== sent;
      updateCodeStats();
      return true;
    }
    return false;
  } catch (error) {
    currentAddMessage(`Failed to save code: ${error.message}`, 'error');
    return false;
  } finally {
    saveInFlight = false;
  }
}

export function setViewerMode(mode) {
  const isCode = mode === 'code';
  if (viewerPanel) viewerPanel.dataset.viewerMode = isCode ? 'code' : '3d';
  if (viewTab3d) {
    viewTab3d.classList.toggle('active', !isCode);
    viewTab3d.setAttribute('aria-selected', String(!isCode));
  }
  if (viewTabCode) {
    viewTabCode.classList.toggle('active', isCode);
    viewTabCode.setAttribute('aria-selected', String(isCode));
  }
  if (viewerContainer) viewerContainer.hidden = isCode;
  if (codeView) codeView.hidden = !isCode;
  if (!isCode) {
    currentViewer?.resize();
    return Promise.resolve();
  }
  codeEditor?.focus();
  updateCodeGutter();
  updateCodeHighlight();
  return codeDirty ? Promise.resolve() : loadModelCode();
}

export async function triggerBuild(sourceBtn = buildBtn) {
  const project = currentGetProject();
  if (!project) return currentAddMessage('Create or select a project first.', 'error');
  const btn = sourceBtn || buildBtn;
  if (btn?.disabled) return;
  if (btn) btn.disabled = true;
  const label = btn?.querySelector('span');
  const defaultLabel = label ? label.textContent : 'Build';
  if (label) label.textContent = 'Building…';
  try {
    if (!(await saveModelCode())) return;
    const res = await api(`/api/projects/${encodeURIComponent(project)}/build`, {
      method: 'POST',
    });
    if (res.ok) {
      if (res.preview_id && currentOnBuildSuccess) {
        await currentOnBuildSuccess(res.preview_id);
      }
      await loadModelCode();
      if (btn) flashButtonFeedback(btn, 'Built!', { duration: 1200, resetText: defaultLabel });
    } else {
      throw new Error(res.error || 'Build failed.');
    }
  } catch (error) {
    currentAddMessage(`CAD build failed: ${error.message}`, 'error');
  } finally {
    if (btn) btn.disabled = false;
    if (label && label.textContent === 'Building…') {
      label.textContent = defaultLabel;
    }
  }
}

export async function jumpToEditorLine(lineNumber, popoverToClose = null) {
  await setViewerMode('code');
  if (!codeEditor) return;
  const lines = codeEditor.value.split('\n');
  let charPos = 0;
  for (let i = 0; i < Math.min(lineNumber - 1, lines.length); i++) {
    charPos += lines[i].length + 1;
  }
  codeEditor.focus();
  const targetEnd = charPos + (lines[lineNumber - 1] ? lines[lineNumber - 1].length : 0);
  codeEditor.setSelectionRange(charPos, targetEnd);
  const lineHeight = 19.5;
  codeEditor.scrollTop = Math.max(0, (lineNumber - 4) * lineHeight);
  syncCodeScroll();
  if (popoverToClose) popoverToClose.hidden = true;
}

export function initEditor({ getProject, viewer, onBuildSuccess, addMessage }) {
  currentGetProject = getProject;
  currentViewer = viewer;
  currentOnBuildSuccess = onBuildSuccess;
  currentAddMessage = addMessage;
  registerOpenScadHighlight();

  viewTab3d?.addEventListener('click', () => setViewerMode('3d'));
  viewTabCode?.addEventListener('click', () => setViewerMode('code'));

  codeEditor?.addEventListener('scroll', syncCodeScroll);

  codeEditor?.addEventListener('input', () => {
    codeDirty = true;
    updateCodeStats();
  });

  codeEditor?.addEventListener('keydown', async event => {
    if (event.key === 'Tab' && !codeEditor.readOnly) {
      event.preventDefault();
      const start = codeEditor.selectionStart;
      const end = codeEditor.selectionEnd;
      codeEditor.value = codeEditor.value.substring(0, start) + '  ' + codeEditor.value.substring(end);
      codeEditor.selectionStart = codeEditor.selectionEnd = start + 2;
      codeDirty = true;
      updateCodeStats();
    } else if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 's') {
      event.preventDefault();
      await handleSaveCodeAction();
    } else if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') {
      event.preventDefault();
      await triggerBuild(btnCodeBuild || buildBtn);
    }
  });

  async function handleSaveCodeAction() {
    const project = currentGetProject();
    if (!project || !codeEditor) return;
    if (await saveModelCode()) {
      flashButtonFeedback(saveCodeBtn, 'Saved!');
    } else {
      flashButtonFeedback(saveCodeBtn, 'Error', { className: 'error' });
    }
  }

  saveCodeBtn?.addEventListener('click', handleSaveCodeAction);

  copyCodeBtn?.addEventListener('click', async () => {
    if (!codeEditor?.value) return;
    const ok = await copyTextToClipboard(codeEditor.value);
    if (ok) flashButtonFeedback(copyCodeBtn, 'Copied!');
  });

  buildBtn?.addEventListener('click', () => triggerBuild(buildBtn));
  btnCodeBuild?.addEventListener('click', () => triggerBuild(btnCodeBuild));

  window.addEventListener('beforeunload', event => {
    if (!codeDirty) return;
    event.preventDefault();
    event.returnValue = '';
  });
}

