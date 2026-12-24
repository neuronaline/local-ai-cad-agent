import { api, escapeHTML, checkPreflight, formatShortDate } from './utils.js';

const grid = document.querySelector('#projects-grid');
const searchInput = document.querySelector('#project-search');
const sortSelect = document.querySelector('#project-sort');
const projectsCount = document.querySelector('#projects-count');
let allProjects = [];

const SORT_STORAGE_KEY = 'cad_projects_sort';
let currentSort = 'modified';
try {
  const saved = localStorage.getItem(SORT_STORAGE_KEY);
  if (saved && ['modified', 'name', 'created'].includes(saved)) {
    currentSort = saved;
  }
} catch {}
if (sortSelect) sortSelect.value = currentSort;

function formatDimensions(dims) {
  if (!Array.isArray(dims) || dims.length !== 3) return '';
  const nums = dims.map(Number);
  if (!nums.every(Number.isFinite) || Math.max(...nums) <= 0) return '';
  return `${nums.map(d => (d < 10 && !Number.isInteger(d) ? d.toFixed(1) : Math.round(d))).join('×')} mm`;
}

function placeholderPreviewHtml(hasModel) {
  return `<div class="card-thumb-placeholder" aria-hidden="true">
    <span class="card-glyph">${hasModel ? '◈' : '◇'}</span>
    <span class="card-thumb-hint">${hasModel ? '3D Model' : 'Empty project'}</span>
  </div>`;
}

function verificationBadgeHtml(status) {
  if (status === 'pass') return '<span class="card-status-pill is-pass" title="Geometry verified">✓ Verified</span>';
  if (status === 'warn') return '<span class="card-status-pill is-warn" title="Printability warning">⚠ Warning</span>';
  if (status === 'fail') return '<span class="card-status-pill is-fail" title="Verification critical issue">✕ Issue</span>';
  return '';
}

function cardTemplate(project) {
  const name = escapeHTML(project.name);
  const encodedName = encodeURIComponent(project.name);
  const runningBadge = project.is_running
    ? '<span class="running-badge" title="Agent task running"><span class="running-dot"></span> Running</span>'
    : '';
  const statusPill = runningBadge || verificationBadgeHtml(project.verification_status);
  const dimsLabel = formatDimensions(project.dimensions_mm);
  const dimsBadge = dimsLabel ? `<span class="card-dims-pill">${escapeHTML(dimsLabel)}</span>` : '';

  const previewHtml = project.has_thumbnail
    ? `<img class="card-thumb-img" src="/api/projects/${encodedName}/thumbnail${project.thumbnail_version ? `?v=${encodeURIComponent(project.thumbnail_version)}` : ''}" alt="${name} preview" data-has-model="${project.has_model ? 'true' : 'false'}" loading="lazy">`
    : placeholderPreviewHtml(project.has_model);

  const modifiedLabel = formatShortDate(project.modified_at, { relative: true });
  const createdTitle = project.created_at ? `Created ${formatShortDate(project.created_at)}` : '';

  return `
    <div class="project-card" data-name="${name}">
      <a href="/project/${encodedName}" class="card-preview" tabindex="-1" aria-hidden="true">
        ${previewHtml}
        ${statusPill ? `<div class="card-preview-badges">${statusPill}</div>` : ''}
      </a>
      <a href="/project/${encodedName}" class="card-body">
        <h3 class="card-name" title="${name}">${name}</h3>
        <div class="card-meta">
          <span class="card-date" title="${escapeHTML(createdTitle)}">Modified ${escapeHTML(modifiedLabel)}</span>
          ${dimsBadge}
        </div>
      </a>
      <div class="card-footer">
        <a href="/project/${encodedName}" class="card-open" tabindex="-1" aria-hidden="true">
          <span>Open</span>
          <svg class="icon" viewBox="0 0 24 24" aria-hidden="true" focusable="false">
            <path d="M5 12h14M13 5l7 7-7 7" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
          </svg>
        </a>
        <div class="card-actions">
          <button type="button" class="icon-btn rename-btn" title="Rename" aria-label="Rename ${name}">
            <svg class="icon" viewBox="0 0 24 24" aria-hidden="true" focusable="false">
              <path d="M21.174 6.812a1 1 0 0 0-3.986-3.987L3.842 16.174a2 2 0 0 0-.5.83l-1.321 4.352a.5.5 0 0 0 .623.622l4.353-1.32a2 2 0 0 0 .83-.497z" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>
              <path d="m15 5 4 4" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>
            </svg>
          </button>
          <button type="button" class="icon-btn delete-btn" title="Delete" aria-label="Delete ${name}">
            <svg class="icon" viewBox="0 0 24 24" aria-hidden="true" focusable="false">
              <path d="M19 7l-.867 12.142A2 2 0 0 1 16.138 21H7.862a2 2 0 0 1-1.995-1.858L5 7m5 4v6m4-6v6m1-10V4a1 1 0 0 0-1-1h-4a1 1 0 0 0-1 1v3M4 7h16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>
            </svg>
          </button>
        </div>
      </div>
    </div>
  `;
}

function compareProjectNames(a, b) {
  return String(a.name || '').localeCompare(String(b.name || ''), undefined, { sensitivity: 'base', numeric: true });
}

function sortProjectList(list) {
  return [...list].sort((a, b) => {
    if (currentSort === 'name') {
      return compareProjectNames(a, b);
    }
    if (currentSort === 'created') {
      const aTime = a.created_at ? Date.parse(a.created_at) || 0 : 0;
      const bTime = b.created_at ? Date.parse(b.created_at) || 0 : 0;
      if (bTime !== aTime) return bTime - aTime;
      return compareProjectNames(a, b);
    }
    // Default: Recently Modified first (running projects stay on top)
    if (Boolean(a.is_running) !== Boolean(b.is_running)) {
      return a.is_running ? -1 : 1;
    }
    const aTime = a.modified_at ? Date.parse(a.modified_at) || 0 : 0;
    const bTime = b.modified_at ? Date.parse(b.modified_at) || 0 : 0;
    if (bTime !== aTime) return bTime - aTime;
    return compareProjectNames(a, b);
  });
}

async function loadProjects() {
  try {
    const data = await api('/api/projects');
    allProjects = data.projects || [];
    filterAndRenderProjects();
  } catch (error) {
    grid.innerHTML = `<div class="empty-projects"><p class="error">Failed to load projects: ${escapeHTML(error.message)}</p></div>`;
  }
}

function filterAndRenderProjects() {
  const query = (searchInput?.value || '').trim().toLowerCase();
  const filtered = sortProjectList(
    query
      ? allProjects.filter(p => p.name.toLowerCase().includes(query))
      : allProjects
  );

  if (projectsCount) {
    if (!allProjects.length) {
      projectsCount.textContent = '';
      projectsCount.hidden = true;
    } else {
      projectsCount.hidden = false;
      projectsCount.textContent = query && filtered.length !== allProjects.length
        ? `${filtered.length} / ${allProjects.length}`
        : String(allProjects.length);
    }
  }

  if (!allProjects.length) {
    grid.innerHTML = `
      <div class="empty-projects">
        <div class="empty-icon">◇</div>
        <h2>No projects yet</h2>
        <p>Create your first CAD project to get started.</p>
        <button id="empty-cta" class="primary">Get Started</button>
      </div>
    `;
    return;
  }

  if (!filtered.length) {
    grid.innerHTML = `
      <div class="empty-projects">
        <div class="empty-icon">🔍</div>
        <h2>No matching projects</h2>
        <p>No project found matching "<strong>${escapeHTML(query)}</strong>"</p>
        <button type="button" id="clear-search-btn" class="quiet">Clear Search</button>
      </div>
    `;
    return;
  }

  grid.innerHTML = filtered.map(cardTemplate).join('');
}

searchInput?.addEventListener('input', () => filterAndRenderProjects());
sortSelect?.addEventListener('change', () => {
  currentSort = sortSelect.value || 'modified';
  try { localStorage.setItem(SORT_STORAGE_KEY, currentSort); } catch {}
  filterAndRenderProjects();
});

grid.addEventListener('error', (e) => {
  const img = e.target;
  if (!(img instanceof HTMLImageElement) || !img.classList.contains('card-thumb-img')) return;
  const tpl = document.createElement('template');
  tpl.innerHTML = placeholderPreviewHtml(img.dataset.hasModel === 'true');
  img.replaceWith(tpl.content);
}, true);

grid.addEventListener('click', (e) => {
  if (e.target.closest('#clear-search-btn')) {
    if (searchInput) {
      searchInput.value = '';
      searchInput.focus();
    }
    filterAndRenderProjects();
    return;
  }
  const card = e.target.closest('.project-card');
  const projectName = card?.dataset.name;
  if (e.target.closest('.rename-btn') && projectName) return openRenameModal(projectName);
  if (e.target.closest('.delete-btn') && projectName) return openDeleteConfirm(projectName);
  if (e.target.closest('#empty-cta')) return openNewProjectModal();
});

let lastFocusedElement = null;

function clearModalErrors() {
  document.querySelectorAll('.modal-error').forEach(el => {
    el.hidden = true;
    el.textContent = '';
  });
}

function showModalError(selector, message) {
  const el = document.querySelector(selector);
  if (!el) return;
  el.textContent = message;
  el.hidden = false;
}

function openModal(modal, focusTarget = null) {
  lastFocusedElement = document.activeElement;
  clearModalErrors();
  modal.classList.remove('hidden');
  if (focusTarget) {
    focusTarget.focus();
    if (typeof focusTarget.select === 'function') focusTarget.select();
  }
}

function closeModal(modal) {
  modal.classList.add('hidden');
  clearModalErrors();
  if (lastFocusedElement && typeof lastFocusedElement.focus === 'function') {
    lastFocusedElement.focus();
    lastFocusedElement = null;
  }
}

async function handleModalSubmit(submitBtn, errorSelector, actionAsync) {
  clearModalErrors();
  if (submitBtn) submitBtn.disabled = true;
  try {
    await actionAsync();
  } catch (error) {
    showModalError(errorSelector, error.message);
  } finally {
    if (submitBtn) submitBtn.disabled = false;
  }
}

document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') {
    const open = document.querySelector('.modal:not(.hidden)');
    if (open) closeModal(open);
  }
});

document.querySelectorAll('.modal').forEach(modal => {
  modal.addEventListener('click', (e) => {
    if (e.target === modal) closeModal(modal);
  });
});

document.addEventListener('click', (e) => {
  const cancelBtn = e.target.closest('#cancel-new-project, #cancel-rename, #cancel-delete');
  if (cancelBtn) {
    const modal = cancelBtn.closest('.modal');
    if (modal) closeModal(modal);
  }
});

/* ── New Project Modal ── */

const newProjectModal = document.querySelector('#new-project-modal');
const newProjectForm = document.querySelector('#new-project-form');
const newProjectName = document.querySelector('#new-project-name');

function openNewProjectModal() {
  newProjectName.value = '';
  openModal(newProjectModal, newProjectName);
}

document.querySelector('#new-project-btn')?.addEventListener('click', openNewProjectModal);

newProjectForm?.addEventListener('submit', async (e) => {
  e.preventDefault();
  const name = newProjectName.value.trim().replace(/\s+/g, ' ');
  if (!name) return;
  await handleModalSubmit(newProjectForm.querySelector('button[type="submit"]'), '#new-project-error', async () => {
    await api('/api/projects/new', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name }),
    });
    window.location.href = `/project/${encodeURIComponent(name)}`;
  });
});

/* ── Rename Modal ── */

const renameModal = document.querySelector('#rename-modal');
const renameForm = document.querySelector('#rename-form');
const renameName = document.querySelector('#rename-name');
let renameTarget = '';

function openRenameModal(name) {
  renameTarget = name;
  renameName.value = name;
  openModal(renameModal, renameName);
}

renameForm?.addEventListener('submit', async (e) => {
  e.preventDefault();
  const newName = renameName.value.trim().replace(/\s+/g, ' ');
  if (!newName || newName === renameTarget) {
    closeModal(renameModal);
    return;
  }
  await handleModalSubmit(renameForm.querySelector('button[type="submit"]'), '#rename-error', async () => {
    await api(`/api/projects/${encodeURIComponent(renameTarget)}/rename`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name: newName }),
    });
    await loadProjects();
    closeModal(renameModal);
  });
});

/* ── Delete Confirm ── */

const deleteModal = document.querySelector('#delete-confirm');
const deleteName = document.querySelector('#delete-project-name');
let deleteTarget = '';

function openDeleteConfirm(name) {
  deleteTarget = name;
  deleteName.textContent = name;
  openModal(deleteModal, document.querySelector('#cancel-delete'));
}

document.querySelector('#confirm-delete')?.addEventListener('click', async (e) => {
  await handleModalSubmit(e.currentTarget, '#delete-error', async () => {
    await api(`/api/projects/${encodeURIComponent(deleteTarget)}`, { method: 'DELETE' });
    await loadProjects();
    closeModal(deleteModal);
  });
});

// ``agent_status`` values that end (or park) a run; anything else means running.
const IDLE_STATUSES = new Set(['completed', 'failed', 'stopped', 'waiting_for_user', 'error']);

function setProjectsRunning(names, isRunning) {
  let changed = false;
  for (const name of names) {
    const item = allProjects.find(p => p.name === name);
    if (item && item.is_running !== isRunning) {
      item.is_running = isRunning;
      changed = true;
    }
  }
  if (changed) filterAndRenderProjects();
}

let projectsReloadTimer = null;
function scheduleProjectsReload() {
  if (projectsReloadTimer) clearTimeout(projectsReloadTimer);
  projectsReloadTimer = setTimeout(() => {
    projectsReloadTimer = null;
    loadProjects();
  }, 400);
}

function initStream() {
  // No project scope: the dashboard needs every project's lifecycle events.
  let streamHadError = false;
  window.connectSharedStream({
    onOpen: () => {
      if (streamHadError) {
        streamHadError = false;
        loadProjects();
      }
    },
    onError: () => {
      streamHadError = true;
    },
    onEvent: (type, data) => {
      if (['project_created', 'project_deleted', 'project_renamed', 'stream_reset'].includes(type)) {
        loadProjects();
      } else if (type === 'preview_updated' || type === 'revision_updated') {
        scheduleProjectsReload();
      } else if (type === 'agent_status' && data?.project) {
        const isRunning = !IDLE_STATUSES.has(data.status);
        setProjectsRunning([data.project], isRunning);
        if (!isRunning) scheduleProjectsReload();
      } else if (type === 'agent_stopped') {
        setProjectsRunning(data?.affected_projects || (data?.project ? [data.project] : []), false);
        scheduleProjectsReload();
      }
    },
  });
}

checkPreflight();
loadProjects();
initStream();
