import { api, escapeHTML, checkPreflight, formatCompactTokens, formatShortDate } from './utils.js';

const balancesGrid = document.querySelector('#provider-balances-grid');
const refreshAllBtn = document.querySelector('#spending-refresh-btn');
const periodTabsEl = document.querySelector('#period-tabs');
const tableContainer = document.querySelector('#project-spending-container');

const summaryCostEl = document.querySelector('#summary-cost');
const summaryCostSubEl = document.querySelector('#summary-cost-sub');
const summaryTokensEl = document.querySelector('#summary-tokens');
const summaryTokensSubEl = document.querySelector('#summary-tokens-sub');
const summaryCacheEl = document.querySelector('#summary-cache');
const summaryCacheSubEl = document.querySelector('#summary-cache-sub');
const summaryCallsEl = document.querySelector('#summary-calls');
const summaryCallsSubEl = document.querySelector('#summary-calls-sub');

let activePeriod = 'all';
let activeProvider = '';
let providerCardsData = [];
let currentReport = null;
let sortState = { key: 'cost', dir: 'desc' };
let balancesSeq = 0;
let spendingSeq = 0;
let liveReloadTimer = null;
const refreshingProviders = new Set();

function formatCurrency(amount, currency = 'USD') {
  const num = Number(amount);
  if (!Number.isFinite(num)) return '—';
  const curr = String(currency || 'USD').toUpperCase();
  const symbols = { USD: '$', CNY: '¥', RMB: '¥', EUR: '€', GBP: '£' };
  const abs = Math.abs(num);
  const decimals = abs > 0 && abs < 0.01 ? 4 : 2;
  const formatted = num.toFixed(decimals);
  const sym = symbols[curr];
  if (sym) {
    return num < 0 ? `-${sym}${Math.abs(num).toFixed(decimals)}` : `${sym}${formatted}`;
  }
  return `${formatted} ${curr}`;
}

function formatTrackedCost(amount) {
  const num = Number(amount);
  if (!Number.isFinite(num) || num < 0) return '—';
  if (num === 0) return '$0.00';
  if (num < 0.0001) return '<$0.0001';
  if (num < 0.01) return `$${num.toFixed(4)}`;
  return `$${num.toFixed(3)}`;
}

function formatTokens(value) {
  const formatted = formatCompactTokens(value);
  return formatted === '—' ? '0' : formatted;
}

function formatDate(iso) {
  return formatShortDate(iso, { includeTime: true, relative: true });
}

function providerShortLabel(provider) {
  const map = {
    openrouter: 'OpenRouter',
    mimo: 'Xiaomi MiMo',
    openai: 'OpenAI',
    gemini: 'Google AI Studio',
    vertex: 'Vertex AI',
    ollama: 'Ollama',
  };
  return map[String(provider || '').toLowerCase()] || (provider || 'Provider');
}

function providerCardTemplate(data) {
  const provider = String(data.provider || '').toLowerCase();
  const currency = String(data.currency || 'USD').toUpperCase();
  const title = data.label || providerShortLabel(provider);
  const isActive = provider && provider === activeProvider;

  const hasBalance = data.balance != null && Number.isFinite(Number(data.balance));
  const balanceVal = hasBalance ? Number(data.balance) : null;
  const hasKeySpent = data.key_spent != null && Number.isFinite(Number(data.key_spent));
  const hasDaily = data.usage_daily != null && Number.isFinite(Number(data.usage_daily));
  const hasWeekly = data.usage_weekly != null && Number.isFinite(Number(data.usage_weekly));
  const hasMonthly = data.usage_monthly != null && Number.isFinite(Number(data.usage_monthly));
  const hasTotalSpent = data.total_spent != null && Number.isFinite(Number(data.total_spent));
  const isError = data.status === 'error' || data.status === 'unconfigured';

  let stateClass = 'state-ok';
  let heroValue = '';
  let heroCaption = '';

  if (data.is_local) {
    stateClass = 'state-muted';
    heroValue = 'Local / Free';
    heroCaption = 'No API billing';
  } else if (hasBalance) {
    heroValue = formatCurrency(balanceVal, currency);
    heroCaption = 'Remaining balance';
    if (balanceVal < 1.0) stateClass = 'state-low';
  } else if (hasMonthly || hasKeySpent || hasDaily) {
    if (hasMonthly) {
      heroValue = formatCurrency(data.usage_monthly, currency);
      heroCaption = 'This month (UTC)';
    } else if (hasKeySpent) {
      heroValue = formatCurrency(data.key_spent, currency);
      heroCaption = 'Key total spent';
    } else {
      heroValue = formatCurrency(data.usage_daily, currency);
      heroCaption = 'Today (UTC)';
    }
  } else if (isError) {
    stateClass = 'state-error';
    heroValue = data.status === 'unconfigured' ? 'Not Configured' : 'Error';
    heroCaption = 'Connection status';
  } else {
    stateClass = 'state-muted';
    heroValue = data.status === 'active' ? 'Connected' : 'Unsupported';
    heroCaption = 'No balance API';
  }

  const rows = [];
  if (data.total_credits != null && Number.isFinite(Number(data.total_credits))) {
    rows.push(['Total Credits', formatCurrency(data.total_credits, currency)]);
  }
  if (data.cash_balance != null && Number.isFinite(Number(data.cash_balance))) {
    rows.push(['Cash Balance', formatCurrency(data.cash_balance, currency)]);
  }
  if (data.gift_balance != null && Number.isFinite(Number(data.gift_balance)) && Number(data.gift_balance) > 0) {
    rows.push(['Bonus / Gift', formatCurrency(data.gift_balance, currency)]);
  }
  if (data.frozen_balance != null && Number.isFinite(Number(data.frozen_balance)) && Number(data.frozen_balance) > 0) {
    rows.push(['Frozen', formatCurrency(data.frozen_balance, currency)]);
  }
  if (data.credit_available != null && Number.isFinite(Number(data.credit_available)) && Number(data.credit_available) > 0) {
    rows.push(['Credit Available', formatCurrency(data.credit_available, currency)]);
  }
  if (data.key_limit != null && Number.isFinite(Number(data.key_limit))) {
    rows.push(['Key Limit', formatCurrency(data.key_limit, currency)]);
  }
  if (data.limit_remaining != null && Number.isFinite(Number(data.limit_remaining))) {
    rows.push(['Key Remaining', formatCurrency(data.limit_remaining, currency)]);
  }
  if (hasDaily) rows.push(['Today (UTC)', formatCurrency(data.usage_daily, currency)]);
  if (hasWeekly) rows.push(['This Week', formatCurrency(data.usage_weekly, currency)]);
  if (hasMonthly) rows.push(['This Month', formatCurrency(data.usage_monthly, currency)]);
  if (hasKeySpent && !data.is_local) rows.push(['Key Total', formatCurrency(data.key_spent, currency)]);
  if (hasTotalSpent && !data.is_local) rows.push(['Account Total', formatCurrency(data.total_spent, currency)]);

  const rowsHtml = rows.length
    ? `<dl class="provider-card-grid">${rows
        .map(([k, v]) => `<dt>${escapeHTML(k)}</dt><dd>${escapeHTML(v)}</dd>`)
        .join('')}</dl>`
    : '';

  const errorHtml = data.error
    ? `<p class="balance-error-text">${escapeHTML(data.error)}</p>`
    : '';
  const noteText = data.note || data.reason;
  const noteHtml = noteText
    ? `<p class="balance-note">${escapeHTML(noteText)}</p>`
    : '';

  const updatedDate = data.updated_at ? new Date(data.updated_at) : null;
  const updatedTime = updatedDate && !Number.isNaN(updatedDate.getTime())
    ? updatedDate.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })
    : '';
  const hasMonetaryMetric = hasBalance || hasMonthly || hasKeySpent || hasDaily || hasWeekly || hasTotalSpent;
  const footerLabel = data.is_local
    ? 'Local'
    : ((data.has_balance_api || hasMonetaryMetric) ? currency : 'Status only');
  const isRefreshing = refreshingProviders.has(provider);

  return `
    <article class="provider-card ${stateClass}" data-provider="${escapeHTML(provider)}">
      <div class="provider-card-header">
        <div class="provider-card-title">
          <span class="provider-status-dot" aria-hidden="true"></span>
          <h3>${escapeHTML(title)}</h3>
          ${isActive ? '<span class="provider-active-badge">Active</span>' : ''}
        </div>
        <button type="button" class="quiet icon-only provider-refresh-btn${isRefreshing ? ' spinning' : ''}" data-provider="${escapeHTML(provider)}"${isRefreshing ? ' disabled' : ''} title="Refresh ${escapeHTML(title)}" aria-label="Refresh ${escapeHTML(title)}">↻</button>
      </div>
      <div class="provider-card-hero">
        <span class="provider-hero-value">${escapeHTML(heroValue)}</span>
        <span class="provider-hero-caption">${escapeHTML(heroCaption)}</span>
      </div>
      ${rowsHtml}
      ${errorHtml}
      ${noteHtml}
      <div class="provider-card-footer">
        <span>${escapeHTML(footerLabel)}</span>
        <span>${updatedTime ? `Updated ${escapeHTML(updatedTime)}` : ''}</span>
      </div>
    </article>
  `;
}

function renderProviderBalances() {
  if (!balancesGrid) return;
  if (!providerCardsData.length) {
    balancesGrid.innerHTML = '<div class="spending-empty-inline">No providers configured in config.yaml.</div>';
    return;
  }
  balancesGrid.innerHTML = providerCardsData.map(providerCardTemplate).join('');
}

async function loadProviderBalances({ forceRefresh = false } = {}) {
  if (!balancesGrid) return;
  const reqId = ++balancesSeq;
  try {
    const qs = forceRefresh ? '?refresh=1' : '';
    const data = await api(`/api/provider/balances${qs}`);
    if (reqId !== balancesSeq) return;
    activeProvider = String(data.active_provider || '').toLowerCase();
    providerCardsData = Array.isArray(data.providers) ? data.providers : [];
    renderProviderBalances();
  } catch (err) {
    if (reqId !== balancesSeq) return;
    if (!providerCardsData.length) {
      balancesGrid.innerHTML = `<div class="spending-empty-inline error">Failed to load provider balances: ${escapeHTML(err.message)}</div>`;
    }
  }
}

async function refreshSingleProvider(provider, btnEl) {
  const key = String(provider || '').toLowerCase();
  if (!key || refreshingProviders.has(key)) return;
  refreshingProviders.add(key);
  if (btnEl) {
    btnEl.disabled = true;
    btnEl.classList.add('spinning');
  }
  const seqBefore = balancesSeq;
  try {
    const params = new URLSearchParams({ provider: key, refresh: '1' });
    const updated = await api(`/api/provider/balance?${params.toString()}`);
    if (seqBefore !== balancesSeq) return;
    const idx = providerCardsData.findIndex(
      p => String(p.provider || '').toLowerCase() === key
    );
    if (idx >= 0) {
      providerCardsData[idx] = updated;
    } else {
      providerCardsData.push(updated);
    }
  } catch {
    // Keep existing card on transient failure
  } finally {
    refreshingProviders.delete(key);
    renderProviderBalances();
  }
}

function renderSummaryStrip(report) {
  const s = report?.summary || {};
  const hasCost = Boolean(s.has_cost);
  const costVal = Number(s.cost) || 0;
  const prompt = Number(s.prompt_tokens) || 0;
  const completion = Number(s.completion_tokens) || 0;
  const cached = Number(s.cached_tokens) || 0;
  const calls = Number(s.calls) || 0;
  const unpriced = Number(s.unpriced_calls) || 0;
  const hitRate = Number(s.cache_hit_rate) || 0;

  if (summaryCostEl) {
    summaryCostEl.textContent = hasCost ? formatTrackedCost(costVal) : '—';
  }
  if (summaryCostSubEl) {
    if (!calls) {
      summaryCostSubEl.textContent = 'No usage recorded';
    } else if (!hasCost) {
      summaryCostSubEl.textContent = `${calls} unpriced ${calls === 1 ? 'call' : 'calls'}`;
    } else if (unpriced > 0) {
      summaryCostSubEl.textContent = `+ ${unpriced} without API cost`;
    } else {
      summaryCostSubEl.textContent = 'Exact provider cost';
    }
  }

  if (summaryTokensEl) {
    summaryTokensEl.textContent = calls > 0
      ? `↑${formatTokens(prompt)} ↓${formatTokens(completion)}`
      : '—';
    summaryTokensEl.title = `Prompt: ${prompt.toLocaleString()} | Completion: ${completion.toLocaleString()}`;
  }
  if (summaryTokensSubEl) {
    const total = prompt + completion;
    summaryTokensSubEl.textContent = total > 0 ? `${formatTokens(total)} total` : '';
  }

  if (summaryCacheEl) {
    summaryCacheEl.textContent = prompt > 0 ? `${Math.round(hitRate)}%` : '—';
  }
  if (summaryCacheSubEl) {
    summaryCacheSubEl.textContent = cached > 0 ? `${formatTokens(cached)} cached` : '';
  }

  if (summaryCallsEl) {
    summaryCallsEl.textContent = calls > 0 ? calls.toLocaleString() : '0';
  }
  if (summaryCallsSubEl) {
    const projCount = Number(s.project_count) || 0;
    summaryCallsSubEl.textContent = projCount > 0
      ? `${projCount} ${projCount === 1 ? 'project' : 'projects'}`
      : '';
  }
}

function sortProjects(projects) {
  const { key, dir } = sortState;
  const factor = dir === 'asc' ? 1 : -1;
  return [...projects].sort((a, b) => {
    if (key === 'name') {
      return factor * String(a.name || '').localeCompare(String(b.name || ''), undefined, { sensitivity: 'base' });
    }
    if (key === 'cost') {
      const aHas = a.has_cost ? 1 : 0;
      const bHas = b.has_cost ? 1 : 0;
      if (aHas !== bHas) return bHas - aHas; // Always keep priced rows ahead of unpriced "—"
      const diff = (Number(a.cost) || 0) - (Number(b.cost) || 0);
      if (diff !== 0) return factor * diff;
      return ((Number(b.prompt_tokens) || 0) + (Number(b.completion_tokens) || 0))
        - ((Number(a.prompt_tokens) || 0) + (Number(a.completion_tokens) || 0));
    }
    if (key === 'tokens') {
      const aTok = (Number(a.prompt_tokens) || 0) + (Number(a.completion_tokens) || 0);
      const bTok = (Number(b.prompt_tokens) || 0) + (Number(b.completion_tokens) || 0);
      return factor * (aTok - bTok);
    }
    if (key === 'calls') {
      return factor * ((Number(a.calls) || 0) - (Number(b.calls) || 0));
    }
    if (key === 'last_activity') {
      const aTime = a.last_activity ? Date.parse(a.last_activity) || 0 : 0;
      const bTime = b.last_activity ? Date.parse(b.last_activity) || 0 : 0;
      return factor * (aTime - bTime);
    }
    return 0;
  });
}

function renderCostCell(entry) {
  if (!entry.has_cost) {
    const tip = entry.unpriced_calls > 0
      ? `${entry.unpriced_calls} ${entry.unpriced_calls === 1 ? 'call' : 'calls'} without per-request provider cost`
      : 'No exact cost reported';
    return `<span class="cost-muted" title="${escapeHTML(tip)}">—</span>`;
  }
  const formatted = formatTrackedCost(entry.cost);
  if (entry.unpriced_calls > 0) {
    const tip = `Exact cost from priced calls (+ ${entry.unpriced_calls} unpriced ${entry.unpriced_calls === 1 ? 'call' : 'calls'})`;
    return `<span class="cost-value" title="${escapeHTML(tip)}">${escapeHTML(formatted)}<span class="cost-partial-mark">*</span></span>`;
  }
  return `<span class="cost-value">${escapeHTML(formatted)}</span>`;
}

function renderTokensCell(entry) {
  const prompt = Number(entry.prompt_tokens) || 0;
  const completion = Number(entry.completion_tokens) || 0;
  const cached = Number(entry.cached_tokens) || 0;
  const tip = `Prompt: ${prompt.toLocaleString()} | Completion: ${completion.toLocaleString()} | Cached: ${cached.toLocaleString()}`;
  return `<span class="tokens-mono" title="${escapeHTML(tip)}">↑${formatTokens(prompt)} ↓${formatTokens(completion)}</span>`;
}

function sortIndicator(key) {
  if (sortState.key !== key) return '';
  return sortState.dir === 'asc' ? ' ▲' : ' ▼';
}

function renderProjectTable(report) {
  if (!tableContainer) return;
  const projects = Array.isArray(report?.projects) ? report.projects : [];
  const deleted = report?.deleted_projects || null;
  const lessons = report?.lessons || null;

  if (!projects.length && !deleted && !lessons) {
    const periodLabel = {
      today: 'today',
      week: 'this week',
      month: 'this month',
      all: 'yet',
    }[activePeriod] || 'in this period';
    tableContainer.innerHTML = `
      <div class="spending-empty">
        <div class="empty-icon">◇</div>
        <h3>No project spending recorded ${escapeHTML(periodLabel)}</h3>
        <p>Usage and exact provider costs will appear here as you run CAD tasks.</p>
      </div>
    `;
    return;
  }

  const sorted = sortProjects(projects);
  const rowsHtml = sorted.map(proj => {
    const encoded = encodeURIComponent(proj.name);
    const callsCount = Number(proj.calls || 0);
    const dateLabel = formatDate(proj.last_activity);
    return `
      <tr>
        <td class="col-project">
          <a href="/project/${encoded}" class="spending-project-link">${escapeHTML(proj.name)}</a>
          <span class="mobile-row-meta">${callsCount.toLocaleString()} ${callsCount === 1 ? 'call' : 'calls'} · ${escapeHTML(dateLabel)}</span>
        </td>
        <td class="col-num">${renderCostCell(proj)}</td>
        <td class="col-num">${renderTokensCell(proj)}</td>
        <td class="col-num col-calls">${callsCount.toLocaleString()}</td>
        <td class="col-date" title="${escapeHTML(proj.last_activity || '')}">${escapeHTML(dateLabel)}</td>
      </tr>
    `;
  }).join('');

  const deletedCalls = Number(deleted?.calls || 0);
  const deletedDateLabel = deleted ? formatDate(deleted.last_activity) : '';
  const deletedHtml = deleted
    ? `
      <tr class="spending-deleted-row">
        <td class="col-project">
          <span class="deleted-project-label">Deleted Projects (${Number(deleted.count || 0)})</span>
          <span class="archived-badge">Archived</span>
          <span class="mobile-row-meta">${deletedCalls.toLocaleString()} ${deletedCalls === 1 ? 'call' : 'calls'} · ${escapeHTML(deletedDateLabel)}</span>
        </td>
        <td class="col-num">${renderCostCell(deleted)}</td>
        <td class="col-num">${renderTokensCell(deleted)}</td>
        <td class="col-num col-calls">${deletedCalls.toLocaleString()}</td>
        <td class="col-date" title="${escapeHTML(deleted.last_activity || '')}">${escapeHTML(deletedDateLabel)}</td>
      </tr>
    `
    : '';

  const lessonCalls = Number(lessons?.calls || 0);
  const lessonDateLabel = lessons ? formatDate(lessons.last_activity) : '';
  const lessonsHtml = lessons
    ? `
      <tr class="spending-deleted-row">
        <td class="col-project">
          <span class="deleted-project-label">Lesson compaction</span>
          <span class="mobile-row-meta">${lessonCalls.toLocaleString()} ${lessonCalls === 1 ? 'call' : 'calls'} · ${escapeHTML(lessonDateLabel)}</span>
        </td>
        <td class="col-num">${renderCostCell(lessons)}</td>
        <td class="col-num">${renderTokensCell(lessons)}</td>
        <td class="col-num col-calls">${lessonCalls.toLocaleString()}</td>
        <td class="col-date" title="${escapeHTML(lessons.last_activity || '')}">${escapeHTML(lessonDateLabel)}</td>
      </tr>
    `
    : '';

  const sortHeader = (key, label, cls = '') => {
    const active = sortState.key === key;
    const ariaSort = active ? (sortState.dir === 'asc' ? 'ascending' : 'descending') : 'none';
    return `<th class="${cls}" aria-sort="${ariaSort}"><button type="button" class="sort-btn${active ? ' active' : ''}" data-sort="${key}">${escapeHTML(label)}${sortIndicator(key)}</button></th>`;
  };

  tableContainer.innerHTML = `
    <table class="spending-table">
      <thead>
        <tr>
          ${sortHeader('name', 'Project', 'col-project')}
          ${sortHeader('cost', 'Cost', 'col-num')}
          ${sortHeader('tokens', 'Tokens', 'col-num')}
          ${sortHeader('calls', 'Calls', 'col-num col-calls')}
          ${sortHeader('last_activity', 'Last Active', 'col-date')}
        </tr>
      </thead>
      <tbody>
        ${rowsHtml}
        ${deletedHtml}
        ${lessonsHtml}
      </tbody>
    </table>
  `;
}

async function loadSpendingReport() {
  const reqId = ++spendingSeq;
  try {
    const params = new URLSearchParams({ period: activePeriod });
    const data = await api(`/api/spending?${params.toString()}`);
    if (reqId !== spendingSeq) return;
    currentReport = data;
    renderSummaryStrip(data);
    renderProjectTable(data);
  } catch (err) {
    if (reqId !== spendingSeq) return;
    if (tableContainer) {
      tableContainer.innerHTML = `<div class="spending-empty"><p class="error">Failed to load spending data: ${escapeHTML(err.message)}</p></div>`;
    }
  }
}

function scheduleLiveReload() {
  if (liveReloadTimer) clearTimeout(liveReloadTimer);
  liveReloadTimer = setTimeout(() => {
    liveReloadTimer = null;
    loadSpendingReport();
  }, 400);
}

periodTabsEl?.addEventListener('click', (e) => {
  const btn = e.target.closest('.period-tab');
  if (!btn) return;
  const period = btn.dataset.period;
  if (!period || period === activePeriod) return;
  activePeriod = period;
  periodTabsEl.querySelectorAll('.period-tab').forEach(tab => {
    const isActive = tab.dataset.period === activePeriod;
    tab.classList.toggle('active', isActive);
    tab.setAttribute('aria-pressed', String(isActive));
  });
  loadSpendingReport();
});

tableContainer?.addEventListener('click', (e) => {
  const btn = e.target.closest('.sort-btn');
  if (!btn || !currentReport) return;
  const key = btn.dataset.sort;
  if (!key) return;
  if (sortState.key === key) {
    sortState.dir = sortState.dir === 'desc' ? 'asc' : 'desc';
  } else {
    sortState = { key, dir: key === 'name' ? 'asc' : 'desc' };
  }
  renderProjectTable(currentReport);
});

balancesGrid?.addEventListener('click', (e) => {
  const btn = e.target.closest('.provider-refresh-btn');
  if (!btn) return;
  const provider = btn.dataset.provider;
  refreshSingleProvider(provider, btn);
});

refreshAllBtn?.addEventListener('click', async () => {
  refreshAllBtn.disabled = true;
  refreshAllBtn.classList.add('spinning');
  try {
    await Promise.all([
      loadProviderBalances({ forceRefresh: true }),
      loadSpendingReport(),
    ]);
  } finally {
    refreshAllBtn.disabled = false;
    refreshAllBtn.classList.remove('spinning');
  }
});

function initStream() {
  if (typeof window.connectSharedStream !== 'function') return;
  let streamHadError = false;
  window.connectSharedStream({
    onOpen: () => {
      if (streamHadError) {
        streamHadError = false;
        scheduleLiveReload();
      }
    },
    onError: () => {
      streamHadError = true;
    },
    onEvent: (type) => {
      if (
        type === 'agent_usage'
        || type === 'project_deleted'
        || type === 'project_renamed'
        || type === 'stream_reset'
      ) {
        scheduleLiveReload();
      }
    },
  });
}

checkPreflight();
Promise.all([
  loadProviderBalances(),
  loadSpendingReport(),
]);
initStream();
