/* LexiPath English SPA, theme "Defter ve Mürekkep" — zero external dependencies.
   Learner view by default; model internals sit behind the Researcher view switch (.research-only). */
'use strict';

const STORAGE_KEY = 'lexipath_v2_learner_id';
const SPANISH_ACCENTS = ['á', 'é', 'í', 'ó', 'ú', 'ñ', 'ü'];
const TOPIC_PREVIEW_WORD = {
  animals: 'gato',
  food: 'agua',
  home: 'casa',
  clothing: 'camisa',
  people: 'hombre',
  travel_objects: 'libro',
};
const MODE_META = {
  reverse_translate: { label: 'Writing', short: 'Writing', cls: '' },
  listen: { label: 'Listening', short: 'Listening', cls: 'listen' },
  speak: { label: 'Speaking', short: 'Speaking', cls: 'speak' },
  visual: { label: 'Picture', short: 'Picture', cls: 'visual' },
};
const DIM_LABELS = [
  ['text_accuracy', 'Text'],
  ['listen_accuracy', 'Listen'],
  ['repeat_improvement', 'Repeat'],
  ['temporal_retention', 'Retention'],
  ['hard_word_accuracy', 'Hard'],
  ['session_stability', 'Stability'],
];

const appState = {
  catalog: null,
  learners: [],
  data: null,
  how: null,
  view: 'loading',
  selectedTopics: new Set(['animals', 'food', 'home']),
  learnerName: '',
  activeRecorder: null,
  recordedChunks: [],
  busy: false,
  chat: null,
  board: null,
  welcomeSeen: new Set(),
  interestProfile: null,
};

function esc(value) {
  return String(value ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function pct(val) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return '—';
  return `${Math.round(Number(val) * 100)}%`;
}

const ICON_PATHS = {
  speaker: '<path d="M4 9v6h4l5 4V5L8 9H4z"/><path d="M16.5 8.5a5 5 0 0 1 0 7M19 6a8.5 8.5 0 0 1 0 12" fill="none"/>',
  mic: '<rect x="9" y="3" width="6" height="11" rx="3"/><path d="M5.5 11a6.5 6.5 0 0 0 13 0M12 17.5V21" fill="none"/>',
  stop: '<rect x="6" y="6" width="12" height="12" rx="1.5"/>',
  bulb: '<path d="M9 18h6M10 21h4M12 3a6 6 0 0 0-3.5 10.9c.6.5 1 1.2 1 2.1h5c0-.9.4-1.6 1-2.1A6 6 0 0 0 12 3z" fill="none"/>',
  heart: '<path d="M12 20s-7-4.4-7-10a4 4 0 0 1 7-2.6A4 4 0 0 1 19 10c0 5.6-7 10-7 10z" fill="none"/>',
  heartFill: '<path d="M12 20s-7-4.4-7-10a4 4 0 0 1 7-2.6A4 4 0 0 1 19 10c0 5.6-7 10-7 10z"/>',
};

function icon(name) {
  const filled = name === 'stop' || name === 'heartFill' || name === 'speaker' || name === 'mic';
  return `<svg class="icon" viewBox="0 0 24 24" aria-hidden="true" focusable="false" fill="${filled ? 'currentColor' : 'none'}" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">${ICON_PATHS[name] || ''}</svg>`;
}

/* Screen-reader announcement (polite live region in index.html) */
function announce(msg) {
  const el = document.getElementById('sr-status');
  if (!el) return;
  el.textContent = '';
  setTimeout(() => { el.textContent = msg || ''; }, 60);
}

/* After a screen change, move keyboard focus to its first meaningful element. */
function focusFirst(selectors) {
  for (const sel of selectors) {
    const el = document.querySelector(sel);
    if (el && el.offsetParent !== null) {
      if (!/^(INPUT|BUTTON|A|SELECT|TEXTAREA)$/.test(el.tagName)) el.setAttribute('tabindex', '-1');
      // keep the page heading in view: scroll to the top, then only as far as needed to show the element
      window.scrollTo(0, 0);
      el.focus({ preventScroll: true });
      if (el.getBoundingClientRect().bottom > window.innerHeight) el.scrollIntoView({ block: 'nearest' });
      return;
    }
  }
}

/* A Spanish word set like a dictionary entry: small-caps article, display word, italic gloss. */
function entryHtml(article, word, gloss, extra = '') {
  return `
    <div class="entry">
      <p class="entry-word" lang="es">${article ? `<span class="entry-article">${esc(article)}</span>` : ''}${esc(word)}</p>
      ${gloss ? `<p class="entry-gloss">${esc(gloss)}</p>` : ''}
      ${extra}
    </div>`;
}

function daysAgo(d) {
  if (d === null || d === undefined) return '';
  const n = Math.round(Number(d));
  if (n <= 0) return 'today';
  if (n === 1) return 'yesterday';
  return `${n} days ago`;
}

function showError(msg) {
  const toast = document.getElementById('error-message');
  toast.textContent = msg || 'Request failed.';
  toast.hidden = false;
  clearTimeout(showError._timer);
  showError._timer = setTimeout(() => { toast.hidden = true; }, 4500);
}

async function apiJson(url, options = {}) {
  const res = await fetch(url, {
    headers: options.body instanceof FormData ? undefined : { 'Content-Type': 'application/json' },
    ...options,
  });
  const payload = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(payload.error || `HTTP ${res.status}`);
  }
  return payload;
}

function setSidebarStep(activeKey, completedKeys = []) {
  document.querySelectorAll('.journey > li').forEach((el) => {
    const key = el.getAttribute('data-step');
    el.classList.toggle('active', key === activeKey);
    el.classList.toggle('done', completedKeys.includes(key));
    if (key === activeKey) el.setAttribute('aria-current', 'step');
    else el.removeAttribute('aria-current');
  });
}

function syncNavButtons() {
  const homeBtn = document.getElementById('home-button');
  const howBtn = document.getElementById('how-button');
  const dictBtn = document.getElementById('dict-button');
  const away = appState.view === 'how' || appState.view === 'dictionary';
  howBtn.hidden = appState.view === 'how';
  homeBtn.hidden = !away;
  // The dictionary belongs to a learner: shown once one is open, hidden while it is the current screen.
  dictBtn.hidden = !appState.data || appState.view === 'dictionary';
}

/* -------------------------------------------------------------------------
 * My Dictionary: every catalog word by topic (status, picture, audio, example)
 * ------------------------------------------------------------------------- */

const DICT_STATUS = {
  mastered: 'Mastered',
  learning: 'Learning',
  due: 'Review due',
  new: 'Not met yet',
  other_topic: 'Other topic',
};

function dictionaryRowsHtml(words) {
  return words.map((w) => `
    <li class="dict-row ${w.status === 'other_topic' ? 'dict-other' : ''}" data-search="${esc(`${w.spanish} ${w.english}`.toLowerCase())}">
      <img src="${esc(w.image)}" alt="" loading="lazy" class="dict-pic">
      <div class="dict-main">
        <p class="dict-word"><span class="dict-article" lang="es">${esc(w.article)}</span> <span lang="es">${esc(w.spanish)}</span>
          <span class="dict-en">${esc(w.english)}</span></p>
        <p class="dict-example"><span lang="es">${esc(w.example_es)}</span><br><small>${esc(w.example_en)}</small></p>
        ${(w.links || []).length ? `<p class="dict-links">Related: ${w.links.map((l) => `<span lang="es">${esc(l.spanish)}</span> (${esc(LINK_LABEL[l.kind] || l.kind)})`).join(' · ')}</p>` : ''}
      </div>
      <div class="dict-side">
        <span class="word-chip ${STATUS_META[w.status]?.cls || 'st-other'}">${esc(DICT_STATUS[w.status] || w.status)}</span>
        <small>${w.answered ? `${w.answered} answer${w.answered === 1 ? '' : 's'}${w.days_since_seen !== null ? ` · last seen ${daysAgo(w.days_since_seen)}` : ''}` : ''}</small>
        <button type="button" class="play-button dict-play" data-audio="${esc(w.audio)}" aria-label="Play ${esc(w.spanish)}">${icon('speaker')}</button>
      </div>
    </li>`).join('');
}

async function openDictionary() {
  if (!appState.data) return;
  appState.view = 'dictionary';
  syncNavButtons();
  setSidebarStep(null, []);
  const screen = document.getElementById('screen');
  screen.innerHTML = '<div class="loading" role="status">Opening your dictionary…</div>';
  let dict;
  try {
    dict = await apiJson(`/api/learners/${encodeURIComponent(appState.data.learner.id)}/dictionary`);
  } catch (err) {
    screen.innerHTML = `<div class="panel"><h1>Dictionary unavailable</h1><p class="hint">${esc(err.message)}</p></div>`;
    focusFirst(['#screen h1']);
    return;
  }
  const tabs = dict.topics.map((g, i) => `
    <button type="button" class="dict-tab${i === 0 ? ' active' : ''}" data-topic="${esc(g.topic)}" aria-pressed="${i === 0}">
      ${esc(g.title)}${g.chosen ? '' : ' <small>(not in your topics)</small>'}</button>`).join('');
  const sections = dict.topics.map((g, i) => `
    <section class="dict-topic" data-topic="${esc(g.topic)}" ${i === 0 ? '' : 'hidden'}>
      <ul class="dict-list">${dictionaryRowsHtml(g.words)}</ul>
    </section>`).join('');
  screen.innerHTML = `
    <div class="section-heading">
      <div>
        <p class="eyebrow">${esc(appState.data.learner.name)} · ${dict.total} words</p>
        <h1>My Dictionary</h1>
      </div>
    </div>
    <div class="panel">
      <div class="dict-tools">
        <label for="dict-search">Search Spanish or English</label>
        <input id="dict-search" type="search" placeholder="perro, dog…" autocomplete="off">
      </div>
      <div class="dict-tabs" role="group" aria-label="Topics">${tabs}</div>
      ${sections}
      <p class="empty-state" id="dict-empty" hidden>No word matches your search.</p>
    </div>`;
  focusFirst(['#screen h1']);

  const showTopic = (topic) => {
    screen.querySelectorAll('.dict-tab').forEach((b) => {
      const on = b.dataset.topic === topic;
      b.classList.toggle('active', on);
      b.setAttribute('aria-pressed', String(on));
    });
    screen.querySelectorAll('.dict-topic').forEach((s) => { s.hidden = s.dataset.topic !== topic; });
  };
  screen.querySelectorAll('.dict-tab').forEach((b) => b.addEventListener('click', () => {
    document.getElementById('dict-search').value = '';
    screen.querySelectorAll('.dict-row').forEach((r) => { r.hidden = false; });
    document.getElementById('dict-empty').hidden = true;
    showTopic(b.dataset.topic);
  }));
  document.getElementById('dict-search').addEventListener('input', (ev) => {
    const q = ev.target.value.trim().toLowerCase();
    let shown = 0;
    screen.querySelectorAll('.dict-topic').forEach((s) => {
      let any = false;
      s.querySelectorAll('.dict-row').forEach((r) => {
        const hit = !q || r.dataset.search.includes(q);
        r.hidden = !hit;
        if (hit) { any = true; shown += 1; }
      });
      // While searching, every topic with a match is shown; with an empty box, back to the active tab.
      s.hidden = q ? !any : s.dataset.topic !== screen.querySelector('.dict-tab.active')?.dataset.topic;
    });
    document.getElementById('dict-empty').hidden = !q || shown > 0;
    if (q) announce(shown ? `${shown} word${shown === 1 ? '' : 's'} found` : 'No word matches your search');
  });
  screen.querySelectorAll('.dict-play').forEach((b) => b.addEventListener('click', () => {
    new Audio(b.dataset.audio).play().catch(() => {});
  }));
}

/* -------------------------------------------------------------------------
 * Inline SVG Visualizers (Variant B Radar Analitik)
 * ------------------------------------------------------------------------- */

function learningZoneGaugeSvg(pCorrect) {
  const p = Math.max(0.02, Math.min(0.98, Number(pCorrect || 0.5)));
  const x = 18 + p * 304;
  const bandX = 18 + 0.60 * 304;
  const bandW = 0.20 * 304;
  const starX = 18 + 0.70 * 304;
  return `
    <svg class="lz-svg" viewBox="0 0 340 44" role="img" aria-label="Predicted recall ${Math.round(p * 100)}%; target zone 60 to 80%">
      <rect x="18" y="16" width="304" height="10" rx="5" fill="var(--paper-3)" stroke="var(--rule)" />
      <rect x="${bandX.toFixed(1)}" y="14" width="${bandW.toFixed(1)}" height="14" rx="4" fill="var(--accent-soft)" stroke="var(--accent)" stroke-width="1" />
      <line x1="${starX.toFixed(1)}" y1="10" x2="${starX.toFixed(1)}" y2="32" stroke="var(--accent)" stroke-width="1.5" stroke-dasharray="3 2" />
      <circle cx="${x.toFixed(1)}" cy="21" r="7" fill="var(--ink)" stroke="var(--paper-2)" stroke-width="2" />
      <text x="18" y="40" font-size="9.5" fill="var(--ink-2)">0%</text>
      <text x="${starX.toFixed(1)}" y="9" font-size="9" text-anchor="middle" fill="var(--accent)" font-weight="700">p*=70% Learning Zone</text>
      <text x="322" y="40" font-size="9.5" text-anchor="end" fill="var(--ink-2)">100%</text>
    </svg>`;
}

function mapDimRadius(dimKey, val) {
  const v = Number(val || 0);
  if (dimKey === 'repeat_improvement') {
    return Math.max(0.08, Math.min(0.95, 0.50 + 1.40 * v));
  }
  return Math.max(0.08, Math.min(0.98, v));
}

function radarChartSvg(shrunk, centroid) {
  const cx = 145;
  const cy = 135;
  const maxR = 88;
  const rings = [0.25, 0.50, 0.75, 1.0];

  const pt = (idx, frac) => {
    const ang = -Math.PI / 2 + (idx * 2 * Math.PI) / 6;
    return [cx + Math.cos(ang) * maxR * frac, cy + Math.sin(ang) * maxR * frac];
  };

  let gridHtml = rings.map((r) => {
    const pts = DIM_LABELS.map((_, i) => pt(i, r).map((v) => v.toFixed(1)).join(',')).join(' ');
    return `<polygon points="${pts}" fill="none" stroke="var(--hair)" stroke-width="1" />`;
  }).join('');

  const axesHtml = DIM_LABELS.map(([key, label], i) => {
    const [ax, ay] = pt(i, 1.0);
    const [lx, ly] = pt(i, 1.22);
    return `
      <line x1="${cx}" y1="${cy}" x2="${ax.toFixed(1)}" y2="${ay.toFixed(1)}" stroke="var(--chart-grid)" stroke-width="1" />
      <text x="${lx.toFixed(1)}" y="${(ly + 3).toFixed(1)}" font-size="10.5" font-weight="600" text-anchor="middle" fill="var(--ink)">${esc(label)}</text>
    `;
  }).join('');

  const centPts = DIM_LABELS.map(([k], i) => pt(i, mapDimRadius(k, centroid?.[k])).map((v) => v.toFixed(1)).join(',')).join(' ');
  const ownPts = DIM_LABELS.map(([k], i) => pt(i, mapDimRadius(k, shrunk?.[k])).map((v) => v.toFixed(1)).join(',')).join(' ');

  return `
    <svg class="svg-panel" viewBox="0 0 290 272" role="img" aria-label="6D profile radar: ${DIM_LABELS.map(([k, l]) => `${l} ${Math.round(Number(shrunk?.[k] || 0) * 100)}%`).join(', ')}">
      ${gridHtml}
      ${axesHtml}
      <polygon points="${centPts}" fill="var(--ink-2)" fill-opacity="0.10" stroke="var(--ink-2)" stroke-width="1.8" stroke-dasharray="4 3" />
      <polygon points="${ownPts}" fill="var(--accent)" fill-opacity="0.22" stroke="var(--accent)" stroke-width="2.2" />
      <text x="12" y="262" font-size="9.5" fill="var(--accent)" font-weight="700">■ Learner (Shrunk 6D)</text>
      <text x="160" y="262" font-size="9.5" fill="var(--ink-2)" font-weight="700">┄ Group Centroid</text>
    </svg>`;
}

function confidenceRingSvg(confidence) {
  const c = Math.max(0, Math.min(1, Number(confidence || 0)));
  const r = 46;
  const circ = 2 * Math.PI * r;
  const offset = circ * (1 - c);
  return `
    <svg viewBox="0 0 120 120" width="120" height="120" role="img" aria-label="Profile confidence ${Math.round(c * 100)}%">
      <circle cx="60" cy="60" r="${r}" fill="none" stroke="var(--paper-3)" stroke-width="10" />
      <circle cx="60" cy="60" r="${r}" fill="none" stroke="var(--accent)" stroke-width="10"
        stroke-dasharray="${circ.toFixed(1)}" stroke-dashoffset="${offset.toFixed(1)}"
        stroke-linecap="round" transform="rotate(-90 60 60)" />
      <text x="60" y="58" text-anchor="middle" font-size="20" font-weight="700" fill="var(--ink)">${Math.round(c * 100)}%</text>
      <text x="60" y="74" text-anchor="middle" font-size="9.5" fill="var(--ink-2)">Confidence</text>
    </svg>`;
}

function cumulativeChartSvg(chart) {
  if (!chart || !chart.length) {
    return '<p class="empty-state">Answer a few questions to see your accuracy over time.</p>';
  }
  const W = 540;
  const H = 150;
  const pad = 28;
  const pts = chart.map((pt, i) => {
    const x = chart.length === 1 ? W / 2 : pad + (i / (chart.length - 1)) * (W - 2 * pad);
    const y = (H - pad) - Number(pt.rate) * (H - 2 * pad);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(' ');
  return `
    <svg class="svg-panel" viewBox="0 0 ${W} ${H}" role="img" aria-label="Accuracy over your answers, now ${Math.round(Number(chart[chart.length - 1].rate) * 100)}%">
      <line x1="${pad}" y1="${H - pad}" x2="${W - pad}" y2="${H - pad}" stroke="var(--chart-grid)" />
      <line x1="${pad}" y1="${pad}" x2="${pad}" y2="${H - pad}" stroke="var(--chart-grid)" />
      <polyline fill="none" stroke="var(--accent)" stroke-width="2.4" points="${pts}" />
      <text x="4" y="${pad + 4}" font-size="10" fill="var(--ink-2)">100%</text>
      <text x="8" y="${H - pad}" font-size="10" fill="var(--ink-2)">0%</text>
    </svg>
    <p class="chart-summary">${chart.length} answers so far; accuracy started at ${Math.round(Number(chart[0].rate) * 100)}% and is now ${Math.round(Number(chart[chart.length - 1].rate) * 100)}%.</p>`;
}

/* -------------------------------------------------------------------------
 * Screens
 * ------------------------------------------------------------------------- */

/* -------------------------------------------------------------------------
 * Onboarding: one getting-to-know-you conversation
 *   1-2. typed answers  -> supervised interest classifier (TF-IDF + LogReg)
 *   3.   picture turn (likes + dwell time) -> per-learner GMM attention model
 *   then a confirmation card: "we start with these topics" (Change -> topic grid)
 * ------------------------------------------------------------------------- */

function freshChatState() {
  return {
    messages: [],        // [{text, source}] learner messages sent to the server
    log: [],             // [{role: 'tutor'|'learner', text, source?, detected?}]
    analysis: null,      // last /api/interest/analyze response
    phase: 'text',       // 'text' -> 'pictures' -> 'confirm'
    status: '',
    started: false,
  };
}

function freshBoardState() {
  return { items: [], signals: {}, hoverStart: {}, zoom: null, zoomStart: 0, loaded: false };
}

function topicTitle(id) {
  const t = appState.catalog?.topics?.find((x) => x.id === id);
  return t ? t.title : id;
}

function currentInterest() {
  // Fused (chat + pictures) profile once available, otherwise the running chat profile.
  return appState.interestProfile || appState.chat?.analysis || null;
}

function interestBarsHtml() {
  const topics = appState.catalog ? appState.catalog.topics : [];
  const cur = currentInterest();
  const suggested = new Set(cur?.suggested_topics || []);
  return topics.map((t) => {
    const v = Number(cur?.profile?.[t.id] || 0);
    return `
      <div class="interest-row ${suggested.has(t.id) ? 'is-suggested' : ''}">
        <span class="interest-name">${esc(t.title)}</span>
        <span class="interest-track"><span class="interest-fill" style="width:${Math.round(v * 100)}%"></span></span>
        <span class="interest-val">${pct(v)}</span>
      </div>`;
  }).join('');
}

function boardSignal(id) {
  const b = appState.board;
  if (!b.signals[id]) b.signals[id] = { word_id: id, liked: false, dwell_ms: 0 };
  return b.signals[id];
}

function boardSignalsList() {
  const b = appState.board;
  if (!b) return [];
  return b.items.map((it) => b.signals[it.word_id]).filter(Boolean)
    .map((x) => ({ ...x, dwell_ms: Math.round(x.dwell_ms) }));
}

function stopBoardTimers() {
  const b = appState.board;
  if (!b) return;
  const now = performance.now();
  Object.entries(b.hoverStart).forEach(([id, t0]) => { boardSignal(id).dwell_ms += now - t0; });
  b.hoverStart = {};
  if (b.zoom) { boardSignal(b.zoom).dwell_ms += now - b.zoomStart; b.zoomStart = now; }
}

async function startInterestChat() {
  const chat = appState.chat;
  if (chat.started) return;
  chat.started = true;
  try {
    const first = await apiJson('/api/interest/start');
    chat.analysis = first;
    chat.log.push({ role: 'tutor', text: first.tutor_reply });
  } catch (err) {
    showError(err.message);
  }
  renderInterestChat();
}

async function openPictureTurn() {
  const chat = appState.chat;
  chat.phase = 'pictures';
  if (!appState.board) appState.board = freshBoardState();
  if (!appState.board.loaded) {
    try {
      const res = await apiJson('/api/interest/visual-board');
      appState.board.items = res.items;
      appState.board.loaded = true;
      res.items.forEach((it) => boardSignal(it.word_id));
    } catch (err) {
      showError(err.message);
    }
  }
  renderInterestChat();
}

async function sendInterestMessage(text, source) {
  const chat = appState.chat;
  const clean = (text || '').trim();
  if (!clean || appState.busy) return;
  appState.busy = true;
  chat.messages.push({ text: clean, source });
  chat.log.push({ role: 'learner', text: clean, source });
  chat.status = 'Thinking…';
  renderInterestChat();
  let goPictures = false;
  try {
    const res = await apiJson('/api/interest/analyze', {
      method: 'POST',
      body: JSON.stringify({ messages: chat.messages }),
    });
    chat.analysis = res;
    const lastTurn = res.turns[res.turns.length - 1];
    if (lastTurn) chat.log[chat.log.length - 1].detected = lastTurn.detected;
    chat.log.push({ role: 'tutor', text: res.tutor_reply });
    goPictures = res.done;
  } catch (err) {
    chat.messages.pop();
    chat.log.pop();
    showError(err.message);
  } finally {
    chat.status = '';
    appState.busy = false;
  }
  if (goPictures) await openPictureTurn();
  else renderInterestChat();
}

async function finishPictures(skipped) {
  const chat = appState.chat;
  stopBoardTimers();
  if (skipped && appState.board) {
    Object.values(appState.board.signals).forEach((s) => { s.liked = false; s.dwell_ms = 0; });
  }
  appState.board.zoom = null;
  const liked = boardSignalsList().filter((s) => s.liked).length;
  chat.log.push({ role: 'learner', text: skipped ? 'Skipped the pictures' : `Liked ${liked} picture${liked === 1 ? '' : 's'}`, source: 'pictures' });
  try {
    const res = await apiJson('/api/interest/profile', {
      method: 'POST',
      body: JSON.stringify({ messages: chat.messages, visual_signals: boardSignalsList() }),
    });
    appState.interestProfile = res;
    if (res.suggested_topics.length) appState.selectedTopics = new Set(res.suggested_topics);
    chat.log.push({
      role: 'tutor',
      text: res.suggested_topics.length
        ? `Thanks! From what you told me${res.modalities.includes('visual') ? ' and the pictures you liked' : ''}, I think you will enjoy: ${res.suggested_topics.map(topicTitle).join(', ')}. Shall we start with these?`
        : 'Thanks! I could not spot a clear favourite yet, so please pick the topics you would like to start with.',
    });
  } catch (err) {
    showError(err.message);
  }
  chat.phase = 'confirm';
  renderInterestChat();
}

async function createLearner(name) {
  if (appState.busy) return;
  appState.busy = true;
  try {
    const payload = await apiJson('/api/learners', {
      method: 'POST',
      body: JSON.stringify({
        name: name || 'Learner',
        topics: Array.from(appState.selectedTopics),
        interest_chat: appState.chat?.messages || [],
        visual_signals: boardSignalsList(),
      }),
    });
    localStorage.setItem(STORAGE_KEY, payload.learner.id);
    appState.data = payload;
    appState.view = 'tutor';
    renderTutor();
  } catch (err) {
    showError(err.message);
  } finally {
    appState.busy = false;
  }
}

function pictureTurnHtml() {
  const b = appState.board;
  if (!b || !b.loaded) return '<p class="hint">Loading pictures…</p>';
  const liked = b.items.filter((it) => b.signals[it.word_id]?.liked).length;
  const cards = b.items.map((it) => {
    const sig = b.signals[it.word_id] || {};
    return `
      <div class="board-card ${sig.liked ? 'liked' : ''}" data-word-id="${esc(it.word_id)}">
        <button type="button" class="board-image" data-zoom="${esc(it.word_id)}" aria-label="Look closer at ${esc(it.caption)}">
          <img src="${esc(it.image)}" alt="${esc(it.caption)}">
        </button>
        <div class="board-foot">
          <span>${esc(it.caption)}${sig.liked ? ' <span class="liked-label">Liked</span>' : ''}</span>
          <button type="button" class="like-button" data-like="${esc(it.word_id)}" aria-pressed="${sig.liked ? 'true' : 'false'}"
            aria-label="Like ${esc(it.caption)}">${icon(sig.liked ? 'heartFill' : 'heart')}</button>
        </div>
      </div>`;
  }).join('');
  return `
    <div class="chat-pictures">
      <div class="board-grid">${cards}</div>
      <div class="action-row">
        <button type="button" class="primary-button" id="board-continue">Done${liked ? ` (${liked} liked)` : ''}</button>
        <button type="button" class="link-button" id="board-skip">Skip pictures</button>
      </div>
    </div>`;
}

function confirmCardHtml() {
  const sel = Array.from(appState.selectedTopics);
  const hasSuggestion = Boolean(appState.interestProfile?.suggested_topics?.length);
  return `
    <div class="confirm-card">
      <div class="name-row">
        <label for="confirm-name">Your name:</label>
        <input id="confirm-name" type="text" maxlength="40" placeholder="e.g. Alex" value="${esc(appState.learnerName)}">
      </div>
      ${hasSuggestion ? `
        <p><strong>We will start with:</strong></p>
        <div class="topic-tags">${sel.map((t) => `<span>${esc(topicTitle(t))}</span>`).join('')}</div>
        <div class="action-row">
          <button type="button" class="primary-button" id="confirm-start">Start with these topics</button>
          <button type="button" class="secondary-button" id="confirm-change">Change topics</button>
        </div>` : `
        <div class="action-row">
          <button type="button" class="primary-button" id="confirm-change">Choose my topics</button>
        </div>`}
    </div>`;
}

function renderInterestChat() {
  setSidebarStep('topics', []);
  syncNavButtons();
  const chat = appState.chat;
  const b = appState.board;
  const screen = document.getElementById('screen');
  const analysis = chat.analysis;
  const totalTurns = (analysis ? analysis.total_questions : 2) + 1;
  const turnNo = chat.phase === 'text' ? Math.min((analysis?.question_index || 0) + 1, totalTurns - 1) : totalTurns;

  const logHtml = chat.log.map((m) => {
    if (m.role === 'tutor') {
      return `<div class="chat-msg tutor"><span class="chat-avatar" aria-hidden="true">L</span><p>${esc(m.text)}</p></div>`;
    }
    const tags = (m.detected || []).map((d) => `<span class="soft-pill">${esc(topicTitle(d))}</span>`).join('');
    return `
      <div class="chat-msg learner">
        <p>${esc(m.text)}</p>
        ${m.detected ? `<div class="chat-tags">${tags || '<small>no clear topic</small>'}</div>` : ''}
      </div>`;
  }).join('');

  let bottom = '';
  if (chat.phase === 'text') {
    bottom = `
      <form class="chat-input-row" id="chat-form">
        <input id="chat-input" type="text" maxlength="400" autocomplete="off" placeholder="Type your answer…" aria-label="Your answer">
        <button type="submit" class="primary-button">Send</button>
      </form>`;
  } else if (chat.phase === 'pictures') {
    bottom = pictureTurnHtml();
  } else {
    bottom = confirmCardHtml();
  }

  const zoomItem = b?.zoom ? b.items.find((it) => it.word_id === b.zoom) : null;
  screen.innerHTML = `
    <p class="eyebrow">Step 1 · Getting to know you</p>
    <h1>Let's get to know each other</h1>
    <p class="lead">
      Two short questions in English and a few pictures. From your answers we pick the Spanish topics you start with.
      <span class="research-only">A supervised <code>TF-IDF + MiniLM + Logistic Regression</code> model reads the answers; a per-learner
      <code>Gaussian Mixture</code> reads how long each picture is looked at.</span>
    </p>
    <div class="chat-layout">
      <section class="panel chat-panel" aria-label="Getting to know you">
        <div class="chat-log" id="chat-log" aria-live="polite" aria-relevant="additions">${logHtml}</div>
        ${chat.status ? `<p class="hint">${esc(chat.status)}</p>` : ''}
        ${bottom}
        ${chat.phase !== 'confirm' ? `
          <p class="hint">Step ${turnNo} of ${totalTurns} ·
            <button type="button" class="link-button" id="chat-skip">I'd rather choose topics myself</button></p>` : ''}
      </section>
      <aside class="panel interest-panel" aria-label="Your interest profile">
        <h2 class="section-heading">Your interest profile</h2>
        <p class="small-copy">Combined from your answers${appState.interestProfile?.modalities?.includes('visual') ? ' and the pictures you liked' : ''}. Topics at 40% or more are suggested.</p>
        <div class="interest-bars">${interestBarsHtml()}</div>
      </aside>
    </div>
    ${zoomItem ? `
      <div class="board-zoom" role="dialog" aria-modal="true" aria-label="${esc(zoomItem.caption)}">
        <div class="board-zoom-card">
          <img src="${esc(zoomItem.image)}" alt="${esc(zoomItem.caption)}">
          <p>${esc(zoomItem.caption)}</p>
          <div class="action-row">
            <button type="button" class="primary-button" data-like="${esc(zoomItem.word_id)}" aria-pressed="${b.signals[zoomItem.word_id]?.liked ? 'true' : 'false'}">${icon(b.signals[zoomItem.word_id]?.liked ? 'heartFill' : 'heart')} ${b.signals[zoomItem.word_id]?.liked ? 'Liked' : 'Like'}</button>
            <button type="button" class="secondary-button" id="zoom-close">Close</button>
          </div>
        </div>
      </div>` : ''}`;

  if (zoomItem) {
    focusFirst(['.board-zoom [data-like]']);
    const closeZoom = () => {
      stopBoardTimers();
      const back = b.zoom;
      b.zoom = null;
      renderInterestChat();
      document.querySelector(`[data-zoom="${CSS.escape(back)}"]`)?.focus();
    };
    document.querySelector('.board-zoom').addEventListener('keydown', (e) => {
      if (e.key === 'Escape') { e.preventDefault(); closeZoom(); return; }
      if (e.key === 'Tab') {  // keep focus inside the dialog
        const f = [...document.querySelectorAll('.board-zoom button')];
        const i = f.indexOf(document.activeElement);
        if (e.shiftKey && i <= 0) { e.preventDefault(); f[f.length - 1].focus(); }
        else if (!e.shiftKey && i === f.length - 1) { e.preventDefault(); f[0].focus(); }
      }
    });
    document.getElementById('zoom-close').addEventListener('click', closeZoom);
  }

  document.getElementById('chat-skip')?.addEventListener('click', () => {
    stopBoardTimers();
    appState.view = 'onboarding';
    renderOnboarding();
  });

  if (chat.phase === 'text') wireChatInput(chat);
  if (chat.phase === 'pictures') wirePictureTurn(b);
  // after a phase change the old control is gone: keep keyboard focus inside the conversation
  if (!zoomItem && (!document.activeElement || document.activeElement === document.body)) {
    if (chat.phase === 'pictures') focusFirst(['.board-card .board-image']);
    if (chat.phase === 'confirm') focusFirst(['#confirm-name']);
  }
  if (chat.phase === 'confirm') {
    document.getElementById('confirm-name')?.addEventListener('input', (e) => { appState.learnerName = e.target.value; });
    document.getElementById('confirm-start')?.addEventListener('click', () => createLearner(document.getElementById('confirm-name').value));
    document.getElementById('confirm-change')?.addEventListener('click', () => {
      appState.view = 'onboarding';
      renderOnboarding();
    });
  }
}

function wirePictureTurn(b) {
  document.querySelectorAll('.board-card').forEach((card) => {
    const id = card.getAttribute('data-word-id');
    const start = () => { if (!b.hoverStart[id]) b.hoverStart[id] = performance.now(); };
    const end = () => {
      if (b.hoverStart[id]) { boardSignal(id).dwell_ms += performance.now() - b.hoverStart[id]; delete b.hoverStart[id]; }
    };
    card.addEventListener('mouseenter', start);
    card.addEventListener('mouseleave', end);
    card.addEventListener('focusin', start);
    card.addEventListener('focusout', end);
  });
  document.querySelectorAll('[data-like]').forEach((btn) => {
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      stopBoardTimers();
      const id = btn.getAttribute('data-like');
      const inZoom = Boolean(btn.closest('.board-zoom'));
      const sig = boardSignal(id);
      sig.liked = !sig.liked;
      renderInterestChat();
      announce(sig.liked ? 'Liked' : 'Like removed');
      if (!inZoom) document.querySelector(`.board-card [data-like="${CSS.escape(id)}"]`)?.focus();
    });
  });
  document.querySelectorAll('[data-zoom]').forEach((btn) => {
    btn.addEventListener('click', () => {
      stopBoardTimers();
      b.zoom = btn.getAttribute('data-zoom');
      b.zoomStart = performance.now();
      renderInterestChat();
    });
  });
  document.getElementById('board-continue')?.addEventListener('click', () => finishPictures(false));
  document.getElementById('board-skip')?.addEventListener('click', () => finishPictures(true));
}

function wireChatInput(chat) {
  document.getElementById('chat-form')?.addEventListener('submit', (e) => {
    e.preventDefault();
    sendInterestMessage(document.getElementById('chat-input').value, 'text');
  });
  const input = document.getElementById('chat-input');
  if (input && !appState.busy) input.focus();

}

function openNewLearnerFlow() {
  appState.chat = freshChatState();
  appState.board = null;
  appState.interestProfile = null;
  appState.view = 'chat';
  renderInterestChat();
  startInterestChat();
}

function renderOnboarding() {
  setSidebarStep('topics', []);
  syncNavButtons();
  const screen = document.getElementById('screen');
  const topics = appState.catalog ? appState.catalog.topics : [];

  const topicCards = topics.map((t) => {
    const isSelected = appState.selectedTopics.has(t.id);
    const previewWord = TOPIC_PREVIEW_WORD[t.id] || 'gato';
    return `
      <button type="button" class="topic-card" data-topic-id="${esc(t.id)}" aria-pressed="${isSelected ? 'true' : 'false'}">
        <span class="topic-check" aria-hidden="true">✓ Selected</span>
        <span class="topic-art"><img src="/static/visual_es/${esc(previewWord)}.svg" alt=""></span>
        <span class="topic-copy">
          <strong>${esc(t.title)}</strong>
          <small>${esc(t.description)}</small>
        </span>
      </button>`;
  }).join('');

  const resumeHtml = appState.learners.length ? `
    <div class="resume-box">
      <label for="resume-select">Continue as:</label>
      <select id="resume-select">
        ${appState.learners.map((l) => `<option value="${esc(l.id)}">${esc(l.name)} (${l.answers} answers)</option>`).join('')}
      </select>
      <button type="button" class="secondary-button" id="resume-btn">Continue</button>
    </div>` : '';

  const fused = appState.interestProfile;
  const suggestedFromChat = fused?.suggested_topics || [];
  const usedModalities = (fused?.modalities || []).map((m) => (m === 'visual' ? 'the pictures you liked' : 'our chat')).join(' and ');
  const chatBanner = fused?.modalities?.length ? `
    <div class="hint-banner chat-banner">
      <span>${suggestedFromChat.length
        ? `Suggested from ${esc(usedModalities)}: <strong>${suggestedFromChat.map((t) => esc(topicTitle(t))).join(', ')}</strong>. They are pre-selected; change anything you like.`
        : 'I could not spot a clear favourite yet, so please pick the topics you like.'}</span>
      <button type="button" class="link-button" id="back-to-chat">Back to chat</button>
    </div>` : `
    <div class="hint-banner chat-banner">
      <span>Not sure what to pick?</span> <button type="button" class="link-button" id="back-to-chat">Chat with the tutor first</button>
    </div>`;

  screen.innerHTML = `
    <p class="eyebrow">Step 1 · Your topics</p>
    <h1>Choose your Spanish topics</h1>
    ${chatBanner}
    <p class="lead">
      A short check of 12 words first, then practice rounds of six questions that adapt to you:
      writing, listening, speaking and pictures.
      <span class="research-only">Recall: monotonic <code>HistGBDT</code> + <code>DKT</code>, <code>Extended HLR</code> tail; profile: 6D <code>K-Means + GMM</code>;
      speech: <code>faster-whisper + MFCC-DTW</code>; picture distractors: CV k-NN.</span>
    </p>
    <div class="panel">
      <div class="name-row">
        <label for="learner-name">Learner name:</label>
        <input id="learner-name" type="text" maxlength="40" placeholder="e.g. Alex" value="${esc(appState.learnerName)}">
      </div>
      <div class="topic-actions">
        <strong id="topic-count">Pick 1 to 6 topics · ${appState.selectedTopics.size} selected</strong>
        <button type="button" class="secondary-button" id="select-all-topics">Select all 6 (100 words)</button>
      </div>
      <div class="topic-grid" role="group" aria-labelledby="topic-count">${topicCards}</div>
      <div class="action-row">
        <button type="button" class="primary-button" id="start-btn">Start the 12-word check</button>
        <p class="hint">Everything runs on this computer.<span class="research-only"> Blind Duolingo TEST evaluated once &amp; frozen.</span></p>
      </div>
      ${resumeHtml}
    </div>`;

  document.getElementById('learner-name').addEventListener('input', (e) => {
    appState.learnerName = e.target.value;
  });

  document.querySelectorAll('.topic-card').forEach((btn) => {
    btn.addEventListener('click', () => {
      const id = btn.getAttribute('data-topic-id');
      if (appState.selectedTopics.has(id)) {
        if (appState.selectedTopics.size > 1) appState.selectedTopics.delete(id);
        else announce('At least one topic is needed');
      } else {
        appState.selectedTopics.add(id);
      }
      renderOnboarding();
      document.querySelector(`.topic-card[data-topic-id="${CSS.escape(id)}"]`)?.focus();
    });
  });

  document.getElementById('select-all-topics').addEventListener('click', () => {
    appState.selectedTopics = new Set(topics.map((t) => t.id));
    renderOnboarding();
  });

  document.getElementById('start-btn').addEventListener('click', () => {
    createLearner(document.getElementById('learner-name').value);
  });

  document.getElementById('back-to-chat')?.addEventListener('click', () => {
    if (appState.chat?.started) {
      appState.view = 'chat';
      renderInterestChat();
    } else {
      openNewLearnerFlow();
    }
  });

  if (!document.activeElement || document.activeElement === document.body) focusFirst(['#screen h1']);

  const resumeBtn = document.getElementById('resume-btn');
  if (resumeBtn) {
    resumeBtn.addEventListener('click', async () => {
      const id = document.getElementById('resume-select').value;
      if (!id) return;
      try {
        const payload = await apiJson(`/api/learners/${encodeURIComponent(id)}`);
        localStorage.setItem(STORAGE_KEY, id);
        appState.data = payload;
        appState.view = 'tutor';
        renderTutor();
      } catch (err) {
        showError(err.message);
      }
    });
  }
}

function renderSidebarPanel(data) {
  const sess = data.session;
  const prof = data.progress.profile;
  const modes = data.progress.modes;

  let slotHtml = '';
  if (sess.round_plan && sess.round_plan.slots) {
    const items = sess.round_plan.slots.map((s) => {
      const m = MODE_META[s.format] || { short: s.format };
      const mark = s.state === 'done' ? '✓' : (s.state === 'now' ? '▸' : '·');
      const stateTxt = s.state === 'done' ? 'done' : (s.state === 'now' ? 'now' : 'coming up');
      return `
        <li class="slot-pill ${esc(s.state)}"${s.state === 'now' ? ' aria-current="step"' : ''}>
          <span><span aria-hidden="true">${mark}</span> ${s.position}. ${esc(m.short)}<span class="sr-only">, ${stateTxt}</span></span>
          <span>${s.category === 'new' ? 'new word' : 'review'}</span>
        </li>`;
    }).join('');
    slotHtml = `
      <div class="panel">
        <h2>This round</h2>
        ${sess.round_plan.new_paused ? `<p class="small-copy">Review only: ${esc(sess.round_plan.new_paused)}.</p>` : ''}
        <p class="small-copy research-only">${sess.round_plan.text}W · ${sess.round_plan.listen}L · ${sess.round_plan.speak}S · ${sess.round_plan.visual}V | ${sess.round_plan.review}R / ${sess.round_plan.new}N</p>
        <ol class="slot-list">${items}</ol>
      </div>`;
  }

  const modeBars = [
    ['Write', modes.text],
    ['Listen', modes.listen],
    ['Speak', modes.speak],
    ['Visual', modes.visual],
  ].map(([lbl, st]) => {
    const r = st && st.rate !== null && st.rate !== undefined ? Math.round(st.rate * 100) : 0;
    const sub = st && st.count ? `${st.correct} of ${st.count} right` : 'not tried yet';
    return `
      <div class="mode-stat">
        <div><span>${lbl}</span><span>${sub}</span></div>
        <div class="mini-bar" aria-hidden="true"><i style="width:${r}%"></i></div>
      </div>`;
  }).join('');

  return `
    <aside class="tracking">
      ${slotHtml}
      <div class="panel">
        <h2>Your skills</h2>
        <div class="research-only">
          <div class="profile-label">G${prof.group.number} · ${esc(prof.group.title)}</div>
          <p class="small-copy">Provisional group · confidence <strong>${pct(prof.confidence)}</strong> · adaptive hint only</p>
        </div>
        ${modeBars}
      </div>
      <div class="panel">
        <h2>Your topics</h2>
        <div class="topic-tags">${data.learner.topics.map((t) => `<span>${esc(topicTitle(t))}</span>`).join('')}</div>
        ${data.mastery ? `<p class="small-copy">Words: ${data.mastery.counts.mastered} mastered · ${data.mastery.counts.learning} learning · ${data.mastery.counts.due} due · ${data.mastery.counts.new} new</p>` : ''}
        ${data.learner.interest ? `
          <h3 style="margin-top:16px">What you enjoy</h3>
          <p class="small-copy">From ${esc((data.learner.interest.modalities || []).map((m) => ({ text_voice: 'chat', visual: 'pictures', in_practice: 'your answers' }[m] || m)).join(' + '))}. Your favourite topics come up a little more often.</p>
          <div class="interest-bars">${data.learner.topics.map((t) => {
            const v = Number(data.learner.interest.profile?.[t] || 0);
            return `<div class="interest-row"><span class="interest-name">${esc(topicTitle(t))}</span><span class="interest-track"><span class="interest-fill" style="width:${Math.round(v * 100)}%"></span></span><span class="interest-val">${pct(v)}</span></div>`;
          }).join('')}</div>` : ''}
      </div>
    </aside>`;
}

function renderIntroCard(data) {
  const intro = data.intro_card;
  const sess = data.session;
  const nowSlot = (sess.round_plan?.slots || []).find((x) => x.state === 'now');
  const nextMode = nowSlot ? (MODE_META[nowSlot.format]?.short || '') : '';
  const sp = String(intro.spanish || '').split(' ');
  const article = sp.length > 1 && ['el', 'la', 'los', 'las'].includes(sp[0]) ? sp[0] : '';
  const bare = article ? sp.slice(1).join(' ') : intro.spanish;
  return `
    <div class="panel question-card">
      <div class="badge-row">
        <span class="badge new">${intro.relearn ? 'Let\'s look again' : (intro.study ? `New word ${intro.study_index} of ${intro.study_total}` : 'New word')}</span>
        <span class="badge">${esc(intro.topic)}</span>
      </div>
      <h2 class="screen-title">${intro.relearn ? 'You missed this word a few times, so here it is again' : 'Learn a new word'}</h2>
      <p class="topic-line">${intro.study
        ? `Take your time with it. You will be asked about it later in this round (question ${intro.test_position}), without a hint.`
        : (nextMode ? `Then a ${esc(nextMode.toLowerCase())} question about it.` : 'Then a question about it.')}</p>
      <div class="intro-grid">
        <div class="intro-visual"><img src="${esc(intro.image)}" alt="${esc(intro.english)}"></div>
        <div>
          ${entryHtml(article, bare, intro.english)}
          <button type="button" class="play-button" id="intro-play-btn">${icon('speaker')} Play the word</button>
          <div class="example-sentence">
            <strong lang="es">${esc(intro.example_es)}</strong><br>
            <small>${esc(intro.example_en)}</small>
            ${intro.example_topic ? `<small class="example-tag">Example set in ${esc(topicTitle(intro.example_topic))}, one of your interests</small>` : ''}
          </div>
          ${wordLinksHtml(intro.links, 'Related words:')}
        </div>
      </div>
      <div class="action-row"><button type="button" class="primary-button" id="intro-continue-btn">${intro.study ? (intro.study_index < intro.study_total ? 'Next new word' : 'Start the questions') : 'Continue to the question'}</button></div>
    </div>`;
}

const LINK_LABEL = { spelling: 'looks like', meaning: 'close in meaning', picture: 'similar picture' };

function wordLinksHtml(links, title) {
  if (!links || !links.length) return '';
  const items = links.map((l) => `<li><span class="link-kind">${esc(LINK_LABEL[l.kind] || l.kind)}</span> <strong lang="es">${esc(l.spanish)}</strong> <small>${esc(l.english)}</small></li>`).join('');
  return `<div class="word-links"><p>${esc(title)}</p><ul>${items}</ul></div>`;
}

function renderPredictionBox(q) {
  if (!q.prediction) {
    return '';
  }
  const p = q.prediction;
  const tr = p.das3h_trace || {};
  const ut = p.utility || {};
  const cog = p.cognitive_load || {};
  const com = p.committee || {};
  const coe = p.co_error_rule || null;
  const ling = p.linguistic_prior || {};
  const prevLbl = p.prev_outcome === null || p.prev_outcome === undefined
    ? 'New to you'
    : (p.prev_outcome === 1 ? 'Previous attempt: Correct' : 'Previous attempt: Missed');

  return `
    <div class="prediction-card research-only" aria-label="Why this word (researcher view)">
      <div class="prediction-heading">
        <div>
          <p class="eyebrow">Recall forecast · HGB + DKT committee + extended HLR</p>
          <p class="small-copy" style="margin:0">${esc(p.reason)}</p>
        </div>
        <strong>${pct(p.p_correct)}</strong>
      </div>
      ${learningZoneGaugeSvg(p.p_correct)}
      <div class="meta-chips">
        <span class="meta-chip">Interval Δt: ${esc(p.dt_label)}</span>
        ${p.hlr_tail_extrapolated ? '<span class="meta-chip">Long-gap decay (&gt;28 days, beyond training data)</span>' : ''}
        ${p.prediction_scope === 'transfer_proxy' ? `<span class="meta-chip">${esc(p.prediction_scope_label || 'Transfer Proxy')}</span>` : ''}
        ${com.epistemic_std !== undefined ? `<span class="meta-chip">Model disagreement σ=${Number(com.epistemic_std || 0).toFixed(3)} (shown only)</span>` : ''}
        <span class="meta-chip">${esc(prevLbl)}</span>
        <span class="meta-chip">Utility U=${Number(ut.total || 0).toFixed(3)}</span>
        ${Math.abs(Number(ut.interest_bonus || 0)) >= 0.005 ? `<span class="meta-chip">Interest ${Number(ut.interest_bonus) >= 0 ? '+' : ''}${Number(ut.interest_bonus).toFixed(2)}</span>` : ''}
      </div>
      ${coe ? `<div class="hint-banner" style="margin:10px 0 0"><strong>Apriori Co-Error Link:</strong> ${esc(coe.text)}</div>` : ''}
      <details class="prediction-details">
        <summary>Committee, DAS3H windows &amp; utility breakdown</summary>
        <div class="trace-cols">
          <dl>
            <dt>Reference / Ling Prior</dt><dd>${pct(p.ref_difficulty)} / ${pct(ling.predicted_cold_start_acc)}</dd>
            <dt>Committee (HGB/DKT/MLP/RF/HLR)</dt><dd>${pct(com.p_hist_gbdt)} · ${pct(com.p_dkt)} · ${pct(com.p_mlp)} · ${pct(com.p_rf)} · ${pct(com.p_hlr)}</dd>
            <dt>Learning Zone / Repair / Urgency</dt><dd>${Number(ut.learning_zone || 0).toFixed(2)} / ${Number(ut.repair_need || 0).toFixed(2)} / ${Number(ut.urgency_bonus || 0).toFixed(2)}</dd>
            <dt>Interest (topic / liked picture / look-alike)</dt><dd>${Number(ut.interest_detail?.topic || 0).toFixed(2)} / +${Number(ut.interest_detail?.favourite || 0).toFixed(2)} / +${Number(ut.interest_detail?.neighbour || 0).toFixed(2)}</dd>
            <dt>Mode focus (this word's weak mode +, strong mode −)</dt><dd>${Number(ut.mode_need || 0) >= 0 ? '+' : ''}${Number(ut.mode_need || 0).toFixed(2)}</dd>
            <dt>Visual queue / Hint re-check / Mix-up / Co-Err</dt><dd>+${Number(ut.visual_bonus || 0).toFixed(2)} / +${Number(ut.assisted_followup_bonus || 0).toFixed(2)} / +${Number(ut.confusion_bonus || 0).toFixed(2)} / +${Number(ut.co_error_bonus || 0).toFixed(2)}</dd>
          </dl>
          <dl>
            <dt>Window 1h (wins/att)</dt><dd>${(tr.w1h || [0, 0]).join('/')}</dd>
            <dt>Window 1d (wins/att)</dt><dd>${(tr.w1d || [0, 0]).join('/')}</dd>
            <dt>Window 7d (wins/att)</dt><dd>${(tr.w7d || [0, 0]).join('/')}</dd>
            <dt>All-time / Mode</dt><dd>${(tr.wall || [0, 0]).join('/')} · ${(tr.wfall || [0, 0]).join('/')}</dd>
          </dl>
        </div>
      </details>
    </div>`;
}

function renderTimeWarpBar(data) {
  if (data.session.kind !== 'practice') return '';
  const off = Number(data.learner.demo_time_offset_days || 0);
  const sandboxed = Boolean(data.learner.demo_sandbox_active || off > 0);
  const offsetLabel = sandboxed ? `+${off.toFixed(2)}d sandbox — real learner untouched` : 'Real-time clock';
  const isNewWord = data.question?.category === 'new';
  return `
    <div class="time-warp-bar research-only">
      <strong>${sandboxed ? 'Demo Sandbox Active' : 'Demo Time Simulation'} (${esc(offsetLabel)}):</strong>
      <button type="button" class="warp-btn" data-days="0.0416667">+1h</button>
      <button type="button" class="warp-btn" data-days="1">+1d</button>
      <button type="button" class="warp-btn" data-days="7">+7d</button>
      <button type="button" class="warp-btn" data-days="14">+14d</button>
      <button type="button" class="warp-btn" data-days="30">+30d</button>
      <button type="button" class="warp-btn" data-days="90">+90d</button>
      ${sandboxed ? '<button type="button" class="warp-btn" id="warp-reset-btn">Exit Demo &amp; Reset</button>' : ''}
      ${isNewWord ? '<small class="small-copy" style="width:100%;margin:2px 0 0">New unseen word (first encounter): time simulation only affects words seen before.</small>' : ''}
    </div>`;
}

function renderHintAndSupportControls(q, noHints = false) {
  // The starting test measures the unassisted level, so it has no hint button (the server refuses it too).
  if (noHints) {
    return `
    <div class="support-actions">
      <button type="button" class="secondary-button" id="dont-know-btn">I don't know</button>
    </div>`;
  }
  const hint = q.hint || { level: 0, max_level: 2, items: [] };
  const items = hint.items || [];
  const maxed = hint.level >= hint.max_level;
  const hintBoxHtml = items.length ? `
    <div class="hint-box">
      <strong>Hints</strong>
      <ul>${items.map((it) => `<li><span class="hint-tag">${esc(it.label)}:</span> ${esc(it.text)}</li>`).join('')}</ul>
      <small class="small-copy" style="display:block;margin-top:4px">${q.mode === 'speak'
        ? 'A pronunciation tip only, so a pass still counts as your own.'
        : 'An answer with a hint counts as neither right nor wrong. You will see this word again without help.'}</small>
    </div>` : '';

  return `
    ${hintBoxHtml}
    <div class="support-actions">
      <button type="button" class="secondary-button" id="hint-btn" ${maxed ? 'disabled' : ''}>
        ${icon('bulb')} ${maxed ? 'No hints left' : `Get a hint (${hint.max_level - hint.level} left)`}
      </button>
      <button type="button" class="secondary-button" id="dont-know-btn">I don't know</button>
    </div>`;
}

function renderQuestionCard(data) {
  const q = data.question;
  const meta = MODE_META[q.mode] || { label: q.mode, cls: '' };
  const hasVisualPriority = q.prediction && Number(q.prediction.utility?.visual_bonus || 0) > 0;
  const simOffset = Number(data.learner.demo_time_offset_days || 0);

  let interactionHtml = '';
  if (q.mode === 'reverse_translate') {
    interactionHtml = `
      <h2 class="screen-title">Write it in Spanish</h2>
      <p class="topic-line">${esc(q.topic)}</p>
      <div class="word-cue">${esc(q.prompt)}</div>
      <form class="answer-form" id="answer-form">
        <div class="accent-bar" role="group" aria-label="Insert a Spanish letter">${SPANISH_ACCENTS.map((ch) => `<button type="button" class="accent-key" data-ch="${esc(ch)}" aria-label="Insert ${esc(ch)}">${esc(ch)}</button>`).join('')}</div>
        <label class="answer-label" for="answer-input">Your answer in Spanish</label>
        <input id="answer-input" class="answer-input" type="text" autocomplete="off" spellcheck="false" lang="es">
        <button type="submit" class="primary-button">Check</button>
      </form>`;
  } else if (q.mode === 'listen') {
    interactionHtml = `
      <h2 class="screen-title">Listen and write what you hear</h2>
      <p class="topic-line">${esc(q.topic)}</p>
      <div class="audio-area">
        <button type="button" class="play-button" id="play-q-audio">${icon('speaker')} Play the word</button>
        <span class="audio-note">Play it as often as you like.</span>
      </div>
      <form class="answer-form" id="answer-form">
        <div class="accent-bar" role="group" aria-label="Insert a Spanish letter">${SPANISH_ACCENTS.map((ch) => `<button type="button" class="accent-key" data-ch="${esc(ch)}" aria-label="Insert ${esc(ch)}">${esc(ch)}</button>`).join('')}</div>
        <label class="answer-label" for="answer-input">The Spanish word you heard</label>
        <input id="answer-input" class="answer-input" type="text" autocomplete="off" spellcheck="false" lang="es">
        <button type="submit" class="primary-button">Check</button>
      </form>`;
  } else if (q.mode === 'speak') {
    const st = q.speak_target || {};
    const sp = q.speak_state || { tries: 0, can_skip: false, last_pronunciation: null };
    let retryBanner = '';
    if (sp.last_pronunciation) {
      const lp = sp.last_pronunciation;
      retryBanner = `
        <div class="speak-retry-banner">
          <strong>Try ${sp.tries} was not clear enough yet</strong>
          <p style="margin:6px 0">${esc(lp.feedback)} · We heard: <span lang="es">“${esc(lp.transcript || '—')}”</span><span class="research-only"> (${pct(lp.pronunciation_score)} combined · Whisper ${pct(lp.transcript_score)} · DTW ${pct(lp.acoustic_score)})</span></p>
          <p class="small-copy" style="margin:0">Play the word again and have another go${sp.can_skip ? ', or move on.' : '.'}</p>
          ${sp.can_skip ? `<button type="button" class="secondary-button" id="speak-skip-btn" style="margin-top:10px">Move on</button>` : ''}
        </div>`;
    }
    interactionHtml = `
      <h2 class="screen-title">Say it out loud</h2>
      <p class="topic-line">${esc(q.topic)}<span class="research-only"> · scored offline by faster-whisper (es) + MFCC-DTW</span></p>
      <div class="speak-card">
        ${entryHtml(st.article, st.spanish, st.english)}
        <div class="mic-controls">
          <button type="button" class="play-button" id="play-q-audio">${icon('speaker')} Play the word</button>
          <button type="button" class="record-btn" id="mic-record-btn">${icon('mic')} Start recording</button>
          <button type="button" class="secondary-button" id="mic-stop-btn" hidden>${icon('stop')} Stop and check</button>
        </div>
        <div class="speak-status" id="mic-status" aria-live="polite">Press “Start recording”, say the word, then press stop.</div>
      </div>
      ${retryBanner}
      <details class="fallback-box">
        <summary>No microphone, or can't speak right now? Type it instead</summary>
        <form class="answer-form" id="answer-form">
          <label class="answer-label" for="answer-input">Type the word (this is not counted as speaking)</label>
          <input id="answer-input" class="answer-input" type="text" autocomplete="off" spellcheck="false" lang="es">
          <button type="submit" class="secondary-button" style="margin-top:10px;width:100%">Check spelling</button>
        </form>
      </details>`;
  } else if (q.mode === 'visual') {
    const opts = q.visual_options || [];
    interactionHtml = `
      <h2 class="screen-title">Pick the matching picture</h2>
      <p class="topic-line">${esc(q.topic)}<span class="research-only"> · hard-negative distractors from 359-D CV cosine k-NN</span></p>
      <div class="word-cue" lang="es">${esc(q.prompt)}</div>
      <div style="text-align:center;margin:0 0 var(--s3)">
        <button type="button" class="play-button" id="play-q-audio">${icon('speaker')} Play the word</button>
      </div>
      <div class="visual-grid-4" role="group" aria-label="Pictures">
        ${opts.map((o, i) => `
          <button type="button" class="visual-choice-btn${o.eliminated ? ' eliminated' : ''}" data-opt-key="${esc(o.option_key)}" ${o.eliminated ? 'disabled' : ''}
            aria-label="Picture ${i + 1}: ${esc(o.label || 'picture')}${o.eliminated ? ', ruled out by a hint' : ''}">
            <img src="${esc(o.image)}" alt="">
            <small>${o.eliminated ? 'Ruled out' : `Picture ${i + 1}`}</small>
          </button>`).join('')}
      </div>`;
  }

  return `
    ${renderTimeWarpBar(data)}
    <div class="panel question-card">
      <div class="badge-row">
        <span class="badge">${esc(meta.label)}</span>
        <span class="badge ${q.category === 'new' ? 'new' : ''}">${q.category === 'new' ? 'New word' : 'Review'}</span>
        ${hasVisualPriority ? '<span class="badge research-only">Visual queue · +0.35 priority</span>' : ''}
        ${simOffset > 0 ? '<span class="badge sim">Simulated clock</span>' : ''}
      </div>
      ${interactionHtml}
      ${renderHintAndSupportControls(q, data.session.kind === 'diagnostic')}
      ${renderPredictionBox(q)}
    </div>`;
}

function renderFeedbackCard(data) {
  const f = data.feedback;
  const ok = Number(f.correct) === 1;
  const retriedPass = Boolean(f.passed_on_retry);
  const assistedPass = Boolean(f.assisted_correct);
  const typedFallback = f.outcome_kind === 'speak_typed_fallback';
  const skipped = f.outcome_kind === 'dont_know' || f.outcome_kind === 'speak_skipped';
  const symbolCls = ok ? '' : ((retriedPass || assistedPass || typedFallback) ? 'assisted' : 'incorrect');
  const symbolChar = (ok || retriedPass || assistedPass) ? '✓' : (typedFallback ? '✎' : '✕');
  let titleText = ok ? 'Correct!' : 'Not quite';
  let statusNoteHtml = '';
  if (retriedPass) {
    titleText = `Got it on try ${f.speak_tries || 2}!`;
    statusNoteHtml = '<div class="hint-banner">Well done for sticking with it. Because it took more than one try, this word will come back for practice.</div>';
  } else if (assistedPass) {
    titleText = 'Correct (with hint)';
    statusNoteHtml = '<div class="hint-banner">Answers with a hint count as neither right nor wrong. You will see this word again without help.</div>';
  } else if (typedFallback) {
    titleText = f.typed_fallback_matched ? 'Spelling is right' : 'Spelling is not quite right';
    statusNoteHtml = `<div class="hint-banner">${f.typed_fallback_matched ? 'Typing does not count as speaking, so this word stays in your speaking practice.' : 'Compare your spelling with the word below.'}</div>`;
  } else if (skipped) {
    titleText = "Skipped. Here is the word";
  }

  const hintHtml = f.spelling_hint ? `<div class="hint-banner">${esc(f.spelling_hint.text)}</div>` : '';
  // Personal explanation from this learner's own history with the word (and repeated slips across words).
  const noteHtml = (f.personal_note || []).length ? `
    <div class="personal-note"><strong>For you</strong><ul>${f.personal_note.map((n) => `<li>${esc(n)}</li>`).join('')}</ul></div>` : '';
  let pronHtml = '';
  if (f.pronunciation) {
    const pr = f.pronunciation;
    pronHtml = `
      <div class="pronunciation-card">
        <strong>Your pronunciation: ${pct(pr.pronunciation_score)}</strong>
        <p style="margin:6px 0">${esc(pr.feedback)} · We heard: <span lang="es">“${esc(pr.transcript || '—')}”</span></p>
        <div class="pronunciation-scores research-only">
          <div class="pron-stat"><strong>${pct(pr.pronunciation_score)}</strong><small>Combined Score</small></div>
          <div class="pron-stat"><strong>${pct(pr.transcript_score)}</strong><small>Whisper ASR Match</small></div>
          <div class="pron-stat"><strong>${pct(pr.acoustic_score)}</strong><small>MFCC-DTW Acoustic</small></div>
        </div>
      </div>`;
  }

  const bef = f.history_update?.before?.word || { count: 0, correct: 0 };
  const aft = f.history_update?.after?.word || { count: 0, correct: 0 };
  const slamNote = f.slam_history_updated === false ? 'Unchanged (non-SLAM modality separated)' : 'Updated causally for next step';

  const exp = String(f.expected_with_article || f.expected || '').split(' ');
  const expArticle = exp.length > 1 && ['el', 'la', 'los', 'las'].includes(exp[0]) ? exp[0] : '';
  const expWord = expArticle ? exp.slice(1).join(' ') : (f.expected_with_article || f.expected);
  return `
    <div class="panel question-card">
      <div class="feedback-head">
        <div class="feedback-symbol ${symbolCls}" aria-hidden="true">${symbolChar}</div>
        <h2 class="feedback-title" id="feedback-title">${esc(titleText)}</h2>
      </div>
      <p class="submitted">You answered: <strong lang="es">${esc(f.submitted)}</strong></p>
      ${statusNoteHtml}
      ${hintHtml}
      ${noteHtml}
      ${pronHtml}
      ${entryHtml(expArticle, expWord, f.english || '', ok ? '<span class="ink-stroke" aria-hidden="true"></span>' : '')}
      <button type="button" class="play-button" id="play-fb-audio">${icon('speaker')} Play the word</button>
      <div class="example-sentence">
        <strong lang="es">${esc(f.example)}</strong><br>
        ${f.example_en ? `<small>${esc(f.example_en)}</small>` : ''}
      </div>
      ${wordLinksHtml(f.links, 'Easy to mix up with:')}
      ${f.deferred ? '<p class="hint-banner">We will leave this word for now and bring it back next round.</p>' : ''}
      <div class="history-update research-only">
        <div class="history-table-wrap">
          <table>
            <thead><tr><th>Causal Update</th><th>Before</th><th>After Answer</th></tr></thead>
            <tbody>
              <tr><th>Word History</th><td>${bef.correct}/${bef.count}</td><td>${aft.correct}/${aft.count}</td></tr>
              <tr><th>Predicted Recall</th><td>${f.p_correct_before !== null ? pct(f.p_correct_before) : 'Hidden (Diagnostic)'}</td><td>${esc(slamNote)}</td></tr>
            </tbody>
          </table>
        </div>
      </div>
      ${data.interest_check ? `
        <div class="interest-check" id="interest-check">
          <span>Are you enjoying <strong>${esc(data.interest_check.title)}</strong> words?</span>
          <button type="button" class="secondary-button" data-interest-like="1">Yes, more please</button>
          <button type="button" class="secondary-button" data-interest-like="0">Not really</button>
        </div>` : ''}
      <div class="action-row">
        <button type="button" class="primary-button" id="next-step-btn">${f.last_question ? 'See how the round went' : 'Next question'}</button>
      </div>
    </div>`;
}

function interestCurveSvg(topic) {
  const pts = topic.points || [];
  const W = 260;
  const H = 70;
  if (pts.length < 2) return '<p class="small-copy">Not enough answers in this topic yet.</p>';
  const xy = pts.map((p, i) => `${(6 + (i / (pts.length - 1)) * (W - 12)).toFixed(1)},${(H - 6 - p[1] * (H - 12)).toFixed(1)}`).join(' ');
  const baseY = (H - 6 - topic.base * (H - 12)).toFixed(1);
  return `
    <svg class="svg-panel" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(topic.title)} interest went from ${pct(pts[0][1])} to ${pct(topic.now)}">
      <line x1="6" y1="${baseY}" x2="${W - 6}" y2="${baseY}" stroke="var(--chart-grid)" stroke-dasharray="3 3" />
      <polyline fill="none" stroke="var(--accent)" stroke-width="2" points="${xy}" />
    </svg>`;
}

function interestLoopHtml(data) {
  const tr = data.interest_trace;
  if (!tr) return '';
  const pm = data.progress?.personal_memory || {};
  const rows = Object.values(tr.topics).map((t) => {
    const pts = t.points || [];
    const succ = pts.filter((p) => p[2] === 'success').length;
    const strug = pts.filter((p) => p[2] === 'struggle').length;
    return `
      <div>
        <h3>${esc(t.title)} <small class="hint">now ${pct(t.now)} · individual level ${pct(t.base)}</small></h3>
        ${interestCurveSvg(t)}
        <p class="small-copy">${succ} successes fed it, ${strug} misses drained it; between sessions it drifts back to the individual level (half-life ${tr.half_life_days} days).</p>
      </div>`;
  }).join('');
  return `
    <div class="panel research-only" style="margin-top:var(--s5)">
      <h2>Interest ↔ knowledge loop</h2>
      <p class="small-copy">Interest is traced per topic (interest_state.py). Effect of interest on this learner's memory (personal_memory.py):
        c = ${Number(pm.c || 0).toFixed(3)} (recall), d = ${Number(pm.d || 0).toFixed(3)} (forgetting) · ${esc(pm.interest_effect || '')}.
        Implicit signals logged only: ${tr.signals_logged}.</p>
      <div class="summary-grid" style="margin-top:var(--s3)">${rows}</div>
    </div>`;
}

function renderSummaryScreen(data) {
  const sess = data.session;
  const prog = data.progress;
  const prof = prog.profile;
  const preview = prog.next_round_preview;
  const diagNeeded = !data.diagnostic_complete;

  const textPct = preview.text + preview.listen > 0 ? Math.round((preview.text / (preview.text + preview.listen)) * 100) : 50;
  const revPct = Math.round((preview.review / 6) * 100);

  let visualSection = '';
  if (data.visual) {
    const v = data.visual;
    visualSection = `
      <div class="panel" style="margin-top:var(--s5)">
        <h2>Extra picture practice</h2>
        <p class="hint research-only">${esc(v.reason)}</p>
        <p style="font-size:18px;margin:10px 0">Which picture matches <strong lang="es">${esc(v.prompt)}</strong>? ${v.audio ? `<button type="button" class="play-button" id="play-vis-audio">${icon('speaker')} Play the word</button>` : ''}</p>
        <div class="visual-grid-4" role="group" aria-label="Pictures">
          ${v.options.map((o, i) => `
            <button type="button" class="visual-choice-btn" data-vis-id="${esc(o.id)}" ${v.answered ? 'disabled' : ''} aria-label="Picture ${i + 1}${o.english || o.label ? `: ${esc(o.english || o.label)}` : ''}">
              <img src="${esc(o.image)}" alt="">
              <small>${v.answered && o.id === v.expected ? `✓ ${esc(v.target_word)}${v.english ? ` (${esc(v.english)})` : ''}` : `Picture ${i + 1}`}</small>
            </button>`).join('')}
        </div>
        ${v.answered ? `<p class="${v.correct ? 'result-ok' : 'result-error'}" role="status">${v.correct ? `Correct! “${esc(v.target_word)}” (${esc(v.english || '')}) needs no extra review for now.` : `Not quite: it was “${esc(v.target_word)}” (${esc(v.english || '')}). It will come back for practice.`} <span lang="es">${esc(v.example)}</span></p>` : ''}
      </div>`;
  } else if (!diagNeeded) {
    visualSection = `
      <div class="action-row" style="margin-top:16px">
        <button type="button" class="secondary-button" id="open-visual-btn">Extra picture practice on missed words</button>
      </div>`;
  }

  return `
    <div class="panel">
      <div class="summary-intro">
        <div>
          <p class="eyebrow">${sess.kind === 'diagnostic' ? 'Starting check done' : `Round ${sess.round_number} done`}</p>
          <h1>${sess.kind === 'diagnostic' ? `Nice start, ${esc(data.learner.name)}` : `How round ${sess.round_number} went, ${esc(data.learner.name)}`}</h1>
          <p>${esc(prog.guidance.text)}</p>
          ${sess.kind === 'diagnostic' && data.diagnostic_estimate ? `<p class="small-copy">Starting level from your adaptive baseline: you probably already know about <strong>${data.diagnostic_estimate.known_estimate} of ${data.diagnostic_estimate.topic_words}</strong> words in your topics (estimate from ${data.diagnostic_estimate.answers} answers; it sharpens as you practise).</p>` : ''}
          ${prog.personal_memory && prog.personal_memory.n >= 5 ? `<p class="small-copy">How fast you forget: <strong>${esc(prog.personal_memory.forgetting)}</strong>. Reviews are timed to it.${prog.personal_memory.interest_effect && !/not enough|no clear/.test(prog.personal_memory.interest_effect) ? ` It looks like ${esc(prog.personal_memory.interest_effect)}.` : ''}<span class="research-only"> Recall vs. model: ${esc(prog.personal_memory.recall_vs_model)} (n=${prog.personal_memory.n}).</span></p>` : ''}
        </div>
        <div class="score-large" aria-label="${sess.correct} of ${sess.total} right on your own this round">${sess.correct}/${sess.total}<small>right on your own this round${sess.helped ? `, ${sess.helped} more with help` : ''}.<span class="research-only"> All time: ${prog.total} recall answers, ${pct(prog.rate)} right (answers right after a new-word card or with help are not counted).</span></small></div>
      </div>
      <div class="action-row">
        <button type="button" class="primary-button" id="start-next-round-btn">${sess.kind === 'diagnostic' ? 'Start practice round 1' : `Start round ${sess.round_number + 1}`}</button>
        <label class="check-label"><input type="checkbox" id="no-new-words"> No new words this round (review only)</label>
        <a class="secondary-button" href="/api/learners/${encodeURIComponent(data.learner.id)}/export" download>Download my progress</a>
      </div>
      <p class="small-copy">Next round: ${preview.slots.map((x) => `${(MODE_META[x.format]?.short || x.format).toLowerCase()}`).join(', ')} · ${preview.review} review${preview.review === 1 ? '' : 's'}, ${preview.new} new word${preview.new === 1 ? '' : 's'}.${preview.new_paused ? ` No new words for now: ${esc(preview.new_paused)}.` : ''}</p>
    </div>

    <div class="summary-grid research-only">
      <div class="panel">
        <h2>6D Behavioral Profile &amp; Cluster Position</h2>
        <p class="hint">Empirical-Bayes shrunk profile vs. <strong>G${prof.group.number}: ${esc(prof.group.title)}</strong> centroid.</p>
        <div class="radar-wrap">
          ${radarChartSvg(prof.shrunk, prof.group.center_original)}
          <div style="text-align:center">
            ${confidenceRingSvg(prof.confidence)}
            <small class="small-copy">2D PCA: (${prof.pca_2d.pc1.toFixed(2)}, ${prof.pca_2d.pc2.toFixed(2)})</small>
          </div>
        </div>
        <div class="soft-pills">
          ${prof.soft_groups.map((g) => `<span class="soft-pill">GMM G${g.number} ${esc(g.title)}: <strong>${g.prob_pct}%</strong></span>`).join('')}
          ${prof.anomaly.is_outlier ? '<span class="badge sim">IsoForest Outlier Hint</span>' : '<span class="soft-pill">IsoForest: Typical Manifold</span>'}
        </div>
        <p class="small-copy">${esc(prog.guidance.note)}</p>
      </div>

      <div class="panel">
        <h2>Adaptive Policy · Next Round Plan</h2>
        <p>${esc(preview.rationale)}</p>
        <div class="policy-bar-row">
          <div class="policy-bar-labels"><span>Write (${preview.text}) vs Listen (${preview.listen})</span><span>+1 Speak, +1 Visual</span></div>
          <div class="dual-bar"><div class="dual-bar-a" style="width:${textPct}%"></div><div class="dual-bar-b" style="width:${100 - textPct}%"></div></div>
        </div>
        <div class="policy-bar-row">
          <div class="policy-bar-labels"><span>Review (${preview.review}) vs New Words (${preview.new})</span><span>Confidence ${pct(preview.confidence)}</span></div>
          <div class="dual-bar"><div class="dual-bar-a" style="width:${revPct}%"></div><div class="dual-bar-b" style="width:${100 - revPct}%"></div></div>
        </div>
        <div class="slot-list" style="grid-template-columns:repeat(3,1fr);margin-top:14px">
          ${preview.slots.map((s) => `<div class="slot-pill"><span>#${s.position} ${esc(MODE_META[s.format]?.short || s.format)}</span><span>${esc(s.category)}</span></div>`).join('')}
        </div>
      </div>
    </div>

    ${visualSection}
    ${interestLoopHtml(data)}

    <div class="summary-grid">
      <div class="panel">
        <h2>Accuracy over time</h2>
        ${cumulativeChartSvg(prog.chart)}
      </div>
      <div class="panel">
        <h2>Recent answers</h2>
        <ul class="recent-list">
          ${prog.recent.map((r) => `
            <li>
              <span><strong lang="es">${esc(r.word)}</strong> · ${esc(MODE_META[r.format]?.short || r.format)} ${r.time_simulated ? '<span class="badge sim">Simulated clock</span>' : ''}</span>
              <span class="${r.correct ? 'result-ok' : (r.helped ? 'result-help' : 'result-error')}">${r.correct ? '✓ Right' : (r.helped ? '~ With help' : '✕ Missed')}${r.after_intro ? ' · just after the new-word card' : ''}</span>
            </li>`).join('')}
        </ul>
      </div>
    </div>`;
}

function wireTutorEvents(data) {
  const playUrl = (url) => {
    if (!url) return;
    new Audio(url).play().catch(() => {});
  };

  if (data.stage === 'intro' && data.intro_card) {
    document.getElementById('intro-play-btn')?.addEventListener('click', () => playUrl(data.intro_card.audio));
    document.getElementById('intro-continue-btn')?.addEventListener('click', async () => {
      try {
        appState.data = await apiJson(`/api/learners/${encodeURIComponent(data.learner.id)}/intro-done`, {
          method: 'POST',
          body: JSON.stringify({ question_id: data.intro_card.question_id }),
        });
        renderTutor();
      } catch (err) { showError(err.message); }
    });
    return;
  }

  if (data.stage === 'question' && data.question) {
    const q = data.question;
    document.getElementById('play-q-audio')?.addEventListener('click', () => playUrl(q.audio));

    document.querySelectorAll('.warp-btn').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const isReset = btn.id === 'warp-reset-btn';
        const delta = btn.getAttribute('data-days');
        try {
          appState.data = await apiJson(`/api/learners/${encodeURIComponent(data.learner.id)}/demo-time`, {
            method: 'POST',
            body: JSON.stringify(isReset ? { reset: true } : { delta_days: Number(delta) }),
          });
          renderTutor();
        } catch (err) { showError(err.message); }
      });
    });

    document.querySelectorAll('.accent-key').forEach((btn) => {
      btn.addEventListener('click', () => {
        const inp = document.getElementById('answer-input');
        if (!inp) return;
        inp.value += btn.getAttribute('data-ch');
        inp.focus();
      });
    });

    document.getElementById('answer-form')?.addEventListener('submit', async (ev) => {
      ev.preventDefault();
      if (appState.busy) return;
      const ans = document.getElementById('answer-input').value;
      appState.busy = true;
      try {
        appState.data = await apiJson(`/api/learners/${encodeURIComponent(data.learner.id)}/answer`, {
          method: 'POST',
          body: JSON.stringify({ question_id: q.id, answer: ans }),
        });
        renderTutor();
      } catch (err) { showError(err.message); }
      finally { appState.busy = false; }
    });

    document.querySelectorAll('.visual-choice-btn[data-opt-key]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        if (appState.busy || btn.disabled) return;
        appState.busy = true;
        try {
          appState.data = await apiJson(`/api/learners/${encodeURIComponent(data.learner.id)}/answer`, {
            method: 'POST',
            body: JSON.stringify({ question_id: q.id, answer: btn.getAttribute('data-opt-key') }),
          });
          renderTutor();
        } catch (err) { showError(err.message); }
        finally { appState.busy = false; }
      });
    });

    document.getElementById('hint-btn')?.addEventListener('click', async () => {
      if (appState.busy) return;
      appState.busy = true;
      try {
        appState.data = await apiJson(`/api/learners/${encodeURIComponent(data.learner.id)}/hint`, {
          method: 'POST',
          body: JSON.stringify({ question_id: q.id }),
        });
        renderTutor();
      } catch (err) { showError(err.message); }
      finally { appState.busy = false; }
    });

    document.getElementById('dont-know-btn')?.addEventListener('click', async () => {
      if (appState.busy) return;
      appState.busy = true;
      try {
        appState.data = await apiJson(`/api/learners/${encodeURIComponent(data.learner.id)}/answer`, {
          method: 'POST',
          body: JSON.stringify({ question_id: q.id, dont_know: true }),
        });
        renderTutor();
      } catch (err) { showError(err.message); }
      finally { appState.busy = false; }
    });

    document.getElementById('speak-skip-btn')?.addEventListener('click', async () => {
      if (appState.busy) return;
      appState.busy = true;
      try {
        appState.data = await apiJson(`/api/learners/${encodeURIComponent(data.learner.id)}/answer`, {
          method: 'POST',
          body: JSON.stringify({ question_id: q.id, skip_speak: true }),
        });
        renderTutor();
      } catch (err) { showError(err.message); }
      finally { appState.busy = false; }
    });

    const recBtn = document.getElementById('mic-record-btn');
    const stopBtn = document.getElementById('mic-stop-btn');
    const statusEl = document.getElementById('mic-status');
    if (recBtn && stopBtn) {
      recBtn.addEventListener('click', async () => {
        if (!navigator.mediaDevices?.getUserMedia) {
          showError('No microphone available here. Use “Type it instead” below.');
          return;
        }
        try {
          const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
          const rec = new MediaRecorder(stream);
          appState.recordedChunks = [];
          appState.activeRecorder = { rec, stream };
          rec.ondataavailable = (e) => { if (e.data.size > 0) appState.recordedChunks.push(e.data); };
          rec.onstop = async () => {
            stream.getTracks().forEach((t) => t.stop());
            const blob = new Blob(appState.recordedChunks, { type: rec.mimeType || 'audio/webm' });
            statusEl.textContent = 'Checking your pronunciation…';
            const fd = new FormData();
            fd.append('audio', blob, 'speech.webm');
            fd.append('question_id', q.id);
            try {
              appState.data = await apiJson(`/api/learners/${encodeURIComponent(data.learner.id)}/speak`, {
                method: 'POST',
                body: fd,
              });
              renderTutor();
            } catch (err) {
              showError(err.message);
              recBtn.hidden = false;
              stopBtn.hidden = true;
            }
          };
          rec.start();
          recBtn.hidden = true;
          stopBtn.hidden = false;
          recBtn.classList.add('recording');
          statusEl.textContent = 'Recording. Say the word, then press “Stop and check”.';
          stopBtn.focus();
        } catch (err) {
          showError(`Microphone access error: ${err.message}`);
        }
      });

      stopBtn.addEventListener('click', () => {
        if (appState.activeRecorder?.rec?.state === 'recording') {
          appState.activeRecorder.rec.stop();
        }
      });
    }
    return;
  }

  if (data.stage === 'feedback' && data.feedback) {
    document.getElementById('play-fb-audio')?.addEventListener('click', () => playUrl(data.feedback.audio));
    document.querySelectorAll('[data-interest-like]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        if (appState.busy) return;
        appState.busy = true;
        try {
          appState.data = await apiJson(`/api/learners/${encodeURIComponent(data.learner.id)}/interest-feedback`, {
            method: 'POST',
            body: JSON.stringify({ topic: data.interest_check.topic, liked: btn.getAttribute('data-interest-like') === '1' }),
          });
          renderTutor();
        } catch (err) { showError(err.message); }
        finally { appState.busy = false; }
      });
    });
    document.getElementById('next-step-btn')?.addEventListener('click', async () => {
      if (appState.busy) return;
      appState.busy = true;
      try {
        appState.data = await apiJson(`/api/learners/${encodeURIComponent(data.learner.id)}/next`, { method: 'POST', body: '{}' });
        renderTutor();
      } catch (err) { showError(err.message); }
      finally { appState.busy = false; }
    });
    return;
  }

  if (data.stage === 'summary') {
    document.getElementById('start-next-round-btn')?.addEventListener('click', async () => {
      if (appState.busy) return;
      appState.busy = true;
      try {
        const noNew = Boolean(document.getElementById('no-new-words')?.checked);
        appState.data = await apiJson(`/api/learners/${encodeURIComponent(data.learner.id)}/round`, { method: 'POST', body: JSON.stringify({ no_new_words: noNew }) });
        renderTutor();
      } catch (err) { showError(err.message); }
      finally { appState.busy = false; }
    });

    document.getElementById('open-visual-btn')?.addEventListener('click', async () => {
      try {
        appState.data = await apiJson(`/api/learners/${encodeURIComponent(data.learner.id)}/visual`, { method: 'POST', body: '{}' });
        renderTutor();
      } catch (err) { showError(err.message); }
    });

    document.getElementById('play-vis-audio')?.addEventListener('click', () => playUrl(data.visual?.audio));

    document.querySelectorAll('.visual-choice-btn[data-vis-id]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        try {
          appState.data = await apiJson(`/api/learners/${encodeURIComponent(data.learner.id)}/visual-answer`, {
            method: 'POST',
            body: JSON.stringify({ task_id: data.visual.id, choice: btn.getAttribute('data-vis-id') }),
          });
          renderTutor();
        } catch (err) { showError(err.message); }
      });
    });
  }
}

/* -------------------------------------------------------------------------
 * Word map, welcome back and topic progression
 * ------------------------------------------------------------------------- */

const STATUS_META = {
  mastered: { label: 'Mastered', cls: 'st-mastered' },
  learning: { label: 'Learning', cls: 'st-learning' },
  due: { label: 'Review due', cls: 'st-due' },
  new: { label: 'New', cls: 'st-new' },
};

function wordMapHtml(data) {
  const m = data.mastery;
  if (!m) return '';
  const rows = data.learner.topics.map((t) => {
    const st = m.topics[t] || {};
    const chips = m.words.filter((w) => w.topic === t).map((w) => {
      const meta = STATUS_META[w.status];
      const modeTxt = Object.entries(w.modes || {}).map(([k, v]) => `${MODE_META[k]?.short || k} ${v.correct}/${v.n}`).join(', ');
      const missing = w.status !== 'new' ? (w.missing_modes || []) : [];
      const tip = `${w.english}${w.p_now !== null ? ` · recall now ${pct(w.p_now)}` : ''}${modeTxt ? ` · ${modeTxt}` : ''}${missing.length ? ` · still needed: ${missing.map((k) => MODE_META[k]?.short || k).join(' + ')}` : ''}`;
      const flag = missing.length ? `<sup class="chip-missing" aria-hidden="true">${missing.map((k) => (MODE_META[k]?.short || k)[0]).join('')}</sup>` : '';
      const srTxt = `${meta.label}${missing.length ? `, still needs ${missing.map((k) => MODE_META[k]?.short || k).join(' and ')}` : ''}`;
      return `<li class="word-chip ${meta.cls}" title="${esc(tip)}"><span lang="es">${esc(w.spanish)}</span>${flag}<span class="sr-only">: ${esc(srTxt)}</span></li>`;
    }).join('');
    return `
      <div class="wordmap-topic">
        <div class="wordmap-head"><strong>${esc(topicTitle(t))}</strong><small>${st.mastered || 0}/${st.total || 0} mastered</small></div>
        <ul class="wordmap-chips" style="list-style:none;margin:0;padding:0">${chips}</ul>
      </div>`;
  }).join('');
  const legend = Object.entries(STATUS_META).map(([k, v]) => `<span class="word-chip ${v.cls}">${esc(v.label)} · ${m.counts[k] || 0}</span>`).join('');
  return `
    <div class="panel wordmap" style="margin-top:20px">
      <h2>Your word map</h2>
      <p class="small-copy">A word is <strong>mastered</strong> when you know it both in writing and by ear, also a day later. <strong>Review due</strong> means it is fading and will come back soon. A small W or L marks the skill a word still needs (Writing or Listening). Every word, with picture and sound, is in My Dictionary.</p>
      <details class="research-only small-copy"><summary>Exact rule</summary>Status from the recall model now (the weaker of Writing and Listening counts): mastered = passed separately in Writing and Listening (last answer in each correct), recalled correctly at least a day after first meeting the word, and predicted recall of 80%+ one week from now; review due = predicted recall under 70% now.</details>
      <div class="wordmap-legend">${legend}</div>
      ${rows}
    </div>`;
}

function welcomeBackHtml(data) {
  const w = data.welcome_back;
  if (!w) return '';
  const key = `${data.learner.id}:${w.days_away}`;
  if (appState.welcomeSeen.has(key)) return '';
  const days = w.days_away >= 1 ? `${Math.round(w.days_away)} day${Math.round(w.days_away) === 1 ? '' : 's'}` : `${Math.round(w.days_away * 24)} hours`;
  const dueList = w.due_words.map((d) => `<strong>${esc(d.spanish)}</strong> (${esc(d.english)}, ${pct(d.p_now)})`).join(', ');
  return `
    <div class="welcome-card" data-welcome-key="${esc(key)}">
      <div>
        <strong>Welcome back! It has been ${esc(days)}.</strong>
        <p>${w.due_count
          ? `${w.due_count} word${w.due_count === 1 ? ' is' : 's are'} due for review and the tutor will prioritise them in review slots: ${dueList}.`
          : 'Your memory is holding well: no word is due for review yet.'} You have mastered ${w.mastered_count} word${w.mastered_count === 1 ? '' : 's'} so far.</p>
      </div>
      <button type="button" class="secondary-button" id="welcome-dismiss">Let's go</button>
    </div>`;
}

function topicSuggestionHtml(data) {
  const t = data.topic_suggestion;
  if (!t) return '';
  return `
    <div class="welcome-card topic-suggest">
      <div>
        <strong>Ready for something new?</strong>
        <p>You have mastered half of ${esc(t.because_of.join(', '))}. ${(t.options || []).length > 1 ? 'Pick your next topic:' : `${t.interest ? 'Based on your interests, ' : ''}I suggest adding <strong>${esc(t.title)}</strong>.`}</p>
      </div>
      <div class="action-row" style="margin:0">
        ${(t.options && t.options.length ? t.options : [{ topic: t.topic, title: t.title }]).map((o, i) => `
          <button type="button" class="${i === 0 ? 'primary-button' : 'secondary-button'} add-topic-btn" data-topic="${esc(o.topic)}">
            Add ${esc(o.title)}${o.why ? `<span class="sr-only">, ${esc(o.why)}</span>` : ''}</button>
          ${o.why ? `<small class="hint">${esc(o.why)}</small>` : ''}`).join('')}
      </div>
    </div>`;
}

function wireProgressExtras(data) {
  document.getElementById('welcome-dismiss')?.addEventListener('click', () => {
    const card = document.querySelector('[data-welcome-key]');
    if (card) appState.welcomeSeen.add(card.getAttribute('data-welcome-key'));
    renderTutor();
  });
  document.querySelectorAll('.add-topic-btn').forEach((btn) => btn.addEventListener('click', async (e) => {
    if (appState.busy) return;
    appState.busy = true;
    try {
      appState.data = await apiJson(`/api/learners/${encodeURIComponent(data.learner.id)}/topics`, {
        method: 'POST',
        body: JSON.stringify({ add: btn.getAttribute('data-topic') }),
      });
      renderTutor();
    } catch (err) { showError(err.message); }
    finally { appState.busy = false; }
  }));
}

function renderTutor() {
  const data = appState.data;
  if (!data) {
    renderOnboarding();
    return;
  }
  syncNavButtons();
  const sess = data.session;
  const doneSteps = ['topics'];
  let activeStep = sess.kind === 'diagnostic' ? 'diagnostic' : 'practice';
  if (data.diagnostic_complete) doneSteps.push('diagnostic');
  if (data.stage === 'summary') {
    activeStep = 'progress';
    doneSteps.push('practice');
  }
  setSidebarStep(activeStep, doneSteps);

  const screen = document.getElementById('screen');
  if (data.stage === 'summary') {
    screen.innerHTML = welcomeBackHtml(data) + topicSuggestionHtml(data) + renderSummaryScreen(data) + wordMapHtml(data);
    wireTutorEvents(data);
    wireProgressExtras(data);
    if (data.visual?.answered) focusFirst(['.panel [role="status"]', '#screen h1']);
    else focusFirst(['#screen h1']);
    return;
  }

  const pctProg = Math.round((sess.position / Math.max(1, sess.total)) * 100);
  const titleText = sess.kind === 'diagnostic' ? 'Starting check' : `Practice round ${sess.round_number}`;
  // On the feedback screen the answered question is already counted, so show its own number.
  const shownNo = data.stage === 'feedback' ? Math.max(1, sess.position) : Math.min(sess.total, sess.position + 1);
  const studying = data.stage === 'intro' && data.intro_card?.study;
  const mainBody = data.stage === 'intro'
    ? renderIntroCard(data)
    : (data.stage === 'feedback' ? renderFeedbackCard(data) : renderQuestionCard(data));

  screen.innerHTML = `
    <div class="section-heading">
      <div>
        <p class="eyebrow">${esc(data.learner.name)} · English → Spanish</p>
        <h1>${esc(titleText)}</h1>
      </div>
      <span class="counter">${studying ? `New word ${data.intro_card.study_index} of ${data.intro_card.study_total}` : `Question ${shownNo} of ${sess.total}`}</span>
    </div>
    <div class="progress-track" role="progressbar" aria-label="Round progress" aria-valuemin="0" aria-valuemax="${sess.total}" aria-valuenow="${sess.position}"><div class="progress-fill" style="width:${pctProg}%"></div></div>
    ${data.notice ? `<div class="hint-banner">${esc(data.notice)}</div>` : ''}
    ${welcomeBackHtml(data)}
    ${data.stage === 'question' && sess.position === 0 ? topicSuggestionHtml(data) : ''}
    <div class="question-layout">
      <div>${mainBody}</div>
      ${renderSidebarPanel(data)}
    </div>`;

  wireTutorEvents(data);
  wireProgressExtras(data);

  if (data.stage === 'feedback' && data.feedback) {
    const f = data.feedback;
    const word = f.expected_with_article || f.expected || '';
    const title = document.getElementById('feedback-title')?.textContent || '';
    announce(Number(f.correct) === 1 ? `${title} ${word}.` : `${title}. The word is ${word}${f.english ? `, ${f.english}` : ''}.`);
    focusFirst(['#feedback-title']);
  } else if (data.stage === 'question') {
    const q = data.question || {};
    const prompts = {
      reverse_translate: `Question ${shownNo}. Write in Spanish: ${q.prompt || ''}`,
      listen: `Question ${shownNo}. Listen and write the word.`,
      speak: `Question ${shownNo}. Say the word out loud.`,
      visual: `Question ${shownNo}. Pick the picture for ${q.prompt || ''}.`,
    };
    announce(prompts[q.mode] || `Question ${shownNo}.`);
    focusFirst(['#answer-input:not([hidden])', '#play-q-audio', '.screen-title']);
  } else {
    focusFirst(['.screen-title', '#screen h1']);
  }
}

async function openHowItWorks() {
  appState.view = 'how';
  syncNavButtons();
  setSidebarStep(null, []);
  const screen = document.getElementById('screen');
  screen.innerHTML = '<div class="loading" role="status">Loading how LexiPath works…</div>';
  try {
    if (!appState.how) {
      appState.how = await apiJson('/api/system');
    }
    const sys = appState.how;
    const hgbDev = sys.supervised_summary.dev_metrics.hist_gbdt;
    const lrDev = sys.supervised_summary.dev_metrics.v1_lr12;
    const hgbLat = sys.supervised_summary.latency_ms.hist_gbdt;

    const diagramHtml = sys.diagrams.map((d) => `
      <div class="diagram-card">
        <div class="badge-row">
          <span class="badge">${esc(d.requirements_covered.join(' · '))}</span>
        </div>
        <h3 style="margin-top:8px">${esc(d.title)}</h3>
        <p class="hint">${esc(d.subtitle)}</p>
        <a href="${esc(d.svg_url)}" target="_blank" rel="noopener"><img src="${esc(d.svg_url)}" alt="Diagram: ${esc(d.title)}. ${esc(d.subtitle)}" loading="lazy"></a>
        <p class="small-copy">Opens full size in a new tab.</p>
      </div>`).join('');

    const k2 = sys.kademe2_summary || {};
    const prov = sys.model_provenance || {};
    const cogDev = k2.cognitive_load?.dev_metrics || {};
    const lingCv = k2.linguistic_difficulty?.cv5_metrics || {};
    const comSum = k2.committee || {};
    const apr = k2.apriori || {};

    screen.innerHTML = `
      <p class="eyebrow">System Architecture, Multi-Task ML &amp; Scientific Transparency</p>
      <h1>How LexiPath Kademe 2 Works</h1>
      <p class="lead">
        Multi-task adaptive tutoring trained strictly on real Duolingo SLAM Spanish learners (<code>slam_es_en_500</code>).
      </p>
      <div class="how-metrics-grid">
        <div class="metric-tile"><small>Winner Log-Loss (DEV)</small><strong>${hgbDev.log_loss.toFixed(4)}</strong><small>vs LR12 baseline: ${lrDev.log_loss.toFixed(4)} · Batch-100: ${hgbLat.toFixed(2)} ms</small></div>
        <div class="metric-tile"><small>Exercise RT Proxy Regressor</small><strong>ρ = ${Number(cogDev.spearman_r || 0).toFixed(3)}</strong><small>${esc(k2.cognitive_load?.winner || 'hist_gbdt_reg')} · MAE ${Number(cogDev.mae_seconds || 0).toFixed(2)}s</small></div>
        <div class="metric-tile"><small>4-Model Committee Spread</small><strong>${Number(comSum.batch100_median_ms || 0).toFixed(1)} ms</strong><small>Disagreement vs Err ρ = ${Number(comSum.spearman_std_vs_error || 0).toFixed(3)}</small></div>
        <div class="metric-tile"><small>Apriori &amp; Cold-Start Reg</small><strong>${apr.total_rules || 0} rules</strong><small>Ling. Diff. MAE ${Number(lingCv.mae || 0).toFixed(3)} (ρ=${Number(lingCv.spearman_r || 0).toFixed(2)})</small></div>
      </div>
      <div class="panel" style="margin-top:16px">
        <h2>Model Provenance: SLAM Models vs. Local Signal Pipelines vs. External ASR</h2>
        <div class="trace-cols" style="margin-top:8px">
          <div>
            <strong>Trained / Mined Directly on slam_es_en_500:</strong>
            <ul class="small-copy">${(prov.trained_from_scratch_on_slam_es_en_500 || []).map((x) => `<li>${esc(x)}</li>`).join('')}</ul>
          </div>
          <div>
            <strong>Local Signal &amp; Vision Pipelines (Non-SLAM):</strong>
            <ul class="small-copy">${(prov.local_signal_and_vision_pipelines || []).map((x) => `<li>${esc(x)}</li>`).join('')}</ul>
            <strong style="display:block;margin-top:10px">External Pre-trained Perception Backbone:</strong>
            <ul class="small-copy">${(prov.external_pretrained_perception_backbone || prov.external_pretrained_backbone || []).map((x) => `<li>${esc(x)}</li>`).join('')}</ul>
          </div>
        </div>
      </div>
      <div class="diagram-gallery">${diagramHtml}</div>`;
    focusFirst(['#screen h1']);
  } catch (err) {
    screen.innerHTML = `<div class="panel"><h1>Could not load this page</h1><p class="hint">${esc(err.message)}</p></div>`;
    focusFirst(['#screen h1']);
  }
}

function syncToggles() {
  const themeBtn = document.getElementById('theme-button');
  const researchBtn = document.getElementById('research-button');
  const set = document.documentElement.getAttribute('data-theme');
  const dark = set ? set === 'dark' : window.matchMedia('(prefers-color-scheme: dark)').matches;
  themeBtn.setAttribute('aria-pressed', String(dark));
  const research = localStorage.getItem('lexipath_research') === '1';
  document.body.classList.toggle('researcher', research);
  researchBtn.setAttribute('aria-pressed', String(research));
}

async function boot() {
  syncToggles();
  document.getElementById('theme-button').addEventListener('click', () => {
    const dark = document.getElementById('theme-button').getAttribute('aria-pressed') !== 'true';
    document.documentElement.setAttribute('data-theme', dark ? 'dark' : 'light');
    localStorage.setItem('lexipath_theme', dark ? 'dark' : 'light');
    syncToggles();
    announce(dark ? 'Dark mode on' : 'Light mode on');
  });
  document.getElementById('research-button').addEventListener('click', () => {
    const on = localStorage.getItem('lexipath_research') !== '1';
    localStorage.setItem('lexipath_research', on ? '1' : '0');
    syncToggles();
    announce(on ? 'Researcher view on: model details are shown' : 'Researcher view off');
  });
  document.getElementById('how-button').addEventListener('click', openHowItWorks);
  document.getElementById('dict-button').addEventListener('click', openDictionary);
  document.getElementById('home-button').addEventListener('click', () => {
    appState.view = appState.data ? 'tutor' : (appState.chat?.started ? 'chat' : 'onboarding');
    if (appState.data) renderTutor();
    else if (appState.view === 'chat') renderInterestChat();
    else renderOnboarding();
  });
  document.getElementById('new-button').addEventListener('click', () => {
    localStorage.removeItem(STORAGE_KEY);
    appState.data = null;
    openNewLearnerFlow();
    syncNavButtons();
  });

  try {
    const [catalog, learners] = await Promise.all([apiJson('/api/catalog'), apiJson('/api/learners')]);
    appState.catalog = catalog;
    appState.learners = learners;

    const savedId = localStorage.getItem(STORAGE_KEY);
    if (savedId) {
      try {
        appState.data = await apiJson(`/api/learners/${encodeURIComponent(savedId)}`);
        appState.view = 'tutor';
        renderTutor();
        return;
      } catch {
        localStorage.removeItem(STORAGE_KEY);
      }
    }
    if (appState.learners.length) {
      appState.view = 'onboarding';
      renderOnboarding();
    } else {
      openNewLearnerFlow();
    }
  } catch (err) {
    showError(`Startup error: ${err.message}`);
  }
}

window.addEventListener('DOMContentLoaded', boot);
