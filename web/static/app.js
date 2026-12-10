/* LexiPath v2 Variant B (Radar Analitik) English SPA — zero external dependencies */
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
  reverse_translate: { label: 'Write Spanish', short: 'Write', cls: '' },
  listen: { label: 'Listen & Write', short: 'Listen', cls: 'listen' },
  speak: { label: 'Speak aloud', short: 'Speak', cls: 'speak' },
  visual: { label: 'Visual Match', short: 'Visual', cls: 'visual' },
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
  document.querySelectorAll('.journey > div').forEach((el) => {
    const key = el.getAttribute('data-step');
    el.classList.toggle('active', key === activeKey);
    el.classList.toggle('done', completedKeys.includes(key));
  });
}

function syncNavButtons() {
  const homeBtn = document.getElementById('home-button');
  const howBtn = document.getElementById('how-button');
  if (appState.view === 'how') {
    howBtn.hidden = true;
    homeBtn.hidden = false;
  } else {
    howBtn.hidden = false;
    homeBtn.hidden = true;
  }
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
    <svg class="lz-svg" viewBox="0 0 340 44" aria-label="Learning Zone Recall Probability Gauge">
      <rect x="18" y="16" width="304" height="10" rx="5" fill="#d9e7e6" />
      <rect x="${bandX.toFixed(1)}" y="14" width="${bandW.toFixed(1)}" height="14" rx="4" fill="#99f6e4" stroke="#0f766e" stroke-width="1" />
      <line x1="${starX.toFixed(1)}" y1="10" x2="${starX.toFixed(1)}" y2="32" stroke="#0f766e" stroke-width="1.5" stroke-dasharray="3 2" />
      <circle cx="${x.toFixed(1)}" cy="21" r="7" fill="#0f766e" stroke="#ffffff" stroke-width="2" />
      <text x="18" y="40" font-size="9.5" fill="#5b7083">0%</text>
      <text x="${starX.toFixed(1)}" y="9" font-size="9" text-anchor="middle" fill="#0f766e" font-weight="600">p*=70% Learning Zone</text>
      <text x="322" y="40" font-size="9.5" text-anchor="end" fill="#5b7083">100%</text>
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
    return `<polygon points="${pts}" fill="none" stroke="#dbe4ed" stroke-width="1" />`;
  }).join('');

  const axesHtml = DIM_LABELS.map(([key, label], i) => {
    const [ax, ay] = pt(i, 1.0);
    const [lx, ly] = pt(i, 1.22);
    return `
      <line x1="${cx}" y1="${cy}" x2="${ax.toFixed(1)}" y2="${ay.toFixed(1)}" stroke="#cbd5e1" stroke-width="1" />
      <text x="${lx.toFixed(1)}" y="${(ly + 3).toFixed(1)}" font-size="10.5" font-weight="600" text-anchor="middle" fill="#18334a">${esc(label)}</text>
    `;
  }).join('');

  const centPts = DIM_LABELS.map(([k], i) => pt(i, mapDimRadius(k, centroid?.[k])).map((v) => v.toFixed(1)).join(',')).join(' ');
  const ownPts = DIM_LABELS.map(([k], i) => pt(i, mapDimRadius(k, shrunk?.[k])).map((v) => v.toFixed(1)).join(',')).join(' ');

  return `
    <svg class="svg-panel" viewBox="0 0 290 272" aria-label="6D Behavioral Profile Radar Chart">
      ${gridHtml}
      ${axesHtml}
      <polygon points="${centPts}" fill="#f59e0b" fill-opacity="0.12" stroke="#d97706" stroke-width="1.8" stroke-dasharray="4 3" />
      <polygon points="${ownPts}" fill="#0f766e" fill-opacity="0.22" stroke="#0f766e" stroke-width="2.2" />
      <text x="12" y="262" font-size="9.5" fill="#0f766e" font-weight="600">■ Learner (Shrunk 6D)</text>
      <text x="160" y="262" font-size="9.5" fill="#b45309" font-weight="600">┄ Group Centroid</text>
    </svg>`;
}

function confidenceRingSvg(confidence) {
  const c = Math.max(0, Math.min(1, Number(confidence || 0)));
  const r = 46;
  const circ = 2 * Math.PI * r;
  const offset = circ * (1 - c);
  return `
    <svg viewBox="0 0 120 120" width="120" height="120" aria-label="Profile Confidence Gauge">
      <circle cx="60" cy="60" r="${r}" fill="none" stroke="#e2e8f0" stroke-width="10" />
      <circle cx="60" cy="60" r="${r}" fill="none" stroke="#0f766e" stroke-width="10"
        stroke-dasharray="${circ.toFixed(1)}" stroke-dashoffset="${offset.toFixed(1)}"
        stroke-linecap="round" transform="rotate(-90 60 60)" />
      <text x="60" y="58" text-anchor="middle" font-size="20" font-weight="700" fill="#18334a">${Math.round(c * 100)}%</text>
      <text x="60" y="74" text-anchor="middle" font-size="9.5" fill="#5b7083">Confidence</text>
    </svg>`;
}

function cumulativeChartSvg(chart) {
  if (!chart || !chart.length) {
    return '<p class="hint">Complete prompts to chart cumulative accuracy.</p>';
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
    <svg class="svg-panel" viewBox="0 0 ${W} ${H}" aria-label="Cumulative Accuracy Chart">
      <line x1="${pad}" y1="${H - pad}" x2="${W - pad}" y2="${H - pad}" stroke="#cbd5e1" />
      <line x1="${pad}" y1="${pad}" x2="${pad}" y2="${H - pad}" stroke="#cbd5e1" />
      <polyline fill="none" stroke="#0f766e" stroke-width="2.4" points="${pts}" />
      <text x="4" y="${pad + 4}" font-size="10" fill="#5b7083">100%</text>
      <text x="8" y="${H - pad}" font-size="10" fill="#5b7083">0%</text>
    </svg>`;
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
          <span>${esc(it.caption)}</span>
          <button type="button" class="like-button" data-like="${esc(it.word_id)}" aria-pressed="${sig.liked ? 'true' : 'false'}"
            aria-label="${sig.liked ? 'Unlike' : 'Like'} ${esc(it.caption)}">${sig.liked ? '♥' : '♡'}</button>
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
    const icon = m.source === 'pictures' ? '<span class="chat-source">🖼️</span> ' : '';
    return `
      <div class="chat-msg learner">
        <p>${icon}${esc(m.text)}</p>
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
      Two short questions (type in English) and a few pictures. A supervised <code>TF-IDF + Logistic Regression</code>
      model reads your answers, a per-learner <code>Gaussian Mixture</code> reads how long you look at each picture,
      and together they decide which Spanish topics you start with.
    </p>
    <div class="chat-layout">
      <section class="panel chat-panel" aria-label="Getting to know you">
        <div class="chat-log" id="chat-log" aria-live="polite">${logHtml}</div>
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
      <div class="board-zoom" role="dialog" aria-label="${esc(zoomItem.caption)}">
        <div class="board-zoom-card">
          <img src="${esc(zoomItem.image)}" alt="${esc(zoomItem.caption)}">
          <p>${esc(zoomItem.caption)}</p>
          <div class="action-row">
            <button type="button" class="primary-button" data-like="${esc(zoomItem.word_id)}">${b.signals[zoomItem.word_id]?.liked ? '♥ Liked' : '♡ Like'}</button>
            <button type="button" class="secondary-button" id="zoom-close">Close</button>
          </div>
        </div>
      </div>` : ''}`;

  const logEl = document.getElementById('chat-log');
  if (logEl) logEl.scrollTop = logEl.scrollHeight;

  document.getElementById('chat-skip')?.addEventListener('click', () => {
    stopBoardTimers();
    appState.view = 'onboarding';
    renderOnboarding();
  });

  if (chat.phase === 'text') wireChatInput(chat);
  if (chat.phase === 'pictures') wirePictureTurn(b);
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
      const sig = boardSignal(btn.getAttribute('data-like'));
      sig.liked = !sig.liked;
      renderInterestChat();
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
  document.getElementById('zoom-close')?.addEventListener('click', () => {
    stopBoardTimers();
    b.zoom = null;
    renderInterestChat();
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
      <button type="button" class="topic-card ${isSelected ? 'selected' : ''}" data-topic-id="${esc(t.id)}">
        <span class="topic-check" aria-hidden="true">✓</span>
        <span class="topic-art"><img src="/static/visual_es/${esc(previewWord)}.svg" alt=""></span>
        <span class="topic-copy">
          <strong>${esc(t.title)}</strong>
          <small>${esc(t.description)}</small>
        </span>
      </button>`;
  }).join('');

  const resumeHtml = appState.learners.length ? `
    <div class="resume-box">
      <label for="resume-select">Resume existing learner:</label>
      <select id="resume-select">
        ${appState.learners.map((l) => `<option value="${esc(l.id)}">${esc(l.name)} (${l.answers} answers)</option>`).join('')}
      </select>
      <button type="button" class="secondary-button" id="resume-btn">Open Learner</button>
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
    <p class="eyebrow">English → Spanish Multimodal Tutor</p>
    <h1>Choose your Spanish topics</h1>
    ${chatBanner}
    <p class="lead">
      Start with a 12-question baseline across your selected themes, then enter adaptive 6-slot rounds combining
      <strong>Write</strong>, <strong>Listen</strong>, <strong>Speak</strong>, and <strong>Visual Match</strong> powered by
      monotonic <code>HistGBDT</code>, <code>Extended HLR</code>, 6D <code>K-Means + GMM</code>, <code>faster-whisper + MFCC-DTW</code>, and CV k-NN distractors.
    </p>
    <div class="panel">
      <div class="name-row">
        <label for="learner-name">Learner name:</label>
        <input id="learner-name" type="text" maxlength="40" placeholder="e.g. Alex" value="${esc(appState.learnerName)}">
      </div>
      <div class="topic-actions">
        <strong>Select 1 to 6 everyday topics (${appState.selectedTopics.size} selected)</strong>
        <button type="button" class="secondary-button" id="select-all-topics">Select All 6 Topics (100 Words)</button>
      </div>
      <div class="topic-grid">${topicCards}</div>
      <div class="action-row">
        <button type="button" class="primary-button" id="start-btn">Start 12-Question Diagnostic</button>
        <p class="hint">100% local offline execution (after one-time setup) · Blind Duolingo TEST evaluated once &amp; frozen.</p>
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
      } else {
        appState.selectedTopics.add(id);
      }
      renderOnboarding();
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
      const icon = s.state === 'done' ? '✓' : (s.state === 'now' ? '●' : '○');
      return `
        <div class="slot-pill ${esc(s.state)}">
          <span>${icon} #${s.position} ${esc(m.short)}</span>
          <span>${esc(s.category)}</span>
        </div>`;
    }).join('');
    slotHtml = `
      <div class="panel">
        <h2>Round Plan (6 Slots)</h2>
        <p class="small-copy">${sess.round_plan.text}W · ${sess.round_plan.listen}L · ${sess.round_plan.speak}S · ${sess.round_plan.visual}V | ${sess.round_plan.review}R / ${sess.round_plan.new}N</p>
        <div class="slot-list">${items}</div>
      </div>`;
  }

  const modeBars = [
    ['Write', modes.text],
    ['Listen', modes.listen],
    ['Speak', modes.speak],
    ['Visual', modes.visual],
  ].map(([lbl, st]) => {
    const r = st && st.rate !== null && st.rate !== undefined ? Math.round(st.rate * 100) : 0;
    const sub = st && st.count ? `${st.correct}/${st.count} (${r}%)` : '0 attempts';
    return `
      <div class="mode-stat">
        <div><span>${lbl}</span><span>${sub}</span></div>
        <div class="mini-bar"><i style="width:${r}%"></i></div>
      </div>`;
  }).join('');

  return `
    <aside class="tracking">
      ${slotHtml}
      <div class="panel">
        <h2>Provisional Group</h2>
        <div class="profile-label">G${prof.group.number} · ${esc(prof.group.title)}</div>
        <p class="small-copy">Confidence: <strong>${pct(prof.confidence)}</strong> · Adaptive hint only</p>
        ${modeBars}
      </div>
      <div class="panel">
        <h2>Active Topics</h2>
        <div class="topic-tags">${data.learner.topics.map((t) => `<span>${esc(topicTitle(t))}</span>`).join('')}</div>
        ${data.mastery ? `<p class="small-copy">Words: ${data.mastery.counts.mastered} mastered · ${data.mastery.counts.learning} learning · ${data.mastery.counts.due} due · ${data.mastery.counts.new} new</p>` : ''}
        ${data.learner.interest ? `
          <h2 style="margin-top:14px">Your Interests</h2>
          <p class="small-copy">From ${esc((data.learner.interest.modalities || []).map((m) => ({ text_voice: 'chat', visual: 'pictures', in_practice: 'your answers' }[m] || m)).join(' + '))}. Words from your favourite topics get a small priority boost.</p>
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
  return `
    <div class="panel question-card">
      <div class="badge-row">
        <span class="badge new">${intro.relearn ? 'Introduction Card · Let\'s look again' : 'Introduction Card · First Encounter'}</span>
        <span class="badge">${esc(intro.topic)}</span>
        <span class="badge">Prompt ${sess.position + 1} of ${sess.total}</span>
      </div>
      <h2>${intro.relearn ? 'This word was missed a few times in a row — here it is again' : 'Meet your new Spanish word before practice'}</h2>
      <div class="intro-grid">
        <div class="intro-visual"><img src="${esc(intro.image)}" alt="${esc(intro.english)}"></div>
        <div>
          <p class="intro-word">${esc(intro.spanish)}</p>
          <p class="intro-en">${esc(intro.english)}</p>
          <button type="button" class="play-button" id="intro-play-btn"><span class="speaker">🔊</span> Play Spanish Audio</button>
          <div class="example-sentence">
            <strong>${esc(intro.example_es)}</strong><br>
            <small>${esc(intro.example_en)}</small>
          </div>
        </div>
      </div>
      <button type="button" class="primary-button" id="intro-continue-btn">Continue to Practice Prompt</button>
    </div>`;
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
    <div class="prediction-card">
      <div class="prediction-heading">
        <div>
          <span class="eyebrow">HistGBDT Recall Forecast + Extended HLR + Multi-Task ML</span>
          <p style="margin:0;font-size:13.5px;color:#315960">${esc(p.reason)}</p>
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
        <summary>Inspect 4-Model Committee, DAS3H windows &amp; Kademe 2 utility breakdown</summary>
        <div class="trace-cols">
          <dl>
            <dt>Reference / Ling Prior</dt><dd>${pct(p.ref_difficulty)} / ${pct(ling.predicted_cold_start_acc)}</dd>
            <dt>4-Model Committee (HGB/MLP/RF/HLR)</dt><dd>${pct(com.p_hist_gbdt)} · ${pct(com.p_mlp)} · ${pct(com.p_rf)} · ${pct(com.p_hlr)}</dd>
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
    <div class="time-warp-bar">
      <strong>${sandboxed ? 'Demo Sandbox Active' : 'Demo Time Simulation'} (${esc(offsetLabel)}):</strong>
      <button type="button" class="warp-btn" data-days="0.0416667">+1h</button>
      <button type="button" class="warp-btn" data-days="1">+1d</button>
      <button type="button" class="warp-btn" data-days="7">+7d</button>
      <button type="button" class="warp-btn" data-days="14">+14d</button>
      <button type="button" class="warp-btn" data-days="30">+30d</button>
      <button type="button" class="warp-btn" data-days="90">+90d</button>
      ${sandboxed ? '<button type="button" class="warp-btn" id="warp-reset-btn">Exit Demo &amp; Reset</button>' : ''}
      ${isNewWord ? '<small class="small-copy" style="width:100%;margin:2px 0 0;color:#78350f">New unseen word (First encounter) — time simulation accelerates decay on previously seen Review words.</small>' : ''}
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
      <strong>Unlocked Hints (${hint.level}/${hint.max_level})</strong>
      <ul>${items.map((it) => `<li><span class="hint-tag">${esc(it.label)}:</span> ${esc(it.text)}</li>`).join('')}</ul>
      <small class="small-copy" style="display:block;margin-top:4px;color:#92400e">${q.mode === 'speak'
        ? 'Pronunciation tip only — it does not show the word, so a pass still counts as unaided.'
        : 'Hint active — logged separately as assisted practice (neither a pass nor a miss); LexiPath schedules an unassisted check later.'}</small>
    </div>` : '';

  return `
    ${hintBoxHtml}
    <div class="support-actions">
      <button type="button" class="secondary-button" id="hint-btn" ${maxed ? 'disabled' : ''}>
        💡 ${maxed ? `All Hints Used (${hint.level}/${hint.max_level})` : `Hint (${hint.level}/${hint.max_level})`}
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
      <h2>Translate into Spanish</h2>
      <p class="topic-line">Topic: ${esc(q.topic)} · Written recall task</p>
      <div class="word-cue">${esc(q.prompt)}</div>
      <form class="answer-form" id="answer-form">
        <div class="accent-bar">${SPANISH_ACCENTS.map((ch) => `<button type="button" class="accent-key" data-ch="${esc(ch)}">${esc(ch)}</button>`).join('')}</div>
        <label class="answer-label" for="answer-input">Your Spanish answer:</label>
        <input id="answer-input" class="answer-input" type="text" autocomplete="off" autofocus placeholder="Type Spanish word...">
        <button type="submit" class="primary-button">Submit Answer</button>
      </form>`;
  } else if (q.mode === 'listen') {
    interactionHtml = `
      <h2>Listen carefully and type the Spanish word</h2>
      <p class="topic-line">Topic: ${esc(q.topic)} · Audio discrimination task</p>
      <div class="audio-area">
        <button type="button" class="play-button" id="play-q-audio"><span class="speaker">🔊</span> Play Spanish Pronunciation</button>
        <span class="audio-note">Replay as many times as you need before typing.</span>
      </div>
      <form class="answer-form" id="answer-form">
        <div class="accent-bar">${SPANISH_ACCENTS.map((ch) => `<button type="button" class="accent-key" data-ch="${esc(ch)}">${esc(ch)}</button>`).join('')}</div>
        <label class="answer-label" for="answer-input">Heard Spanish word:</label>
        <input id="answer-input" class="answer-input" type="text" autocomplete="off" autofocus placeholder="Type what you heard...">
        <button type="submit" class="primary-button">Submit Answer</button>
      </form>`;
  } else if (q.mode === 'speak') {
    const st = q.speak_target || {};
    const sp = q.speak_state || { tries: 0, can_skip: false, last_pronunciation: null };
    let retryBanner = '';
    if (sp.last_pronunciation) {
      const lp = sp.last_pronunciation;
      retryBanner = `
        <div class="speak-retry-banner">
          <strong>Attempt #${sp.tries} needs another try</strong>
          <p style="margin:6px 0;font-size:13.5px">${esc(lp.feedback)} · ASR heard: <code>${esc(lp.transcript || '—')}</code> (${pct(lp.pronunciation_score)} combined · Whisper ${pct(lp.transcript_score)} · DTW ${pct(lp.acoustic_score)})</p>
          <p class="small-copy" style="margin:0;color:#831843">Listen to <strong>Hear Model</strong> and try speaking again until you pass${sp.can_skip ? ', or click Move on below.' : '.'}</p>
          ${sp.can_skip ? `<button type="button" class="secondary-button" id="speak-skip-btn" style="margin-top:10px">Move on (after ${sp.tries} tries)</button>` : ''}
        </div>`;
    }
    interactionHtml = `
      <h2>Speak the Spanish word aloud</h2>
      <p class="topic-line">Topic: ${esc(q.topic)} · Evaluated offline by faster-whisper (es) + MFCC-DTW</p>
      <div class="speak-card">
        <p style="margin:0;font-size:14px;color:#831843">Meaning: <strong>${esc(st.english)}</strong></p>
        <p class="speak-prompt-word">${esc(st.article ? `${st.article} ${st.spanish}` : st.spanish)}</p>
        <div class="mic-controls">
          <button type="button" class="play-button" id="play-q-audio"><span class="speaker">🔊</span> Hear Model</button>
          <button type="button" class="record-btn" id="mic-record-btn">🎙 Start Recording</button>
          <button type="button" class="secondary-button" id="mic-stop-btn" hidden>⏹ Stop &amp; Score</button>
        </div>
        <div class="speak-status" id="mic-status">Click "Start Recording", say "${esc(st.spanish)}", then stop to score locally.</div>
      </div>
      ${retryBanner}
      <details class="prediction-details">
        <summary>No microphone available? Record typed spelling check (not counted as speaking pass)</summary>
        <form class="answer-form" id="answer-form">
          <input id="answer-input" class="answer-input" type="text" autocomplete="off" placeholder="Type Spanish spelling check...">
          <button type="submit" class="secondary-button" style="margin-top:10px;width:100%">Record Typed Spelling Fallback</button>
        </form>
      </details>`;
  } else if (q.mode === 'visual') {
    const opts = q.visual_options || [];
    interactionHtml = `
      <h2>Select the illustration that matches the Spanish word</h2>
      <p class="topic-line">Topic: ${esc(q.topic)} · Hard-negative distractors picked via 359-D CV Cosine k-NN</p>
      <div class="word-cue">${esc(q.prompt)}</div>
      <div class="audio-area" style="margin:12px 0;padding:12px">
        <button type="button" class="play-button" id="play-q-audio"><span class="speaker">🔊</span> Hear Spanish Word</button>
      </div>
      <div class="visual-grid-4">
        ${opts.map((o) => `
          <button type="button" class="visual-choice-btn${o.eliminated ? ' eliminated' : ''}" data-opt-key="${esc(o.option_key)}" ${o.eliminated ? 'disabled' : ''}>
            <img src="${esc(o.image)}" alt="Visual candidate">
            <small>${o.eliminated ? 'Eliminated (50/50)' : 'Select Card'}</small>
          </button>`).join('')}
      </div>`;
  }

  return `
    ${renderTimeWarpBar(data)}
    <div class="panel question-card">
      <div class="badge-row">
        <span class="badge ${esc(meta.cls)}">${esc(meta.label)}</span>
        <span class="badge ${q.category === 'new' ? 'new' : ''}">${esc(q.category)}</span>
        ${hasVisualPriority ? '<span class="badge priority">Visual Queue · +0.35 Priority</span>' : ''}
        ${simOffset > 0 ? '<span class="badge sim">Simulated Clock Active</span>' : ''}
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
  let titleText = ok ? 'Correct!' : 'Keep practicing this word';
  let statusNoteHtml = '';
  if (retriedPass) {
    titleText = `Pronunciation mastered on attempt #${f.speak_tries || 2}!`;
    statusNoteHtml = '<div class="hint-banner">Logged as a first-attempt miss (0) in ML history for honest review scheduling while letting you finish once pronounced correctly.</div>';
  } else if (assistedPass) {
    titleText = 'Correct (with hint)';
    statusNoteHtml = '<div class="hint-banner">Logged separately as assisted practice (does not add a fake miss to SLAM history); LexiPath schedules an unassisted check later.</div>';
  } else if (typedFallback) {
    titleText = 'Typed spelling fallback recorded (not counted as speaking pass)';
    statusNoteHtml = `<div class="hint-banner">${f.typed_fallback_matched ? 'Spelling matched cleanly, but typed fallbacks without microphone audio are not logged as a spoken pass or Text/Listen SLAM history.' : 'Typed fallback did not match the target spelling and is not counted as a spoken pass.'}</div>`;
  } else if (skipped) {
    titleText = "Skipped — let's review this word";
  }

  const hintHtml = f.spelling_hint ? `<div class="hint-banner">${esc(f.spelling_hint.text)}</div>` : '';
  let pronHtml = '';
  if (f.pronunciation) {
    const pr = f.pronunciation;
    pronHtml = `
      <div class="pronunciation-card">
        <strong>Pronunciation Score Breakdown</strong>
        <p style="margin:6px 0;font-size:14px">${esc(pr.feedback)} · ASR heard: <code>${esc(pr.transcript || '—')}</code></p>
        <div class="pronunciation-scores">
          <div class="pron-stat"><strong>${pct(pr.pronunciation_score)}</strong><small>Combined Score</small></div>
          <div class="pron-stat"><strong>${pct(pr.transcript_score)}</strong><small>Whisper ASR Match</small></div>
          <div class="pron-stat"><strong>${pct(pr.acoustic_score)}</strong><small>MFCC-DTW Acoustic</small></div>
        </div>
      </div>`;
  }

  const bef = f.history_update?.before?.word || { count: 0, correct: 0 };
  const aft = f.history_update?.after?.word || { count: 0, correct: 0 };
  const slamNote = f.slam_history_updated === false ? 'Unchanged (non-SLAM modality separated)' : 'Updated causally for next step';

  return `
    <div class="panel question-card">
      <div class="feedback-symbol ${symbolCls}">${symbolChar}</div>
      <h2 class="feedback-title">${esc(titleText)}</h2>
      <p class="submitted">Your response: <strong>${esc(f.submitted)}</strong></p>
      ${statusNoteHtml}
      ${hintHtml}
      ${pronHtml}
      <p class="expected-word">${esc(f.expected_with_article || f.expected)}</p>
      <p class="translation">${esc(f.english || '')}</p>
      <button type="button" class="play-button" id="play-fb-audio"><span class="speaker">🔊</span> Listen to Native Spanish</button>
      <div class="example-sentence">
        <strong>${esc(f.example)}</strong><br>
        ${f.example_en ? `<small>${esc(f.example_en)}</small>` : ''}
      </div>
      ${f.deferred ? '<p class="hint-banner">Deferred for the rest of this round (2 misses on the same item) so you can revisit it smoothly next round.</p>' : ''}
      <div class="history-update">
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
          <button type="button" class="secondary-button" data-interest-like="1">👍 Yes, more please</button>
          <button type="button" class="secondary-button" data-interest-like="0">👎 Not really</button>
        </div>` : ''}
      <div class="action-row">
        <button type="button" class="primary-button" id="next-step-btn">${f.last_question ? 'View Round Analytics →' : 'Next Prompt →'}</button>
      </div>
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
      <div class="panel" style="margin-top:20px">
        <h2>Post-Round CV Visual Discrimination</h2>
        <p class="hint">${esc(v.reason)}</p>
        <p style="font-size:18px;margin:10px 0">Which card matches <strong>${esc(v.prompt)}</strong>? ${v.audio ? '<button type="button" class="play-button" id="play-vis-audio" style="margin-left:10px;padding:6px 12px;font-size:13.5px"><span class="speaker">🔊</span> Hear Word</button>' : ''}</p>
        <div class="visual-grid-4">
          ${v.options.map((o) => `
            <button type="button" class="visual-choice-btn" data-vis-id="${esc(o.id)}" ${v.answered ? 'disabled' : ''}>
              <img src="${esc(o.image)}" alt="">
              <small>${v.answered && o.id === v.expected ? `✓ ${esc(v.target_word)}${v.english ? ` (${esc(v.english)})` : ''}` : 'Choose'}</small>
            </button>`).join('')}
        </div>
        ${v.answered ? `<p class="${v.correct ? 'result-ok' : 'result-error'}">${v.correct ? `Correct! "${esc(v.target_word)}" (${esc(v.english || '')}) needs no extra review for now.` : `Expected "${esc(v.target_word)}" (${esc(v.english || '')}). Queued (+0.35 bonus) for reinforcement.`} Example: ${esc(v.example)}</p>` : ''}
      </div>`;
  } else if (!diagNeeded) {
    visualSection = `
      <div class="action-row" style="margin-top:16px">
        <button type="button" class="secondary-button" id="open-visual-btn">Launch Extra CV Visual Practice on Missed Words</button>
      </div>`;
  }

  return `
    <div class="panel">
      <div class="summary-intro">
        <div>
          <p class="eyebrow">${sess.kind === 'diagnostic' ? '12-Question Diagnostic Complete' : `Practice Round ${sess.round_number} Complete`}</p>
          <h1>${esc(data.learner.name)}'s Adaptive Analytics</h1>
          <p class="hint">${esc(prog.guidance.text)}</p>
        </div>
        <div class="score-large">${sess.correct}/${sess.total}<small>${sess.helped ? `+${sess.helped} with help · ` : ''}${prog.total} recall answers (${pct(prog.rate)} accuracy; answers right after an intro card or with help not counted)</small></div>
      </div>
      <div class="action-row">
        <button type="button" class="primary-button" id="start-next-round-btn">${sess.kind === 'diagnostic' ? 'Start Adaptive Practice Round 1 (6 Slots)' : `Start Practice Round ${sess.round_number + 1}`}</button>
        <a class="secondary-button" href="/api/learners/${encodeURIComponent(data.learner.id)}/export">Export Learner JSON</a>
      </div>
    </div>

    <div class="summary-grid">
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

    <div class="summary-grid">
      <div class="panel">
        <h2>Cumulative Accuracy Trajectory</h2>
        ${cumulativeChartSvg(prog.chart)}
      </div>
      <div class="panel">
        <h2>Recent Attempts</h2>
        <ul class="recent-list">
          ${prog.recent.map((r) => `
            <li>
              <span><strong>${esc(r.word)}</strong> (${esc(MODE_META[r.format]?.short || r.format)}) ${r.time_simulated ? '<span class="badge sim">Sim Clock</span>' : ''}</span>
              <span class="${r.correct ? 'result-ok' : (r.helped ? '' : 'result-error')}">${r.correct ? 'Correct' : (r.helped ? 'With help' : 'Missed')}${r.after_intro ? ' · after intro card' : ''}</span>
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
          showError('Browser microphone capture unavailable; use the typed fallback below.');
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
            statusEl.textContent = 'Evaluating speech locally with faster-whisper + MFCC-DTW...';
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
          statusEl.textContent = 'Recording... speak clearly into your microphone, then click Stop & Score.';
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
        appState.data = await apiJson(`/api/learners/${encodeURIComponent(data.learner.id)}/round`, { method: 'POST', body: '{}' });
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
      const flag = missing.length ? `<sup class="chip-missing">${missing.map((k) => (MODE_META[k]?.short || k)[0]).join('')}</sup>` : '';
      return `<span class="word-chip ${meta.cls}" title="${esc(tip)}">${esc(w.spanish)}${flag}</span>`;
    }).join('');
    return `
      <div class="wordmap-topic">
        <div class="wordmap-head"><strong>${esc(topicTitle(t))}</strong><small>${st.mastered || 0}/${st.total || 0} mastered</small></div>
        <div class="wordmap-chips">${chips}</div>
      </div>`;
  }).join('');
  const legend = Object.entries(STATUS_META).map(([k, v]) => `<span class="word-chip ${v.cls}">${esc(v.label)} · ${m.counts[k] || 0}</span>`).join('');
  return `
    <div class="panel wordmap" style="margin-top:20px">
      <h2>Your Word Map</h2>
      <p class="small-copy">Status from the recall model right now: mastered = passed separately in Writing and Listening (last answer in each correct), at least 2 correct answers and a predicted recall of 80%+ one week from now; a small W or L on a word marks the mode it still needs; review due = predicted recall under 70% now.</p>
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
        <p>You have mastered half of ${esc(t.because_of.join(', '))}. ${t.interest ? `Based on your interests, ` : ''}I suggest adding <strong>${esc(t.title)}</strong>.</p>
      </div>
      <button type="button" class="primary-button" id="add-topic-btn" data-topic="${esc(t.topic)}">Add ${esc(t.title)}</button>
    </div>`;
}

function wireProgressExtras(data) {
  document.getElementById('welcome-dismiss')?.addEventListener('click', () => {
    const card = document.querySelector('[data-welcome-key]');
    if (card) appState.welcomeSeen.add(card.getAttribute('data-welcome-key'));
    renderTutor();
  });
  document.getElementById('add-topic-btn')?.addEventListener('click', async (e) => {
    if (appState.busy) return;
    appState.busy = true;
    try {
      appState.data = await apiJson(`/api/learners/${encodeURIComponent(data.learner.id)}/topics`, {
        method: 'POST',
        body: JSON.stringify({ add: e.currentTarget.getAttribute('data-topic') }),
      });
      renderTutor();
    } catch (err) { showError(err.message); }
    finally { appState.busy = false; }
  });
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
    return;
  }

  const pctProg = Math.round((sess.position / Math.max(1, sess.total)) * 100);
  const titleText = sess.kind === 'diagnostic' ? 'Baseline Diagnostic' : `Adaptive Practice Round ${sess.round_number}`;
  const mainBody = data.stage === 'intro'
    ? renderIntroCard(data)
    : (data.stage === 'feedback' ? renderFeedbackCard(data) : renderQuestionCard(data));

  screen.innerHTML = `
    <div class="section-heading">
      <div>
        <p class="eyebrow">${esc(data.learner.name)} · English → Spanish</p>
        <h1>${esc(titleText)}</h1>
      </div>
      <span class="counter">Prompt ${Math.min(sess.total, sess.position + 1)} / ${sess.total}</span>
    </div>
    <div class="progress-track"><div class="progress-fill" style="width:${pctProg}%"></div></div>
    ${data.notice ? `<div class="hint-banner">${esc(data.notice)}</div>` : ''}
    ${welcomeBackHtml(data)}
    ${data.stage === 'question' && sess.position === 0 ? topicSuggestionHtml(data) : ''}
    <div class="question-layout">
      <div>${mainBody}</div>
      ${renderSidebarPanel(data)}
    </div>`;

  wireTutorEvents(data);
  wireProgressExtras(data);
}

async function openHowItWorks() {
  appState.view = 'how';
  syncNavButtons();
  setSidebarStep(null, []);
  const screen = document.getElementById('screen');
  screen.innerHTML = '<div class="loading">Loading benchmark metrics and architecture diagrams…</div>';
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
        <img src="${esc(d.svg_url)}" alt="${esc(d.title)}" loading="lazy">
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
  } catch (err) {
    showError(err.message);
  }
}

async function boot() {
  document.getElementById('how-button').addEventListener('click', openHowItWorks);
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
