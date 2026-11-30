/* VIAM Arm Control - dashboard client.
 *
 * Everything live arrives over one WebSocket (/ws) as JSON events from ui/server.py;
 * the cameras are MJPEG streams (/stream/<name>) shown in plain <img> tags.
 */
'use strict';

/* ------------------------------------------------------------------ helpers */
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const lerp = (a, b, t) => a + (b - a) * t;
const ease = (dt, rate) => 1 - Math.exp(-dt * rate);
const cap = s => s ? s[0].toUpperCase() + s.slice(1) : '';
const clock = t => new Date(t * 1000).toLocaleTimeString([], { hour12: false });
const fmt = v => typeof v === 'number' ? String(Math.abs(v) >= 100 ? Math.round(v) : Math.round(v * 10) / 10) : String(v);
const nearBottom = (node, px = 140) => node.scrollHeight - node.scrollTop - node.clientHeight < px;
const store = {
  get(key, fallback) { try { return localStorage.getItem(key) ?? fallback; } catch { return fallback; } },
  set(key, value) { try { localStorage.setItem(key, value); } catch { /* private mode */ } },
};
function el(html) {
  const t = document.createElement('template');
  t.innerHTML = html.trim();
  return t.content.firstElementChild;
}
function hexA(hex, a) {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${n >> 16},${(n >> 8) & 255},${n & 255},${a})`;
}

const svg = body => `<svg viewBox="0 0 24 24">${body}</svg>`;
const I = {
  mic: svg('<path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><path d="M12 19v3"/>'),
  keyboard: svg('<rect x="2" y="5" width="20" height="14" rx="2"/><path d="M6 9h.01M10 9h.01M14 9h.01M18 9h.01M6 13h.01M18 13h.01M8 17h8"/>'),
  speaker: svg('<path d="M11 5 6 9H2v6h4l5 4V5z"/><path d="M15.5 8.5a5 5 0 0 1 0 7"/><path d="M19 5a10 10 0 0 1 0 14"/>'),
  muted: svg('<path d="M11 5 6 9H2v6h4l5 4V5z"/><path d="m22 9-6 6M16 9l6 6"/>'),
  eye: svg('<path d="M2 12s3-7 10-7 10 7 10 7-3 7-10 7-10-7-10-7Z"/><circle cx="12" cy="12" r="3"/>'),
  camera: svg('<path d="M14.5 4h-5L7 7H4a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V9a2 2 0 0 0-2-2h-3l-2.5-3z"/><circle cx="12" cy="13" r="3"/>'),
  swap: svg('<path d="M8 3 4 7l4 4"/><path d="M4 7h16"/><path d="m16 21 4-4-4-4"/><path d="M20 17H4"/>'),
  expand: svg('<path d="M8 3H5a2 2 0 0 0-2 2v3M21 8V5a2 2 0 0 0-2-2h-3M3 16v3a2 2 0 0 0 2 2h3M16 21h3a2 2 0 0 0 2-2v-3"/>'),
  scan: svg('<path d="M3 7V5a2 2 0 0 1 2-2h2M17 3h2a2 2 0 0 1 2 2v2M21 17v2a2 2 0 0 1-2 2h-2M7 21H5a2 2 0 0 1-2-2v-2"/><path d="M7 12h10"/>'),
  search: svg('<circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/>'),
  crosshair: svg('<circle cx="12" cy="12" r="9"/><path d="M22 12h-4M6 12H2M12 6V2M12 22v-4"/>'),
  move: svg('<path d="m5 9-3 3 3 3M9 5l3-3 3 3M15 19l-3 3-3-3M19 9l3 3-3 3M2 12h20M12 2v20"/>'),
  home: svg('<path d="m3 10 9-7 9 7v10a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/><path d="M9 22V12h6v10"/>'),
  gripOpen: svg('<path d="M5 3v6l3.5 4.5M19 3v6l-3.5 4.5M8.5 13.5h7M12 13.5V21"/>'),
  gripClose: svg('<path d="M9 3v6l1.5 4.5M15 3v6l-1.5 4.5M10.5 13.5h3M12 13.5V21"/>'),
  stop: svg('<rect x="6" y="6" width="12" height="12" rx="2"/>'),
  pick: svg('<path d="m8 8 4-4 4 4M12 4v11M4 20h16"/>'),
  place: svg('<path d="M12 3v12M8 11l4 4 4-4M4 20h16"/>'),
  stack: svg('<rect x="4" y="15" width="16" height="5" rx="1"/><rect x="6" y="9" width="12" height="5" rx="1"/><rect x="8" y="3" width="8" height="5" rx="1"/>'),
  drawer: svg('<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M3 12h18M10 8h4M10 16h4"/>'),
  tool: svg('<path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.8-3.8a6 6 0 0 1-7.9 7.9l-6.9 6.9a2.1 2.1 0 0 1-3-3l6.9-6.9a6 6 0 0 1 7.9-7.9z"/>'),
  check: svg('<path d="M20 6 9 17l-5-5"/>'),
  x: svg('<path d="M18 6 6 18M6 6l12 12"/>'),
  alert: svg('<path d="m21.7 18-8-14a2 2 0 0 0-3.5 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.7-3"/><path d="M12 9v4M12 17h.01"/>'),
  info: svg('<circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/>'),
};
const TOOL_ICONS = {
  scan_scene: I.scan, find_objects: I.search, get_arm_position: I.crosshair,
  move_arm_to: I.move, move_arm_by: I.move, home_pos: I.home,
  open_gripper: I.gripOpen, close_gripper: I.gripClose, stop_robot: I.stop,
  pick_object: I.pick, place_object: I.place, stack_objects: I.stack,
  open_drawer: I.drawer, close_drawer: I.drawer, put_in_drawer: I.place, sort_into_drawers: I.drawer,
};
const OBJ_COLORS = { red: '#ff4d5e', orange: '#ff9f43', yellow: '#ffd93d', green: '#3ee67a', blue: '#4da3ff', purple: '#b57bff' };
const SHAPES = {
  circle: '<circle cx="16" cy="16" r="11"/>',
  square: '<rect x="5.5" y="5.5" width="21" height="21" rx="2.5"/>',
  rectangle: '<rect x="3" y="9" width="26" height="14" rx="2.5"/>',
  triangle: '<path d="M16 4 29 27H3z"/>',
  other: '<path d="M16 3.5 27 10v12L16 28.5 5 22V10z"/>',
};
// the AI's scan (tools.py) names shapes in 3D
Object.assign(SHAPES, { cube: SHAPES.square, cuboid: SHAPES.rectangle, cylinder: SHAPES.circle, polygon: SHAPES.other });
const PROVIDERS = { opencode: 'OpenCode', gemini: 'Gemini', claude: 'Claude' };
const STATES = {
  idle:         { label: 'Ready',        rgb: [54, 226, 195],  energy: 0.22, speed: 0.6 },
  listening:    { label: 'Listening',    rgb: [77, 163, 255],  energy: 0.3,  speed: 0.9 },
  recording:    { label: 'Hearing you',  rgb: [110, 186, 255], energy: 0.45, speed: 1.2 },
  transcribing: { label: 'Transcribing', rgb: [77, 163, 255],  energy: 0.4,  speed: 1.7 },
  thinking:     { label: 'Thinking',     rgb: [139, 123, 255], energy: 0.5,  speed: 1.9 },
  acting:       { label: 'Working',      rgb: [255, 181, 71],  energy: 0.65, speed: 1.4 },
  speaking:     { label: 'Speaking',     rgb: [61, 220, 132],  energy: 0.55, speed: 1.1 },
};

/* ------------------------------------------------------------------ state */
const S = {
  ready: false,
  status: null,
  state: 'idle',
  tasks: [],
  cameras: [],
  cams: {},
  limits: null,
  maxMove: null,
  pose: null,
  trail: [],
  gripper: null,
  scene: null,          // last AI / manual scan
  live: null,           // latest live detections
  pinnedUntil: 0,       // show a fresh scan instead of live detections until then
  levelTarget: 0,
  level: 0,
  hover: null,
  lastTool: null,
  toolNodes: new Map(),
  logs: [],
  unread: 0,
  consoleOpen: store.get('console', '0') === '1',
  layout: store.get('layout', 'split'),
  main: store.get('main', null),
  tiles: new Map(),
  sceneSig: '',
};

/* ------------------------------------------------------------------ connection */
let ws = null;
let retries = 0;

function connect() {
  ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws`);
  ws.onopen = () => { retries = 0; };
  ws.onmessage = event => {
    let msg;
    try { msg = JSON.parse(event.data); } catch { return; }
    const handler = HANDLERS[msg.type];
    if (handler) handler(msg);
  };
  ws.onclose = () => {
    if (S.ready) $('#conn-banner').hidden = false;
    setTimeout(connect, Math.min(5000, 500 * 2 ** retries++));
  };
}

function send(type, data = {}) {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ type, ...data }));
    return true;
  }
  toast('warn', 'Not connected to the dashboard server.');
  return false;
}

const HANDLERS = {
  hello(m) {
    S.ready = true;
    S.status = m.status;
    S.tasks = m.tasks || [];
    S.cameras = m.cameras || [];
    S.cams = m.cams || {};
    S.limits = m.limits;
    S.maxMove = m.max_move;
    S.scene = m.scene;
    S.pinnedUntil = 0;
    S.gripper = m.gripper;
    S.trail = [];
    S.toolNodes.clear();
    buildFeeds();
    buildMap();
    renderQuick(m.quick || []);
    renderStatus();
    renderCams();
    renderGripper();
    if (m.pose) setPose(m.pose);
    clearTranscript();
    for (const e of m.history || []) addEvent(e, false);
    scrollTranscript(false);
    S.logs = [];
    for (const l of m.logs || []) addLog(l, false);
    renderConsole();
    setState(m.state || 'idle');
    renderScene();
    $('#conn-banner').hidden = true;
    const splash = $('#splash');
    if (!splash.hidden) {
      splash.classList.add('gone');
      setTimeout(() => { splash.hidden = true; }, 600);
    }
  },
  status(m) { S.status = m.status; renderStatus(); },
  state(m) { setState(m.state); },
  user: m => addEvent(m),
  say: m => addEvent(m),
  task: m => addEvent(m),
  system: m => addEvent(m),
  tool_start(m) { S.lastTool = m.name; addEvent(m); flashSkill(m.name); renderStateText(); },
  tool_end: m => addEvent(m),
  cleared() { clearTranscript(); },
  notice(m) { toast(m.level, m.text); },
  estop() { flashStop(); },
  scene(m) {
    S.scene = m.scene;
    S.pinnedUntil = Date.now() / 1000 + 8;
    if (!m.scene.simulated) sweep();
    renderScene();
  },
  detections(m) {
    S.live = m.objects && m.size ? m : null;
    renderScene();
  },
  pose(m) { setPose(m.pose); },
  gripper(m) { S.gripper = m.gripper; renderGripper(); },
  cams(m) { S.cams = m.cams; renderCams(); },
  level(m) {
    const threshold = m.threshold || 300;
    S.levelTarget = clamp(m.level / (threshold * 2.5), 0, 1);
  },
  log(m) { addLog(m); },
};

/* ------------------------------------------------------------------ status bar */
function pill(name, state, value, detail) {
  const p = $(`.pill[data-pill="${name}"]`);
  p.dataset.state = state;
  $('.pill-v', p).textContent = value;
  p.title = detail || '';
  p.dataset.detail = detail || '';
}

function renderStatus() {
  const st = S.status;
  if (!st) return;
  document.body.dataset.mode = st.mode;

  const robot = st.robot.state;
  pill('robot', robot === 'ready' ? 'ready' : robot === 'error' ? 'error' : 'busy',
    robot === 'ready' ? cap(st.mode) : robot === 'error' ? 'Error' : 'Connecting…',
    `${st.address}\n${st.robot.detail || ''}`.trim());

  const brain = st.brain.state;
  pill('brain', brain === 'ready' ? 'ready' : brain === 'error' ? 'error' : 'busy',
    brain === 'ready' ? PROVIDERS[st.provider] : brain === 'error' ? 'Error' : brain === 'waiting' ? 'Waiting' : 'Starting…',
    st.brain.detail || st.model);

  const stt = st.stt.state;
  pill('voice', stt === 'ready' ? 'ready' : stt === 'error' ? 'error' : stt === 'off' ? 'off' : 'busy',
    stt === 'ready' ? 'Whisper' : stt === 'error' ? 'Unavailable' : stt === 'off' ? 'Off' : 'Loading…',
    st.stt.detail);

  for (const b of $$('#mode-seg button')) {
    b.classList.toggle('on', b.dataset.mode === st.mode);
    b.disabled = st.switching;
  }
  for (const b of $$('#provider-seg button')) {
    b.classList.toggle('on', b.dataset.provider === st.provider);
    b.disabled = st.switching;
  }
  $('#addr').textContent = st.address || '';

  const voice = $('#voice-out');
  voice.innerHTML = st.tts.on ? I.speaker : I.muted;
  voice.classList.toggle('off', !st.tts.on);
  voice.title = st.tts.on ? `Voice replies on (${st.tts.engine || 'loading'}) - click to mute` : 'Voice replies muted - click to unmute';
  $('#handsfree').checked = st.handsfree;
  $('#detect').checked = st.detect_live;
  for (const b of $$('.ft[data-act="detect"]')) b.classList.toggle('on', st.detect_live);
  $('#mic').classList.toggle('disabled', stt !== 'ready');
  $('#send').disabled = st.busy;
  $('#input').placeholder = st.busy ? 'Working on it… (Esc stops everything)' : 'Tell the robot what to do…';

  renderTasks();
  renderAlert();
  renderStateText();
  renderScene();
}

function renderAlert() {
  const st = S.status;
  const box = $('#alert');
  let html = '';
  if (st.robot.state === 'error') {
    html = `<b>Can't reach the robot (${esc(st.mode)} mode)</b>Switch to Offline to try things without the arm.<code>${esc(st.robot.detail)}</code>`;
  } else if (st.brain.state === 'error') {
    html = `<b>${esc(PROVIDERS[st.provider])} couldn't start</b>Fix this and pick the brain again in the top bar.<code>${esc(st.brain.detail)}</code>`;
  }
  box.innerHTML = html;
  box.hidden = !html;
}

function renderTasks() {
  const active = S.status?.task;
  $('#tasks').innerHTML = S.tasks.map(t =>
    `<span class="task${t.name === active ? ' on' : ''}" title="${esc(t.description)}">${esc(t.name)}</span>`).join('');
  const task = S.tasks.find(t => t.name === active);
  $('#skills').innerHTML = !task ? '' : task.tools.length
    ? task.tools.map(n => `<span class="skill" data-tool="${esc(n)}">${esc(n)}</span>`).join('')
    : '<span class="muted">Conversation only, no robot tools in this task</span>';
}

function flashSkill(name) {
  const chip = $(`.skill[data-tool="${CSS.escape(name)}"]`);
  if (!chip) return;
  chip.classList.add('hit');
  setTimeout(() => chip.classList.remove('hit'), 1400);
}

/* ------------------------------------------------------------------ assistant state */
function setState(state) {
  S.state = STATES[state] ? state : 'idle';
  const rgb = STATES[S.state].rgb.join(', ');
  document.documentElement.style.setProperty('--state-rgb', rgb);
  const listening = ['listening', 'recording', 'transcribing'].includes(S.state);
  $('#mic').classList.toggle('active', listening);
  $('#mic').classList.toggle('rec', S.state === 'recording');
  $('#typing').hidden = S.state !== 'thinking';
  if (S.state === 'thinking') moveTypingToEnd();
  renderStateText();
}

function renderStateText() {
  const st = S.status;
  const hints = {
    idle: st?.handsfree ? 'Hands-free is on, just start talking' : 'Press Space or tap the mic to talk',
    listening: 'Go ahead, I’m listening',
    recording: 'I’ll stop when you pause',
    transcribing: 'Turning your words into text',
    thinking: `Working out what to do${st?.task ? ` · ${st.task}` : ''}`,
    acting: S.lastTool ? S.lastTool.replaceAll('_', ' ') : 'Running a tool',
    speaking: st?.tts.on ? 'Replying out loud' : 'Replying',
  };
  $('#state-label').textContent = STATES[S.state].label;
  $('#state-hint').textContent = hints[S.state];
}

/* ------------------------------------------------------------------ the orb */
const orb = {
  rgb: [54, 226, 195], energy: 0.2, speed: 0.6, t: 0,
  draw(dt) {
    const cv = $('#orb');
    const size = cv.clientWidth;
    if (!size) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const W = Math.round(size * dpr);
    if (cv.width !== W) { cv.width = W; cv.height = W; }
    const ctx = cv.getContext('2d');
    const target = STATES[S.state];
    const k = ease(dt, 4);
    this.rgb = this.rgb.map((c, i) => lerp(c, target.rgb[i], k));
    let energy = target.energy;
    if (S.state === 'listening' || S.state === 'recording') energy += S.level * 0.9;
    if (S.state === 'speaking') energy += (Math.sin(this.t * 9) * 0.5 + 0.5) * (Math.sin(this.t * 2.3) * 0.5 + 0.5) * 0.45;
    if (S.state === 'idle') energy += Math.sin(this.t * 1.4) * 0.05;
    this.energy = lerp(this.energy, energy, ease(dt, 8));
    this.speed = lerp(this.speed, target.speed, k);
    this.t += dt * this.speed;

    const [r, g, b] = this.rgb.map(Math.round);
    const c = W / 2, R = W * 0.24, t = this.t;
    ctx.clearRect(0, 0, W, W);

    const halo = ctx.createRadialGradient(c, c, R * 0.3, c, c, W * 0.5);
    halo.addColorStop(0, `rgba(${r},${g},${b},${0.26 + this.energy * 0.22})`);
    halo.addColorStop(0.5, `rgba(${r},${g},${b},0.06)`);
    halo.addColorStop(1, `rgba(${r},${g},${b},0)`);
    ctx.fillStyle = halo;
    ctx.fillRect(0, 0, W, W);

    ctx.globalCompositeOperation = 'lighter';
    for (let layer = 0; layer < 3; layer++) {
      ctx.beginPath();
      const N = 128;
      for (let i = 0; i <= N; i++) {
        const a = (i / N) * Math.PI * 2;
        const n = Math.sin(a * 3 + t * 1.7 + layer * 2.1) * 0.5
                + Math.sin(a * 5 - t * 2.3 + layer * 1.3) * 0.3
                + Math.sin(a * 2 + t * 0.9 + layer * 3.7) * 0.2;
        const rr = R * (1 - layer * 0.11) * (1 + this.energy * 0.24 * n);
        const x = c + Math.cos(a) * rr, y = c + Math.sin(a) * rr;
        if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y);
      }
      ctx.closePath();
      const fill = ctx.createRadialGradient(c - R * 0.35, c - R * 0.4, R * 0.05, c, c, R * 1.3);
      fill.addColorStop(0, `rgba(255,255,255,${0.42 - layer * 0.1})`);
      fill.addColorStop(0.35, `rgba(${r},${g},${b},${0.5 - layer * 0.12})`);
      fill.addColorStop(1, `rgba(${r},${g},${b},0.02)`);
      ctx.fillStyle = fill;
      ctx.fill();
    }
    ctx.globalCompositeOperation = 'source-over';

    const ringR = R * 1.62;
    ctx.lineWidth = 1.6 * dpr;
    ctx.lineCap = 'round';
    ctx.strokeStyle = `rgba(${r},${g},${b},0.55)`;
    if (S.state === 'thinking' || S.state === 'transcribing') {
      for (let i = 0; i < 3; i++) {
        const s = t * 1.7 + (i * Math.PI * 2) / 3;
        ctx.beginPath();
        ctx.arc(c, c, ringR, s, s + 0.8);
        ctx.stroke();
      }
    } else if (S.state === 'acting') {
      ctx.setLineDash([3 * dpr, 7 * dpr]);
      ctx.lineDashOffset = -t * 40;
      ctx.beginPath();
      ctx.arc(c, c, ringR, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
    } else {
      ctx.strokeStyle = `rgba(${r},${g},${b},${0.14 + this.energy * 0.3})`;
      ctx.beginPath();
      ctx.arc(c, c, ringR * (1 + this.energy * 0.04), 0, Math.PI * 2);
      ctx.stroke();
    }
    // two satellites riding the ring
    for (let i = 0; i < 2; i++) {
      const a = t * (0.8 + i * 0.35) + i * Math.PI;
      ctx.beginPath();
      ctx.arc(c + Math.cos(a) * ringR, c + Math.sin(a) * ringR, (2.2 - i * 0.6) * dpr, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(${r},${g},${b},0.9)`;
      ctx.fill();
    }
  },
};

/* ------------------------------------------------------------------ camera feeds */
function streamUrl(name) { return `/stream/${encodeURIComponent(name)}?v=${Date.now()}`; }

function buildFeeds() {
  const wrap = $('#feeds');
  wrap.innerHTML = '';
  S.tiles.clear();
  const order = { overview: 0, arm: 1 };
  const cams = [...S.cameras].sort((a, b) => (order[a.role] ?? 2) - (order[b.role] ?? 2));
  if (!cams.some(c => c.name === S.main)) S.main = cams[0]?.name ?? null;

  for (const cam of cams) {
    const tile = el(`
      <div class="feed nosig" data-cam="${esc(cam.name)}" data-role="${esc(cam.role)}">
        <img class="feed-img" alt="${esc(cam.label)} live view">
        <canvas class="feed-overlay"></canvas>
        <div class="sweep"></div>
        <div class="nosig"><div class="noise"></div><div class="nosig-text"><span>NO SIGNAL</span><small>connecting…</small></div></div>
        <div class="hud"><i></i><i></i><i></i><i></i></div>
        <div class="feed-top">
          <div class="feed-name"><span class="live-tag"><i></i>LIVE</span><b>${esc(cam.label)}</b><span class="feed-id">${esc(cam.name)}</span></div>
          <div class="feed-stats"><span class="fps">-- fps</span><span class="res"></span></div>
        </div>
        <div class="feed-bottom">
          <span class="feed-clock"></span>
          <div class="feed-tools">
            ${cam.role === 'arm' ? `<button class="ft" data-act="detect" title="Show live detections">${I.eye}</button>` : ''}
            <button class="ft" data-act="snap" title="Save a snapshot">${I.camera}</button>
            <button class="ft" data-act="swap" title="Make this the main view">${I.swap}</button>
            <button class="ft" data-act="full" title="Fullscreen">${I.expand}</button>
          </div>
        </div>
      </div>`);
    const img = $('.feed-img', tile);
    img.onerror = () => setTimeout(() => { if (tile.isConnected) img.src = streamUrl(cam.name); }, 2000);
    img.src = streamUrl(cam.name);
    tile.addEventListener('click', e => {
      const btn = e.target.closest('.ft');
      if (btn) return feedAction(btn.dataset.act, cam, tile);
      if (S.layout === 'focus' && !tile.classList.contains('main')) setMain(cam.name);
    });
    tile.addEventListener('dblclick', e => { if (!e.target.closest('.ft')) tile.requestFullscreen?.(); });
    wrap.append(tile);
    S.tiles.set(cam.name, { cam, tile, img, cv: $('.feed-overlay', tile) });
  }
  setLayout(S.layout);
  setMain(S.main);
}

function feedAction(act, cam, tile) {
  if (act === 'detect') send('detect', { on: !S.status?.detect_live });
  else if (act === 'snap') snapshot(cam, tile);
  else if (act === 'swap') setMain(cam.name);
  else if (act === 'full') {
    if (document.fullscreenElement) document.exitFullscreen();
    else tile.requestFullscreen?.();
  }
}

function setLayout(layout) {
  S.layout = layout === 'focus' ? 'focus' : 'split';
  store.set('layout', S.layout);
  $('#feeds').className = `feeds ${S.layout}`;
  for (const b of $$('#layout-seg button')) b.classList.toggle('on', b.dataset.layout === S.layout);
}

function setMain(name) {
  S.main = name;
  if (name) store.set('main', name);
  for (const { cam, tile } of S.tiles.values()) tile.classList.toggle('main', cam.name === name);
}

async function snapshot(cam, tile) {
  try {
    const r = await fetch(`/snapshot/${encodeURIComponent(cam.name)}`);
    if (!r.ok) throw new Error(await r.text());
    const url = URL.createObjectURL(await r.blob());
    const a = document.createElement('a');
    a.href = url;
    a.download = `${cam.name}-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-')}.jpg`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 3000);
    tile.classList.remove('flash');
    void tile.offsetWidth;
    tile.classList.add('flash');
  } catch (e) {
    toast('error', `Snapshot failed: ${e.message}`);
  }
}

function renderCams() {
  const names = S.cameras.map(c => c.name);
  const live = names.filter(n => S.cams[n]?.live).length;
  const failing = names.some(n => S.cams[n]?.error && !/connecting/.test(S.cams[n].error));
  pill('cams', names.length && live === names.length ? 'ready' : live ? 'busy' : failing ? 'error' : 'busy',
    `${live}/${names.length} live`,
    names.map(n => `${n}: ${S.cams[n]?.live ? `${S.cams[n].fps} fps` : S.cams[n]?.error || 'connecting'}`).join('\n'));
  $('#rec').hidden = live === 0;
  for (const { cam, tile } of S.tiles.values()) {
    const st = S.cams[cam.name];
    tile.classList.toggle('nosig', !st?.live);
    $('.fps', tile).textContent = st?.live ? `${st.fps.toFixed(1)} fps` : '-- fps';
    $('.res', tile).textContent = st?.size ? `${st.size[0]}×${st.size[1]}` : '';
    $('.nosig-text small', tile).textContent = st?.error || 'connecting…';
  }
}

function sweep() {
  for (const { cam, tile } of S.tiles.values()) {
    if (cam.role !== 'arm') continue;
    tile.classList.remove('sweeping');
    void tile.offsetWidth;
    tile.classList.add('sweeping');
    setTimeout(() => tile.classList.remove('sweeping'), 1400);
  }
}

/* ------------------------------------------------------------------ detections overlay */
const overlay = { items: [], size: null, pinned: null };

function retarget(objects, size) {
  overlay.size = size;
  const pool = overlay.items.filter(it => !it.dying);
  const next = [];
  for (const o of objects) {
    const [x, y, w, h] = o.bbox;
    const [cx, cy] = o.center_px;
    const target = { x, y, w, h, cx, cy, angle: o.angle_deg };
    let best = null, bestDist = Infinity;
    for (const it of pool) {
      if (it.color !== o.color || it.shape !== o.shape) continue;
      const d = Math.hypot(it.t.cx - cx, it.t.cy - cy);
      if (d < bestDist) { best = it; bestDist = d; }
    }
    if (best && bestDist < Math.max(80, (size?.[0] || 640) * 0.15)) {
      pool.splice(pool.indexOf(best), 1);
      Object.assign(best, { id: o.id, t: target, alphaT: 1 });
      next.push(best);
    } else {
      next.push({ id: o.id, color: o.color, shape: o.shape, c: { ...target }, t: target, alpha: 0, alphaT: 1 });
    }
  }
  for (const it of pool) { it.alphaT = 0; it.dying = true; next.push(it); }
  for (const it of overlay.items) if (it.dying && !next.includes(it)) next.push(it);
  overlay.items = next;
}

function drawOverlay(dt) {
  for (const { cam, tile, img, cv } of S.tiles.values()) {
    if (cam.role !== 'arm') continue;
    const W = tile.clientWidth, H = tile.clientHeight;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) {
      cv.width = Math.round(W * dpr);
      cv.height = Math.round(H * dpr);
    }
    const ctx = cv.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    overlay.items = overlay.items.filter(it => !(it.dying && it.alpha < 0.02));
    if (!overlay.size || !overlay.items.length || tile.classList.contains('nosig')) continue;

    const iw = img.naturalWidth || overlay.size[0], ih = img.naturalHeight || overlay.size[1];
    const scale = Math.min(W / iw, H / ih);
    const ox = (W - iw * scale) / 2, oy = (H - ih * scale) / 2;
    const sx = (scale * iw) / overlay.size[0], sy = (scale * ih) / overlay.size[1];
    const k = ease(dt, 14);

    for (const it of overlay.items) {
      for (const key of ['x', 'y', 'w', 'h', 'cx', 'cy', 'angle']) it.c[key] = lerp(it.c[key], it.t[key], k);
      it.alpha = lerp(it.alpha, it.alphaT, ease(dt, 8));
      const col = OBJ_COLORS[it.color] || '#e2e8f0';
      const x = ox + it.c.x * sx, y = oy + it.c.y * sy, w = it.c.w * sx, h = it.c.h * sy;
      const hl = !it.dying && S.hover === it.id;

      ctx.globalAlpha = it.alpha;
      ctx.fillStyle = hexA(col, hl ? 0.22 : 0.07);
      ctx.fillRect(x, y, w, h);
      ctx.strokeStyle = hexA(col, 0.35);
      ctx.lineWidth = 1;
      ctx.strokeRect(x + 0.5, y + 0.5, w, h);

      const cl = Math.min(16, w * 0.32, h * 0.32);
      ctx.strokeStyle = col;
      ctx.lineWidth = hl ? 3 : 2.2;
      ctx.lineCap = 'round';
      ctx.shadowColor = col;
      ctx.shadowBlur = hl ? 18 : 8;
      ctx.beginPath();
      ctx.moveTo(x, y + cl); ctx.lineTo(x, y); ctx.lineTo(x + cl, y);
      ctx.moveTo(x + w - cl, y); ctx.lineTo(x + w, y); ctx.lineTo(x + w, y + cl);
      ctx.moveTo(x + w, y + h - cl); ctx.lineTo(x + w, y + h); ctx.lineTo(x + w - cl, y + h);
      ctx.moveTo(x + cl, y + h); ctx.lineTo(x, y + h); ctx.lineTo(x, y + h - cl);
      ctx.stroke();
      ctx.shadowBlur = 0;

      // centre and grasp orientation
      const px = ox + it.c.cx * sx, py = oy + it.c.cy * sy;
      const a = (it.c.angle * Math.PI) / 180, L = Math.min(w, h) * 0.32;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(px - Math.cos(a) * L, py - Math.sin(a) * L);
      ctx.lineTo(px + Math.cos(a) * L, py + Math.sin(a) * L);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(px, py, 3.2, 0, Math.PI * 2);
      ctx.fillStyle = col;
      ctx.fill();

      // full label only when it fits over the box (or is hovered), so crowded tables stay readable
      ctx.font = '600 11px "JetBrains Mono", ui-monospace, monospace';
      let label = `#${it.id} ${it.color} ${it.shape}`;
      let tw = ctx.measureText(label).width;
      if (!hl && tw + 12 > w * 1.25) { label = `#${it.id}`; tw = ctx.measureText(label).width; }
      const ly = y - 21 < 4 ? y + h + 4 : y - 21;
      ctx.beginPath();
      if (ctx.roundRect) ctx.roundRect(x, ly, tw + 12, 17, 5); else ctx.rect(x, ly, tw + 12, 17);
      ctx.fillStyle = col;
      ctx.fill();
      ctx.fillStyle = '#07111a';
      ctx.fillText(label, x + 6, ly + 12.5);
    }
    ctx.globalAlpha = 1;

    if (overlay.pinned) {
      const text = `${overlay.pinned.source.toUpperCase()} · ${clock(overlay.pinned.at)}`;
      ctx.font = '700 10.5px "JetBrains Mono", ui-monospace, monospace';
      const tw = ctx.measureText(text).width;
      const bx = W - tw - 30, by = 46;   // under the top bar, clear of the clock and tools
      ctx.beginPath();
      if (ctx.roundRect) ctx.roundRect(bx, by, tw + 16, 20, 6); else ctx.rect(bx, by, tw + 16, 20);
      ctx.fillStyle = 'rgba(139,123,255,0.85)';
      ctx.fill();
      ctx.fillStyle = '#fff';
      ctx.fillText(text, bx + 8, by + 14);
    }
  }
}

/* ------------------------------------------------------------------ scene panel */
function activeScene() {
  const now = Date.now() / 1000;
  const liveOn = !!S.status?.detect_live;
  const liveFresh = liveOn && S.live && S.cams[S.live.camera]?.live !== false;
  if (S.scene && (!liveFresh || now < S.pinnedUntil)) {
    return { ...S.scene, objects: S.scene.objects || [], size: S.scene.image_size_px, pinned: liveFresh };
  }
  if (liveFresh) return { objects: S.live.objects, size: S.live.size, source: 'Live', live: true };
  return null;
}

function renderScene() {
  const sc = activeScene();
  const drawable = sc && !sc.simulated;
  retarget(drawable ? sc.objects : [], drawable ? sc.size : overlay.size);
  overlay.pinned = drawable && !sc.live ? sc : null;

  const badge = $('#scene-source');
  badge.className = `badge ${sc ? (sc.live ? 'live' : sc.simulated ? 'sim' : 'scan') : ''}`;
  badge.textContent = sc ? (sc.live ? 'Live' : sc.simulated ? `${sc.source} · simulated` : sc.source) : '—';

  const objects = sc?.objects || [];
  const sig = JSON.stringify([sc?.source, sc?.at, objects.map(o => [o.id, o.color, o.shape, Math.round(o.center_px[0] / 4), Math.round(o.center_px[1] / 4), Math.round(o.angle_deg)])]);
  if (sig === S.sceneSig) return;
  S.sceneSig = sig;

  const counts = {};
  for (const o of objects) counts[o.color] = (counts[o.color] || 0) + 1;
  $('#scene-summary').innerHTML = !sc
    ? '<span>Nothing scanned yet. Press <b style="font-size:inherit">Scan</b> or ask “what do you see?”</span>'
    : `<b>${objects.length}</b><span>object${objects.length === 1 ? '' : 's'}</span>
       <span class="dots">${Object.entries(counts).map(([c, n]) => `<span style="--c:${OBJ_COLORS[c] || '#cbd5e1'}"><i></i>${n} ${esc(c)}</span>`).join('')}</span>
       ${sc.at ? `<span class="scene-time">${clock(sc.at)}</span>` : ''}`;

  $('#objects').innerHTML = !sc ? '' : objects.length ? objects.map(o => {
    const col = OBJ_COLORS[o.color] || '#cbd5e1';
    return `<div class="obj" data-id="${o.id}" style="--c:${col}">
      <svg viewBox="0 0 32 32"><g fill="${hexA(col, 0.28)}" stroke="${col}" stroke-width="2">${SHAPES[o.shape] || SHAPES.other}</g></svg>
      <div><div class="obj-title"><em>#${o.id}</em>${esc(cap(o.color))} ${esc(o.shape)}</div>
      <div class="obj-meta">${o.x_mm != null
        ? `x ${Math.round(o.x_mm)} · y ${Math.round(o.y_mm)} mm · ${Math.round(o.height_mm)} mm tall`
        : `(${Math.round(o.center_px[0])}, ${Math.round(o.center_px[1])}) px · ${Math.round(o.angle_deg)}°`}</div></div>
    </div>`;
  }).join('') : '<div class="none">No coloured objects in view</div>';
}

/* ------------------------------------------------------------------ arm telemetry */
function buildMap() {
  const map = $('#map');
  const L = S.limits;
  if (!L) return;
  const [x0, x1] = L.x, [y0, y1] = L.y;
  const pad = Math.max(x1 - x0, y1 - y0) * 0.12;
  // top-down view with the base at the bottom: +x (forward) points up, +y (robot's left) points left
  const u0 = -y1 - pad, u1 = -y0 + pad, v0 = -x1 - pad, v1 = -x0 + pad;
  const span = Math.max(u1 - u0, v1 - v0);
  const s = span / 200;   // one "pixel" at 200px size
  const step = span > 1600 ? 200 : span > 600 ? 100 : 50;
  let grid = '';
  for (let v = Math.ceil(v0 / step) * step; v <= v1; v += step) grid += `<line x1="${u0}" x2="${u1}" y1="${v}" y2="${v}"/>`;
  for (let u = Math.ceil(u0 / step) * step; u <= u1; u += step) grid += `<line y1="${v0}" y2="${v1}" x1="${u}" x2="${u}"/>`;
  const axis = Math.min(x1 - x0, y1 - y0) * 0.22;
  map.setAttribute('viewBox', `${u0} ${v0} ${u1 - u0} ${v1 - v0}`);
  map.innerHTML = `
    <defs><radialGradient id="dotglow"><stop offset="0" stop-color="#36e2c3" stop-opacity=".55"/><stop offset="1" stop-color="#36e2c3" stop-opacity="0"/></radialGradient></defs>
    <g class="m-grid" stroke-width="${s * 0.7}">${grid}</g>
    <rect class="m-ws" x="${-y1}" y="${-x1}" width="${y1 - y0}" height="${x1 - x0}" rx="${s * 5}" stroke-width="${s * 1.3}" stroke-dasharray="${s * 5} ${s * 4}"/>
    <line class="m-ax-x" x1="0" y1="0" x2="0" y2="${-axis}" stroke-width="${s * 1.6}" stroke-linecap="round"/>
    <line class="m-ax-y" x1="0" y1="0" x2="${-axis}" y2="0" stroke-width="${s * 1.6}" stroke-linecap="round"/>
    <text class="m-lbl x" x="${s * 5}" y="${-axis}" font-size="${s * 10}">+x</text>
    <text class="m-lbl y" x="${-axis}" y="${-s * 5}" font-size="${s * 10}">+y</text>
    <circle class="m-base" r="${s * 9}" stroke-width="${s * 1.4}"/>
    <text class="m-lbl" x="${s * 12}" y="${s * 16}" font-size="${s * 8}">BASE</text>
    <polyline id="m-trail" class="m-trail" stroke-width="${s * 2.2}" points=""/>
    <g id="m-dot" style="display:none">
      <circle class="m-halo" r="${s * 22}" fill="url(#dotglow)"/>
      <circle class="m-dot" r="${s * 6}" stroke-width="${s * 2}"/>
    </g>`;
  if (S.pose) setPose(S.pose);
}

function setReadout(axis, value) {
  const node = $(`#ro-${axis}`);
  const text = value.toFixed(1);
  if (node.textContent === text) return;
  node.textContent = text;
  node.classList.add('tick');
  requestAnimationFrame(() => requestAnimationFrame(() => node.classList.remove('tick')));
}

function setPose(p) {
  S.pose = p;
  const last = S.trail[S.trail.length - 1];
  if (!last || Math.hypot(p.x - last.x, p.y - last.y) > 1) {
    S.trail.push({ x: p.x, y: p.y });
    if (S.trail.length > 80) S.trail.shift();
  }
  const trail = $('#m-trail');
  if (trail) trail.setAttribute('points', S.trail.map(q => `${-q.y},${-q.x}`).join(' '));
  const dot = $('#m-dot');
  if (dot) {
    dot.style.display = '';
    dot.setAttribute('transform', `translate(${-p.y} ${-p.x})`);
  }
  setReadout('x', p.x);
  setReadout('y', p.y);
  setReadout('z', p.z);
  const L = S.limits;
  if (L) {
    const inside = ['x', 'y', 'z'].every(k => p[k] >= L[k][0] && p[k] <= L[k][1]);
    $('#map').classList.toggle('oob', !inside);
    const f = clamp((p.z - L.z[0]) / (L.z[1] - L.z[0]), 0, 1) * 100;
    $('#zfill').style.width = `${f}%`;
    $('#zmark').style.left = `calc(${f}% - 1.5px)`;
  }
  $('#moving').hidden = !p.moving;
  $('#pose-sim').hidden = !p.simulated;
}

function renderGripper() {
  const g = S.gripper;
  const node = $('#grip-state');
  const names = { open: 'Open', closed: 'Closed', holding: 'Holding' };
  node.textContent = g ? `${names[g.state] || g.state}${g.simulated ? ' (sim)' : ''}` : 'Unknown';
  node.className = g ? g.state : '';
}

/* ------------------------------------------------------------------ conversation */
function clearTranscript() {
  const list = $('#transcript');
  for (const node of [...list.children]) if (node.id !== 'empty' && node.id !== 'typing') node.remove();
  $('#empty').hidden = false;
  S.toolNodes.clear();
}

function moveTypingToEnd() { $('#transcript').append($('#typing')); }

function scrollTranscript(smooth = true) {
  const list = $('#transcript');
  list.scrollTo({ top: list.scrollHeight, behavior: smooth ? 'smooth' : 'auto' });
}

function addEvent(m, animate = true) {
  const list = $('#transcript');
  const stick = !animate || nearBottom(list) || m.type === 'user';
  let node = null;
  if (m.type === 'user' || m.type === 'say') node = messageNode(m);
  else if (m.type === 'task') node = m.switched ? el(`<div class="divider">task <b>${esc(m.name)}</b></div>`) : null;
  else if (m.type === 'system') node = el(`<div class="sys ${esc(m.level || 'info')}">${esc(m.text)}</div>`);
  else if (m.type === 'tool_start') node = toolNode(m);
  else if (m.type === 'tool_end') finishTool(m);
  if (!node) return;
  if (!animate) node.style.animation = 'none';
  list.insertBefore(node, $('#typing'));
  $('#empty').hidden = true;
  if (stick) scrollTranscript(animate);
}

function messageNode(m) {
  if (m.type === 'user') {
    const how = m.source === 'voice' ? `${I.mic}voice` : `${I.keyboard}typed`;
    return el(`<div class="msg user"><div><div class="bubble">${esc(m.text)}</div>
      <div class="meta">${how}<span>·</span>${clock(m.t)}</div></div></div>`);
  }
  return el(`<div class="msg robot"><div class="avatar"></div><div><div class="bubble">${esc(m.text)}</div>
    <div class="meta">VIAM<span>·</span>${clock(m.t)}</div></div></div>`);
}

function argText(args) {
  return Object.entries(args || {}).map(([k, v]) => `${k} ${typeof v === 'number' ? fmt(v) : typeof v === 'string' ? v : JSON.stringify(v)}`).join(' · ');
}

function toolNode(m) {
  const node = el(`<div class="tool running" title="Click for details">
    <div class="tool-row">
      <span class="tool-ic">${TOOL_ICONS[m.name] || I.tool}</span>
      <span class="tool-name">${esc(m.name)}</span>
      <span class="tool-args">${esc(argText(m.args))}</span>
      <span class="tool-status"><span class="spinner"></span></span>
    </div>
    <div class="tool-result" hidden></div>
    <pre class="tool-json" hidden></pre>
  </div>`);
  node.addEventListener('click', e => {
    if (e.target.closest('.tool-json')) return;
    const pre = $('.tool-json', node);
    if (pre.textContent) pre.hidden = !pre.hidden;
  });
  S.toolNodes.set(m.id, node);
  return node;
}

function resultText(name, r) {
  if (!r || typeof r !== 'object') return String(r ?? '');
  const at = p => p ? `x ${fmt(p.x)} · y ${fmt(p.y)} · z ${fmt(p.z)} mm` : '';
  switch (name) {
    case 'scan_scene': return `${(r.objects || []).length} objects · ${r.summary}`;
    case 'find_objects': return `${r.count} match${r.count === 1 ? '' : 'es'}${r.count ? ': ' + r.objects.map(o => `#${o.id}`).join(', ') : ''}`;
    case 'get_arm_position': return at(r);
    case 'move_arm_to': case 'move_arm_by': case 'home_pos': return `→ ${at(r.moved_to)}`;
    case 'open_gripper': return 'Gripper open';
    case 'close_gripper': return r.holding_something ? 'Holding something' : 'Closed, nothing held';
    case 'stop_robot': return 'Stopped';
    case 'pick_object': return `Picked the ${r.picked}`;
    case 'place_object': return `Put the ${r.placed} ${r.on === 'table' ? 'on the table' : `on the ${r.on}`}`;
    case 'stack_objects': return `Stacked ${(r.stacked_bottom_to_top || []).join(' → ')}`;
    case 'open_drawer': case 'close_drawer': return `Drawer ${r.drawer} ${r.state}${r.note ? ' (already was)' : ''}`;
    case 'put_in_drawer': return `Put the ${r.put} in drawer ${r.drawer}`;
    case 'sort_into_drawers': return [1, 2].map(n => `Drawer ${n}: ${(r[`drawer_${n}`] || []).join(', ') || 'nothing'}`).join(' · ');
    default: { const s = JSON.stringify(r); return s.length > 140 ? s.slice(0, 140) + '…' : s; }
  }
}

function finishTool(m) {
  const node = S.toolNodes.get(m.id);
  if (!node) return;
  node.classList.remove('running');
  node.classList.add(m.ok ? 'ok' : 'err');
  $('.tool-status', node).innerHTML = `${m.simulated ? '<span class="tag-sim">SIM</span>' : ''}<span>${m.ms} ms</span>${m.ok ? I.check : I.x}`;
  const result = $('.tool-result', node);
  result.hidden = false;
  result.textContent = m.ok ? resultText(m.name, m.result) : m.error;
  $('.tool-json', node).textContent = JSON.stringify(m.ok ? m.result : { error: m.error }, null, 2).slice(0, 8000);
}

function renderQuick(list) {
  $('#quick').innerHTML = list.map(q => `<button class="chip" type="button">${esc(q)}</button>`).join('');
}

/* ------------------------------------------------------------------ console */
function logNode(e) {
  const d = document.createElement('div');
  const tag = /^(\s*)\[([\w-]+)\](.*)$/.exec(e.line);
  d.className = 'll' + (e.stream === 'err' ? ' err' : /^Robot:/.test(e.line) ? ' say' : /^You/.test(e.line) ? ' you' : '');
  d.innerHTML = `<span class="lt">${clock(e.t)}</span>` + (tag
    ? `${esc(tag[1])}<span class="tg tg-${esc(tag[2].toLowerCase())}">[${esc(tag[2])}]</span>${esc(tag[3])}`
    : esc(e.line));
  return d;
}

function logMatches(e) {
  const f = $('#console-filter').value.trim().toLowerCase();
  return !f || e.line.toLowerCase().includes(f);
}

function addLog(e, render = true) {
  S.logs.push(e);
  if (S.logs.length > 1500) S.logs.splice(0, S.logs.length - 1200);
  $('#console-last').textContent = e.line;
  if (!render) return;
  if (!S.consoleOpen) {
    S.unread++;
    const count = $('#console-count');
    count.hidden = false;
    count.textContent = S.unread > 99 ? '99+' : S.unread;
    return;
  }
  if (!logMatches(e)) return;
  const body = $('#console-lines');
  const stick = nearBottom(body, 40);
  body.append(logNode(e));
  while (body.childElementCount > 1500) body.firstChild.remove();
  if (stick) body.scrollTop = body.scrollHeight;
}

function renderConsole() {
  $('#console').classList.toggle('open', S.consoleOpen);
  if (!S.consoleOpen) return;
  S.unread = 0;
  $('#console-count').hidden = true;
  const body = $('#console-lines');
  body.replaceChildren(...S.logs.filter(logMatches).map(logNode));
  body.scrollTop = body.scrollHeight;
}

function toggleConsole() {
  S.consoleOpen = !S.consoleOpen;
  store.set('console', S.consoleOpen ? '1' : '0');
  renderConsole();
}

/* ------------------------------------------------------------------ toasts & alarms */
function toast(level, text) {
  const box = $('#toasts');
  const node = el(`<div class="toast ${esc(level)}">${level === 'info' ? I.info : I.alert}<span>${esc(text)}</span></div>`);
  box.append(node);
  while (box.childElementCount > 4) box.firstChild.remove();
  setTimeout(() => {
    node.classList.add('out');
    setTimeout(() => node.remove(), 320);
  }, level === 'error' ? 7000 : 4200);
}

function flashStop() {
  document.body.classList.remove('stopflash');
  void document.body.offsetWidth;
  document.body.classList.add('stopflash');
  setTimeout(() => document.body.classList.remove('stopflash'), 950);
}

function emergencyStop() {
  flashStop();
  send('stop');
}

function openLiveModal() {
  const L = S.limits || {};
  $('#modal-limits').innerHTML = ['x', 'y', 'z'].map(k => L[k]
    ? `<div><small>${k}</small><span>${L[k][0]} … ${L[k][1]}</span></div>` : '').join('')
    + `<div><small>max move</small><span>${S.maxMove ?? '?'} mm</span></div>`;
  $('#live-modal').hidden = false;
  $('#modal-cancel').focus();
}
function closeLiveModal() { $('#live-modal').hidden = true; }

/* ------------------------------------------------------------------ wiring */
function submitCommand(text) {
  text = text.trim();
  if (!text) return;
  if (send('command', { text })) $('#input').value = '';
}

function init() {
  $('#estop').addEventListener('click', emergencyStop);
  $('#mic').addEventListener('click', () => send('talk'));
  $('#reset').addEventListener('click', () => send('reset'));
  $('#voice-out').addEventListener('click', () => send('voice_out', { on: !S.status?.tts.on }));
  $('#handsfree').addEventListener('change', e => send('handsfree', { on: e.target.checked }));
  $('#detect').addEventListener('change', e => send('detect', { on: e.target.checked }));
  $('#scan-btn').addEventListener('click', () => send('scan'));
  $('#form').addEventListener('submit', e => { e.preventDefault(); submitCommand($('#input').value); });
  $('#quick').addEventListener('click', e => {
    const chip = e.target.closest('.chip');
    if (chip) submitCommand(chip.textContent);
  });
  $('#mode-seg').addEventListener('click', e => {
    const b = e.target.closest('button');
    if (!b || b.disabled || b.dataset.mode === S.status?.mode) return;
    if (b.dataset.mode === 'live') openLiveModal();
    else send('mode', { mode: b.dataset.mode });
  });
  $('#provider-seg').addEventListener('click', e => {
    const b = e.target.closest('button');
    if (b && !b.disabled && b.dataset.provider !== S.status?.provider) send('provider', { provider: b.dataset.provider });
  });
  $('#layout-seg').addEventListener('click', e => {
    const b = e.target.closest('button');
    if (b) setLayout(b.dataset.layout);
  });
  $('#modal-cancel').addEventListener('click', closeLiveModal);
  $('#modal-go').addEventListener('click', () => { closeLiveModal(); send('mode', { mode: 'live' }); });
  $('#live-modal').addEventListener('click', e => { if (e.target.id === 'live-modal') closeLiveModal(); });
  $('#pills').addEventListener('click', e => {
    const p = e.target.closest('.pill');
    if (p?.dataset.detail) toast(p.dataset.state === 'error' ? 'error' : 'info', `${$('.pill-k', p).textContent}: ${p.dataset.detail}`);
  });
  $('#objects').addEventListener('mouseover', e => {
    const card = e.target.closest('.obj');
    S.hover = card ? Number(card.dataset.id) : null;
  });
  $('#objects').addEventListener('mouseleave', () => { S.hover = null; });
  $('#console-toggle').addEventListener('click', toggleConsole);
  $('#console-filter').addEventListener('input', renderConsole);
  $('#console-clear').addEventListener('click', () => { S.logs = []; renderConsole(); $('#console-last').textContent = ''; });

  document.addEventListener('keydown', e => {
    if (e.key === 'Escape') {   // always stops the arm, even while typing
      e.preventDefault();
      closeLiveModal();
      emergencyStop();
      return;
    }
    if (e.target.closest('input, textarea, select, [contenteditable]') || e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.code === 'Space') {
      e.preventDefault();
      if (!e.repeat) send('talk');
    } else if (e.key === '/') {
      e.preventDefault();
      $('#input').focus();
    } else if (e.key === '`') {
      toggleConsole();
    } else if (e.key === 's' || e.key === 'S') {
      send('scan');
    }
  });

  setInterval(() => {
    const now = new Date().toLocaleTimeString([], { hour12: false });
    for (const c of $$('.feed-clock')) c.textContent = now;
    renderScene();   // lets a pinned scan hand back to live detections
  }, 1000);

  let last = performance.now();
  const frame = now => {
    const dt = Math.min(0.1, (now - last) / 1000);
    last = now;
    const listening = S.state === 'listening' || S.state === 'recording';
    S.level = lerp(S.level, listening ? S.levelTarget : 0, ease(dt, 14));
    $('#mic').style.setProperty('--lvl', S.level.toFixed(3));
    orb.draw(dt);
    drawOverlay(dt);
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);

  renderConsole();
  connect();
}

init();
