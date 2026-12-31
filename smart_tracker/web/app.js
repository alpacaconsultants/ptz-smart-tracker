'use strict';
// Smart Tracker's page (UI-OVERHAUL-PLAN.md 4.4). A view of the running program: it polls GET /state,
// redraws from it and sends actions (POST /setup/<action>, /stop, /jog, /stick, /zoom, /command, /voice).
// Layout, wording and the order of steps are the approved mock's (ui-reference/app.js); what the mock
// faked comes from the server. The page keeps only view preferences (the controls box minimised) and
// what is being typed (the stream / device form, a rename) until it is sent.

// ---------- helpers ----------
const $ = s => document.querySelector(s);
const esc = s => String(s == null ? '' : s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const deg = v => (Math.round(v) >= 0 ? '+' : '') + Math.round(v) + '°';
const sgn = v => (Math.round(v) >= 0 ? '+' : '') + Math.round(v);
const DEBUG = new URLSearchParams(location.search).get('debug') === '1';
const PREF = 'smart-tracker-';
let helpMin = false; try { helpMin = localStorage.getItem(PREF + 'help-min') === '1'; } catch (e) { /* no storage */ }

let st = null;          // the last GET /state
let pad = false;        // a controller is connected (the Gamepad API)
let padKind = 'xbox';   // its family (PADS: what the page shows for it), the one last used
const L = {             // page-local: what is being typed or chosen, not yet sent
  focus: 0, form: null, formFor: null, manage: null, err: '', errFor: null, listening: null, heard: '',
  working: null, // a sentence on its way to OpenAI: { typed } (the box) or { voice: true } (push to talk)
  leave: null,   // "‹ Cameras" while adding a camera that has connected: { name } of the camera the question is about
  settings: false, // the panel shows Settings (the strip's second entry) instead of the Cameras / the setup
  lm: false, lmPick: null, // the lock model dialog opened from Settings ("Change"); the model chosen in it, not yet sent
  lookFor: null, lookErr: '', // Settings' Look for box while it is being typed in (null: not edited); its refusal
  advErr: '', // a refused Advanced option
};
// the tutorial video: a plain link to a new tab, nothing is loaded from YouTube before a click
const TUTORIAL = 'https://youtu.be/J-Ev9E8DYCw';
const tutLink = (id, cls, html) => `<a id="${id}" class="tut ${cls}" href="${TUTORIAL}" target="_blank" rel="noopener" title="Watch the tutorial on YouTube (opens a new tab)">${html}</a>`;
const MARK = { done: '✓', skip: '–', current: '●', todo: '○', need: '!' };
const ROWS = [['controller', 'Controller'], ['camera', 'Camera'], ['zone', 'Safe zone'], ['cal', 'Calibration']];
const EDGES = [['top', 'up to the highest it may point', 'Highest tilt', 1],
  ['bottom', 'down to the lowest it may point', 'Lowest tilt', 1],
  ['left', 'left as far as it may turn', 'Leftmost pan', 0],
  ['right', 'right as far as it may turn', 'Rightmost pan', 0]];

// ---------- the server ----------
async function api(path, body) {
  const r = await fetch(path, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body || {}) });
  let j = {}; try { j = await r.json(); } catch (e) { /* empty */ }
  if (!r.ok) throw new Error((j && (j.error || (j.detail && j.detail.error))) || ('HTTP ' + r.status));
  return j;
}
async function act(name, args) {
  try {
    const s = await api('/setup/' + name, args);
    L.err = ''; L.errFor = null;
    if (s && s.version) { st = s; render(); }
    return s;
  } catch (e) {
    L.err = e.message; L.errFor = taskKey(); render();
    return null;
  }
}
const GONE = 'Smart Tracker is not running: start it with ./smart-tracker start'; // the commands' own sentence
let lost = false; // the last poll got no answer: the program is gone (or restarting)
async function poll() {
  try {
    const r = await fetch('/state', { cache: 'no-store' });
    if (!r.ok) throw new Error('HTTP ' + r.status);
    st = await r.json();
    if (lost) { lost = false; forget(); }
    if (st.tracking) rumbleOnEnd(st.tracking.follow_end);
    render();
    pulseOnCandidate();
  } catch (e) { if (!lost) { lost = true; forget(); if (st) render(); } } // the program is gone: say so, nothing looks live
  const busy = st && (st.task || (st.camera && st.camera.connecting));
  setTimeout(poll, busy ? 200 : 350);
}

// ---------- reading the state ----------
const T = () => st && st.task;
const headOk = () => !!st && st.head.state === 'found';
const headName = () => st ? st.head.label : 'head';
// the head step's name for the head: the driver's own label; none, the generic "head" or a file path: "pan-tilt head"
const headStepName = () => { const l = st ? String(st.head.label || '').trim() : ''; return !l || l === 'head' || /[\/\\]/.test(l) ? 'pan-tilt head' : l; };
const isSetup = t => !!t && ['first', 'new', 'newhead'].includes(t.kind);
const camNow = () => st && st.camera.name ? st.cameras.find(c => c.name === st.camera.name) || null : null;
const entry = () => headOk() && camNow() ? st.entry : undefined;
const live = () => !!st && st.camera.live;
const has = (o, k) => !!o && Object.prototype.hasOwnProperty.call(o, k);
const driving = () => { const t = T(); return !!t && t.step === 'zone' && t.sub.phase === 'drive'; };
const calibrating = () => { const t = T(); return !!t && t.step === 'cal' && t.sub.phase === 'run'; };
// target picking (click-to-lock, RT, the crosshair) is off while the safe zone or the calibration is set up
const picking = () => { const t = T(); return !t || !['zone', 'cal'].includes(t.step); };
const canMove = () => live() && headOk() && !st.head.fault && !!st.tracking; // the tracking controller drives the stick and the jogs
// the picture is live and the detector (YOLO-World + MobileSAM) is still loading (ONE-MODEL-PLAN.md): the head, the
// zoom and the walkthrough work; lock-on and the commands do nothing (no message: the line on the picture says it)
const trackerLoading = () => live() && headOk() && (!st.tracking || !!st.tracking.loading);
const zoomable = () => !!st && !!st.zoom && st.zoom.kind !== 'fixed' && st.zoom.x != null;
// the camera being set up has connected and is saved (smart_tracker/engine.py _draft_saved)
const draftSaved = t => !!t && !!t.draft && !!t.draft.name && (st.cameras || []).some(c => c.name === t.draft.name);
// the setup's back arrow (smart_tracker/engine.py a_back): null = not shown; disabled while the head is driven to the safe
// zone's edges, while the calibration runs and while a camera connects. b: the pad's B presses it (the camera step's
// QR code / form, whose Back it replaced)
function backArrow(t) {
  if (!isSetup(t) || t.step === 'saved' || (t.step === 'cal' && t.sub.phase === 'result')) return null;
  // the head step is a first step (a first run's has no back arrow); the controller step goes back to it only
  // while the head is not there (HEAD-STEP-PLAN.md decision 5)
  if ((t.step === 'head' && t.kind === 'first') || (t.step === 'controller' && headOk())) return null;
  const connecting = t.step === 'camera' && (!!t.sub.busy || draftSaved(t));
  return { disabled: driving() || calibrating() || connecting, b: t.step === 'camera' && !!t.sub.pick };
}
// the question "‹ Cameras" asks while adding a camera that has connected (its name), else null
const leaving = () => { const t = T(); return t && t.kind === 'new' && t.step !== 'saved' && L.leave && draftSaved(t) && t.draft.name === L.leave.name ? L.leave.name : null; };
const taskKey = () => { const t = T(); return t ? t.kind + ':' + t.step + ':' + (t.sub.pick || t.sub.phase || '') : 'none'; };
// how much of a saved calibration was measured: the one rule of smart_tracker/engine.py calibration_kind (the scale
// there = full, as before; no scale but a direction and/or a delay = partly; else average values)
const calKind = c => !c || c.default ? 'none' : c.f_px ? 'full' : (c.direction || c.picture_delay_s != null) ? 'partly' : 'none';
// the calibration line: its date (and its direction when the camera is not mounted normally, "upside down"),
// or average values
const calText = c => calKind(c) === 'none' ? 'average values' : (calKind(c) === 'partly' ? 'partly measured ' : 'measured ') + c.measured
  + (c.direction && c.direction.name && c.direction.name !== 'normal' ? ', ' + c.direction.name : '');
// a calibration run's three results: a tick with the value at the right when it passed, a quiet cross when not,
// an amber dot when the picture scale could only be measured roughly (it counts as measured)
const calResults = rs => `<ul class="calsteps calres">${(rs || []).map(r => `<li class="${r.ok ? (r.rough ? 'got rough' : 'got') : 'no'}"><span class="mk">${r.ok ? (r.rough ? '●' : '✓') : '✗'}</span>`
  + `<span class="w">${esc(r.what)}</span><span class="r">${r.ok ? esc(r.value) : ''}</span></li>`).join('')}</ul>`;
const pose = () => st && st.head.pose;

function descInput(i) {
  return !i ? '' : i.kind === 'phone' ? 'Phone: ' + i.model : i.kind === 'device' ? 'Capture device: ' + i.name : 'Stream: ' + i.url;
}
function descZoom(c) { return !c.zoom ? 'fixed' : c.zoom.plugin === 'phone' ? "phone's own" : c.zoom_name; }
function descZone(z) {
  return z ? `tilt ${deg(z.tilt[0])} to ${deg(z.tilt[1])}, pan ${deg(z.pan[0])} to ${deg(z.pan[1])}` : 'none: the head may point anywhere';
}
const zoneShort = z => `tilt ${sgn(z.tilt[0])} to ${sgn(z.tilt[1])}, pan ${sgn(z.pan[0])} to ${sgn(z.pan[1])}`;
const pluginLabel = p => p.name.split(' (')[0] + ' plugin';
function suggestName(f) {
  const taken = new Set((st.cameras || []).map(c => c.name));
  const pl = f.zoom !== 'none' ? (st.plugins || []).find(p => p.key === f.zoom) : null;
  const base = pl ? pl.name.split(' (')[0] : f.kind === 'device' ? (f.device || 'Camera').split(' (')[0]
    : 'Stream ' + ((f.url.split('//')[1] || '').split('/')[0]);
  let name = base, n = 2;
  while (taken.has(name)) name = `${base} ${n++}`;
  return name;
}

// the safe zone shown in the step: this task's answer, else the saved one
function activeZone() {
  const t = T();
  if (t && has(t, 'zone')) return t.zone;
  const e = entry();
  return e ? e.safe_zone : null;
}

// ---------- the panel: what the current step shows (the mock's view()) ----------
function rowInfo(k) {
  const t = T(), setup = isSetup(t), e = setup ? undefined : entry();
  if (t && t.step === 'head') return { state: 'todo', val: '' }; // the head step comes before every row
  if (k === 'controller') {
    if (t && t.step === 'controller') return { state: 'current', val: pad ? 'connected' : '' };
    return { state: t && t.pad ? 'done' : 'skip', val: t && t.pad ? 'connected' : 'none' };
  }
  if (k === 'camera') {
    if (t && t.step === 'camera') return { state: 'current', val: '' };
    const name = t && t.draft && t.draft.name || (st.camera.name);
    return name ? { state: 'done', val: name } : { state: 'todo', val: '' };
  }
  const cur = t && t.step === k;
  const v = t && has(t, k) ? t[k] : e ? (k === 'zone' ? e.safe_zone : e.calibration) : undefined;
  if (cur) {
    const sub = t.sub;
    const val = k === 'zone' && sub.phase === 'drive' ? `edge ${Math.min(sub.i + 1, 4)} of 4`
      : k === 'cal' && sub.phase === 'run' ? `step ${Math.min(sub.done.length + 1, sub.total)} of ${sub.total}` : '';
    return { state: 'current', val };
  }
  if (v !== undefined) {
    if (k === 'zone') return v ? { state: 'done', val: zoneShort(v) } : { state: 'skip', val: 'skipped (no limits)' };
    return calKind(v) !== 'none' ? { state: 'done', val: (calKind(v) === 'partly' ? 'partly measured ' : 'measured ') + v.measured }
      : { state: 'skip', val: 'skipped (average values)' };
  }
  if (st.camera.name && !headOk()) return { state: 'need', val: 'needs the head' };
  return { state: 'todo', val: '' };
}

const item = (act, arg, label, sub, opt = {}) => `<button class="item${opt.focus ? ' focus' : ''}${opt.on ? ' on' : ''}" data-act="${act}"${arg !== null ? ` data-arg="${esc(arg)}"` : ''}${opt.disabled ? ' disabled' : ''}>
  ${opt.radio ? `<span class="radio"></span>` : ''}<span class="it"><b>${esc(label)}</b>${sub ? `<span class="sub">${esc(sub)}</span>` : ''}</span>${opt.tag ? `<span class="tag${opt.rec ? ' rec' : ''}">${esc(opt.tag)}</span>` : ''}</button>`;
// why there is no head: the driver's own reason (/state head.why, kept while the next look runs), as a sentence
const headWhy = () => { const w = String(st.head.why || '').trim(); return w ? w[0].toUpperCase() + w.slice(1) + (/[.!?…]$/.test(w) ? '' : '.') : 'Check that it is switched on.'; };
const noHead = () => 'No head found. ' + headWhy();
const needHead = () => `<div class="warnbox"><b>This step needs the head</b>${esc(noHead())}</div>`;
// the banner of a camera's setup on this head: the mock's for a new one; a resumed one (its safe zone was saved
// before a restart) says only what is missing
const firstTime = t => !headOk() ? '' : t.resumed
  ? `<div class="banner"><b>${esc(st.camera.name)}</b> on the ${esc(headName())}: ${t.zone ? 'its safe zone is set' : 'its safe zone was skipped (no limits)'}; its calibration is not done yet.</div>`
  : t.kind === 'newhead' ? `<div class="banner">First time for <b>${esc(st.camera.name)}</b> on the ${esc(headName())}: it has no safe zone or calibration for this head yet.</div>` : '';
const GUIDE = {
  controller: 'Have an Xbox or PlayStation controller? Turn it on and press any button. Mouse and keyboard work for everything too.',
  camera: 'Where does the picture come from?',
  phone: 'Scan this code with the phone that sits on the head.',
  zone: 'Keeps the head away from a cable or a wall. Drive it to each edge and confirm; Smart Tracker never points past them.',
  cal: "The head makes a few small moves by itself, about a minute. It measures your picture's delay and how far the picture shifts per degree, so following is tight. Skip it and Smart Tracker uses average values and assumes the camera is mounted upright.",
};
const looking = () => st.head.state === 'looking' || st.head.state === 'idle';

function formFor(t) { // the stream / device form, kept here while it is being filled in
  const key = t.kind + ':' + t.sub.pick;
  if (L.formFor !== key) {
    const devs = t.sub.devices || [];
    L.form = { kind: t.sub.pick, url: t.sub.url || st.defaults.stream_url, device: devs[0] || '', zoom: 'none', name: '', nameEdited: false };
    L.form.name = suggestName(L.form); L.formFor = key;
  }
  if (L.form.kind === 'device' && !L.form.device && (t.sub.devices || []).length) { L.form.device = t.sub.devices[0]; if (!L.form.nameEdited) L.form.name = suggestName(L.form); }
  return L.form;
}

function view() {
  const t = T();
  if (L.settings) return settingsFace();
  if (!t) return camerasFace();
  const v = stepView(t), name = leaving();
  v.back = backArrow(t);
  if (name) { // "‹ Cameras" after the new camera connected: asked in the panel (the Cameras list's Delete style)
    v.body = `<div class="ask"><p><b>Remove "${esc(name)}"?</b> It isn't set up yet.</p>
      <div class="row"><button class="danger" data-act="leaveYes">Remove</button><button data-act="leaveNo">Keep setting up</button></div></div>`;
    v.status = ''; v.asking = true;
  }
  return v;
}

function stepView(t) {
  const sub = t.sub;
  if (t.step === 'head') { // "Connect your … head": moves on by itself HEAD_TICK_S after the head is found (smart_tracker/engine.py)
    const found = !!sub.found && headOk(), name = headStepName();
    return { guide: `Connect your ${esc(name)}`,
      body: found ? `<div class="padbox ok">${esc(name)} found ✓</div>` : `<p>${esc(st.head.why ? headWhy() : String(st.head.not_found_hint || '').replace(/\n/g, ' '))}</p>`,
      status: found ? '' : 'Looking for the head…',
      primary: { label: 'Look again', act: 'lookAgain', disabled: found || looking() }, secondary: null };
  }
  if (t.step === 'controller') {
    return { guide: GUIDE.controller,
      body: `<div class="padbox ${pad ? 'ok' : ''}">${pad ? '✓ Controller connected' : 'Waiting for a controller…'}</div>
        <ul class="padkeys"><li>${padBadge('confirm')}confirm</li><li>${padBadge('back')}back, and stop while the head moves</li><li>${padBadge('moveStick')}right stick moves the head</li><li>${padBadge('talk')}hold to talk</li></ul>
        ${pad ? '' : '<p class="muted small">You can also turn it on later.</p>'}`,
      primary: { label: 'Continue', act: 'padNext', disabled: !pad },
      secondary: pad ? null : { label: 'Continue without one', act: 'padSkip' } };
  }
  if (t.step === 'camera') {
    if (sub.pick === 'phone') {
      const url = st.camera.phone_url || '';
      const ok = !!sub.msg;
      return { guide: GUIDE.phone, body: `<p class="mono">${esc(url)}</p><p class="muted">The code is in the picture area. Or open this link on the phone.</p>`,
        status: ok ? '✓ ' + esc(sub.msg) : 'Waiting for the phone…', statusOk: ok,
        primary: { label: 'Continue', act: 'toZone', disabled: !ok }, secondary: null };
    }
    if (sub.pick === 'stream' || sub.pick === 'device') {
      const f = formFor(t), busy = !!sub.busy, dis = busy ? ' disabled' : '';
      const devs = sub.devices || [];
      const src = sub.pick === 'stream'
        ? `<label class="lab">Stream URL <span class="muted">(MJPEG over HTTP)</span></label><input type="text" id="url" value="${esc(f.url)}"${dis}>`
        : `<label class="lab">Device</label><div class="list compact inline">${devs.length ? devs.map(n => item('formDevice', n, n, '', { radio: true, on: f.device === n, disabled: busy })).join('')
          : `<p class="muted small">No cameras or capture devices found. Plug one in (USB webcam or HDMI capture dongle), then <button class="link" data-act="devices">look again</button>.</p>`}</div>`;
      const plugins = st.plugins || [];
      const err = sub.error || (L.errFor === taskKey() ? L.err : '');
      return { guide: GUIDE.camera,
        body: `${src}<label class="lab">Zoom control <span class="why">A zoom plugin lets Smart Tracker zoom your camera. Without one, the zoom stays fixed.</span></label><div class="list compact">
          ${item('formZoom', 'none', 'None', 'the zoom stays where you set it', { radio: true, on: f.zoom === 'none', disabled: busy })}
          ${plugins.map(p => item('formZoom', p.key, pluginLabel(p), '', { radio: true, on: f.zoom === p.key, disabled: busy })).join('')}
          <a class="item addrow" href="zoom-plugins.html" target="_blank" rel="noopener"><span class="plus">+</span><span class="it"><b>New plugin…</b></span></a></div>
          <label class="lab">Name</label><input type="text" id="nameIn" value="${esc(f.name)}"${dis}>`,
        status: err ? esc(err) : sub.msg ? (!busy && !/…$/.test(sub.msg) ? '✓ ' : '') + esc(sub.msg) : '', statusErr: !!err,
        statusOk: !err && !busy && !!sub.msg && !/…$/.test(sub.msg),
        primary: { label: busy ? 'Connecting…' : 'Connect', act: 'connect', disabled: busy }, secondary: null };
    }
    const f = L.focus || 0;
    return { guide: GUIDE.camera,
      body: `<div class="list">${item('input', 'phone', 'Phone', 'Scan a QR code with the phone on the head.', { focus: f === 0 })}
        ${item('input', 'stream', 'Stream address', 'A camera that sends its picture over the network.', { focus: f === 1 })}
        ${item('input', 'device', 'Capture device', 'A camera plugged into this computer.', { focus: f === 2 })}</div>`,
      primary: { label: 'Select', act: 'selectFocused' },
      secondary: t.kind === 'new' ? { label: 'Cancel', act: 'cameras' } : null };
  }
  const setupSkip = isSetup(t);
  const err = L.errFor === taskKey() ? L.err : '';
  if (t.step === 'zone') {
    if (!headOk()) return { guide: GUIDE.zone, body: needHead(), status: looking() ? 'Looking for the head…' : '',
      primary: { label: 'Look again', act: 'lookAgain', disabled: looking() }, secondary: setupSkip ? null : { label: 'Cancel', act: 'closeTask' } };
    if (sub.phase === 'drive') {
      const [, how] = EDGES[sub.i] || EDGES[3];
      const moving = st.head.moving;
      return { guide: `Drive the head <b>${how}</b>, then confirm.`, fixGuide: true,
        body: `<div class="drive"><ul class="edges">${EDGES.map((e, i) => `<li class="${sub.got[e[0]] !== undefined ? 'got' : i === sub.i ? 'now' : ''}">
            <span>${e[2]}</span><span>${sub.got[e[0]] !== undefined ? deg(sub.got[e[0]]) : i === sub.i ? '›' : '…'}</span></li>`).join('')}</ul>
          <div id="diag">${diagram(sub.got)}</div></div>
          <p id="poseNow" class="mono">${poseNowText()}</p>
          <p class="muted small">${pad ? 'Right stick: move the head. B: stop it.' : 'Arrow keys or the arrows on the picture: move the head 4°. Esc: stop it.'}</p>`,
        status: err || (moving ? 'Moving…' : ''), statusErr: !!err,
        primary: { label: 'This is the edge', act: 'edge', disabled: moving }, secondary: { label: 'Cancel', act: 'zoneCancel' } };
    }
    if (t.kind === 'redo-zone') {
      const z = activeZone();
      return { guide: GUIDE.zone,
        body: `<p>Now: ${esc(descZone(z))}${z ? ` <span class="muted nw">(set ${esc(z.set)})</span>` : ''}</p>
          <div class="list"${z ? '' : ' style="visibility:hidden"'}>${item('zoneGo', null, 'Change it', 'Drive the head to the new edges.', { disabled: !live() })}
            ${item('zoneRemove', null, 'Remove it (no limits)', 'The head may point anywhere.')}</div>`,
        status: err || (live() ? '' : 'Waiting for the picture…'), statusErr: !!err,
        primary: { label: z ? 'Set it again' : 'Set it up', act: 'zoneGo', disabled: !live() }, secondary: { label: 'Cancel', act: 'closeTask' } };
    }
    return { guide: GUIDE.zone, body: firstTime(t) + (live() ? '' : '<p class="muted">Waiting for the picture…</p>'),
      status: err, statusErr: !!err,
      primary: { label: 'Set it up', act: 'zoneGo', disabled: !live() },
      secondary: setupSkip ? { label: 'Skip (no limits)', act: 'zoneSkip' } : { label: 'Cancel', act: 'closeTask' } };
  }
  if (t.step === 'cal') {
    const secondary = setupSkip ? { label: 'Skip', act: 'calSkip' } : { label: 'Cancel', act: 'closeTask' };
    if (!headOk()) return { guide: GUIDE.cal, body: needHead(), status: looking() ? 'Looking for the head…' : '',
      primary: { label: 'Look again', act: 'lookAgain', disabled: looking() }, secondary: setupSkip ? null : secondary };
    if (sub.phase === 'small') {
      return { guide: GUIDE.cal, body: `<div class="warnbox"><b>Safe zone too small</b>Calibration needs about ${sub.need[0]}° side to side and ${sub.need[1]}° up and down,
        but the safe zone is ${sub.have[0]}° by ${sub.have[1]}°.</div>`,
        primary: { label: 'Set it again', act: 'zoneAgain' }, secondary: setupSkip ? secondary : { label: 'Cancel', act: 'closeTask' } };
    }
    if (sub.phase === 'result') { // less than all three measured: what passed is kept on Continue
      return { guide: GUIDE.cal, body: `${calResults(sub.results)}<p class="muted small caltip">${esc(sub.tip)}</p>`,
        status: esc(sub.line), statusErr: !sub.passed,
        primary: { label: 'Start again', act: 'calGo' },
        secondary: sub.prev ? { label: 'Keep the previous calibration', act: 'calKeep', two: true } : { label: 'Continue', act: 'calContinue' } };
    }
    if (sub.phase === 'run' || sub.phase === 'stopped') {
      const n = sub.done.length, run = sub.phase === 'run';
      return { guide: GUIDE.cal,
        body: `<div class="bar"><i style="width:${n / sub.total * 100}%"></i></div>
          <ul class="calsteps">${sub.all.map((w, i) => `<li class="${i < n ? 'got' : i === n && run ? 'now' : ''}"><span class="mk">${i < n ? '✓' : i === n && run ? '›' : '·'}</span><span class="w">${esc(w)}</span><span class="r">${i < n ? esc(sub.done[i]) : ''}</span></li>`).join('')}</ul>`,
        status: sub.phase === 'stopped' ? 'Stopped. Nothing was measured.' : `Step ${Math.min(n + 1, sub.total)} of ${sub.total}…`,
        statusErr: !run,
        primary: run ? { label: 'Measuring…', act: 'calGo', disabled: true } : { label: 'Start again', act: 'calGo' },
        secondary: run ? null : secondary };
    }
    const z = has(t, 'zone') ? t.zone : (entry() || {}).safe_zone || null, zoom = t.draft && t.draft.zoom;
    const e = entry();
    return { guide: GUIDE.cal,
      body: `${firstTime(t)}<p>Point the camera at something with detail, a few metres away or more.
        ${zoom ? 'It zooms all the way out first and measures there.' : 'It measures at the zoom your camera is at now.'}${z ? ' Its moves stay inside the safe zone.' : ''}</p>
        ${t.kind === 'redo-cal' && e ? `<p class="muted">Now: ${esc(calText(e.calibration))}</p>` : ''}`,
      status: err || (live() ? 'Ready? The head will move.' : 'Waiting for the picture…'), statusErr: !!err,
      primary: { label: t.kind === 'redo-cal' ? 'Run it again' : 'Start', act: 'calGo', disabled: !live() }, secondary };
  }
  if (t.step === 'saved') return { guide: GUIDE[t.kind === 'redo-zone' ? 'zone' : 'cal'],
    body: `${t.calResults ? calResults(t.calResults) : ''}<p class="savedmsg">✓ ${esc(t.msg)}</p>`, primary: { label: 'Done', act: 'closeTask' } };
  return { guide: '', body: '' };
}

// the Cameras face: the saved cameras, then the current camera's safe zone and calibration with one button each
function camerasFace() {
  const c = camNow(), m = L.manage || {}, e = entry();
  const list = st.cameras.map(cm => item('pick', cm.name, cm.name, descInput(cm.input),
    { on: cm.name === st.camera.name, tag: cm.name === st.camera.name ? 'in use' : headOk() && !cm.on_this_head ? 'new on this head' : '' })).join('');
  const row = (lab, val, btn, act, dis) => `<div class="setrow"><div class="sv"><b>${lab}</b><span title="${esc(val)}">${esc(val)}</span></div>
    <button data-act="${act}"${dis ? ' disabled' : ''}>${btn}</button></div>`;
  let rows;
  if (!headOk()) rows = row('Safe zone', 'needs the head', 'Change', 'zoneChange', true) + row('Calibration', 'needs the head', 'Run again', 'calRun', true);
  else if (!e) rows = row('Safe zone', 'not set up on this head yet', 'Set up', 'setupHead') + row('Calibration', 'not set up on this head yet', 'Set up', 'setupHead');
  else rows = row('Safe zone', descZone(e.safe_zone), e.safe_zone ? 'Change' : 'Set up', 'zoneChange')
    + row('Calibration', calText(e.calibration) + (st.calibration_note ? '; ' + st.calibration_note : ''),
      calKind(e.calibration) !== 'none' ? 'Run again' : 'Run', 'calRun');
  const act = m.mode === 'rename'
    ? `<label class="lab">New name for ${esc(st.camera.name)}</label><input type="text" id="renameIn" value="${esc(m.value)}">
       <div class="row"><button class="primary" data-act="renameSave">Save</button><button data-act="camIdle">Cancel</button><span class="err">${esc(m.error || '')}</span></div>`
    : m.mode === 'delete'
      ? `<p><b>Delete "${esc(st.camera.name)}"?</b> Its safe zones and calibrations are deleted too.</p>
       <div class="row"><button class="danger" data-act="deleteYes">Delete</button><button data-act="camIdle">Cancel</button></div>` : '';
  const err = L.errFor === 'none' ? L.err : '';
  return { guide: 'Choose a camera to use it, or add one.',
    body: `<div class="list camlist">${list}</div>
      ${c ? `<div class="cur"><div class="curhead"><b title="${esc(c.name)}">${esc(c.name)}</b>
          <span class="acts"><button class="link" data-act="rename">Rename</button><button class="link" data-act="delete">Delete</button></span></div>
        <div class="muted small one">${esc(descInput(c.input))} · zoom: ${esc(descZoom(c))}</div>
        <div class="curbody">${act || `<div class="lab">${headOk() ? 'On the ' + esc(headName()) : esc(noHead())}</div>${rows}`}</div></div>` : ''}`,
    status: err, statusErr: !!err,
    primary: { label: 'Add a camera', act: 'add' }, secondary: { label: 'Close', act: 'collapse' } };
}

// the Settings face, four settings with a hint each: the lock model (settings.json lockModel) with Change, which
// opens the lock model dialog; Look for (lockLookFor), saved on Enter or when the box loses focus (the engine cleans
// and checks it); Sticky zoom; Show grid. Then the Advanced options, two dropdowns whose choices the engine gives
// (/state lock_model), and where the other settings are
function settingsFace() {
  // the box's HTML holds the saved words only: what is being typed stays in the box itself (renderPanel puts it back
  // after a redraw), so typing never redraws the panel under the caret
  const m = st.lock_model, look = st.settings.look_for;
  return { guide: '',
    body: `<div class="setrow"><div class="sv"><b>Lock model</b><span>${esc(m.model)}${m.ready ? '' : ', loading…'}</span></div>
      <button data-act="lmChange">Change</button></div>
      <p class="muted small sethint">Which model follows the subject once it is locked. Heavy is best with obstructions and uses more of the Mac; light is easier on the Mac and best in clear conditions.</p>
      <label class="lab" for="lookIn">Look for</label><input type="text" id="lookIn" value="${esc(look)}">
      ${L.lookErr ? `<p class="err small sethint">${esc(L.lookErr)}</p>` : ''}
      <p class="muted small sethint">What Smart Tracker looks for in the picture, separated by commas. Used at once. Or click anything in the picture.</p>
      <p class="muted small sethint">Best for subjects that keep moving. For face tracking the edelkrone app works best.</p>
      ${stickyToggle()}
      <p class="muted small sethint">While locked, the zoom keeps the target the same size in the picture. RB / R1 on the controller or the Z key switch it too.</p>
      ${gridToggle()}
      <p class="muted small sethint">Draws a grid in thirds on the picture.</p>
      <div class="lab advlab">Advanced options</div>
      ${advRow('frameSize', 'Frame size', m.frame_sizes, m.frame_size)}
      <p class="muted small sethint">Sizes can't be compared between models. Heavy is still the stronger one at 512.</p>
      ${advRow('picRate', 'Pictures per second', m.picture_rates, m.picture_rate)}
      <p class="muted small sethint">How many pictures a second are used while locked. If the Mac runs hot, use the light model${m.picture_rates.includes(15) ? ' first, then 15 (for clear conditions)' : ''}.</p>
      ${L.advErr ? `<p class="err small sethint">${esc(L.advErr)}</p>` : ''}
      <p class="muted small sethint setmore">More settings are in the settings.json file in Smart Tracker's folder; the README explains them.</p>`,
    primary: { label: 'Close', act: 'collapse' }, secondary: null };
}
// one dropdown: greyed out with a single choice; a value that is not offered (set by hand in settings.json) is shown
// but can't be chosen. The default is the first choice
const advRow = (id, label, offered, now) => `<div class="setrow"><label class="sv" for="${id}"><b>${label}</b></label>
  <select id="${id}"${offered.length < 2 ? ' disabled' : ''}>${offered.includes(now) ? '' : `<option value="" selected disabled>${now ? esc(now) : 'No limit'}</option>`}${offered.map((v, i) =>
    `<option value="${v}"${v === now ? ' selected' : ''}>${v}${i || offered.length < 2 ? '' : ' (default)'}</option>`).join('')}</select></div>`;
async function advSave(name, args) {
  L.advErr = '';
  try { st = await api('/setup/' + name, args); } catch (e) { L.advErr = e.message; }
  forget(); render(); // the dropdown shows the value in use again, also after a refusal
}
// sticky zoom (POST /sticky_zoom, as the Z key and the pad's RB / R1): its state from /state, so the switch follows them;
// off without a tracking controller (no camera or head)
const stickyToggle = () => { const on = !!(st.tracking && st.tracking.sticky_zoom && st.tracking.sticky_zoom.on);
  return `<button class="gridtog tog${on ? ' on' : ''}" data-act="stickyZoom" role="switch" aria-checked="${on}"${st.tracking ? '' : ' disabled'}><em>Sticky zoom</em><span class="sw"><i></i></span></button>`; };
const gridToggle = () => `<button class="gridtog tog${st.settings.show_grid ? ' on' : ''}" data-act="showGrid" role="switch" aria-checked="${!!st.settings.show_grid}" title="Draw a grid in thirds on the picture"><em>Show grid</em><span class="sw"><i></i></span></button>`;
// Look for, typed: sent when the box loses focus (Enter takes the focus away); a refusal says why under the box and the
// words in use come back
async function lookForSave() {
  const v = L.lookFor; if (v === null) return;
  L.lookFor = null;
  try { await api('/setup/look-for', { text: v }); L.lookErr = ''; } catch (e) { L.lookErr = e.message; }
  poll1();
}

// the lock model dialog: at the first start alone on the page (settings.json has no lockModel yet), the
// recommended model pre-selected; from Settings over the page, the model in use pre-selected
const LM = [['heavy', 'Heavy', 'Best with obstructions. Uses more of the Mac.'],
  ['light', 'Light', 'Easier on the Mac. Best in clear conditions.']];
let lmHtml = '';
function renderLockModel() {
  const m = st.lock_model, first = !!m && !m.chosen, show = first || L.lm;
  document.body.classList.toggle('lmonly', first);
  let html = '';
  if (show) {
    const pick = L.lmPick || (first ? m.recommended : m.model);
    html = `<div class="lmbox" role="dialog" aria-modal="true" aria-labelledby="lmT"><div class="ph"><span class="brand" id="lmT">Choose the lock model</span></div>
      <div class="pbody">${first ? `<div class="tutnew">New here? ${tutLink('tutFirst', 'tuttext', 'Watch the tutorial')}</div>` : ''}<div class="guide">The lock follows the subject once you have picked it.</div><div class="list">
        ${LM.map(([k, label, sub]) => item('lmPick', k, label, sub, { radio: true, on: pick === k, tag: k === m.recommended ? 'Recommended' : '', rec: true })).join('')}</div>
        <p class="muted small">You can change this later in Settings.</p>
        <p class="muted small">If the Mac runs hot, choose Light${m.picture_rates.includes(15) ? '; after that, 15 pictures per second (Settings, Advanced options)' : ''}.</p></div>
      <div class="pfoot"><div class="slot sec">${first ? '' : fbtn({ label: 'Cancel', act: 'lmCancel' }, false)}</div><div class="slot pri">${fbtn({ label: 'Continue', act: 'lmOk' }, true)}</div></div></div>`;
  }
  const el = $('#lm');
  el.className = show ? (first ? 'only' : 'over') : '';
  if (html !== lmHtml) { el.innerHTML = html; lmHtml = html; }
}

// ---------- rendering ----------
// redraw everything from scratch (the cached HTML would keep a lost page's disabled buttons)
function forget() { panelHtml = null; for (const id of ['#picOverlay', '#arrows', '#stop', '#say', '#talk', '#wt']) { const e = $(id); if (e) e.dataset.html = '\u0000'; } }
// the program is gone: every action off and the status bar unknown, in place (nothing moves); Stop stays
// pressable, it says it did not reach the program
function looksGone() {
  if (!lost) return;
  document.querySelectorAll('#panel button, #panel input, #panel select, #cmdrow input, #cmdGo, #talk, #arrows button').forEach(e => { e.disabled = true; });
  document.querySelectorAll('#panel a.item').forEach(e => { e.style.pointerEvents = 'none'; e.style.opacity = '.4'; });
  document.querySelectorAll('#devbox .v').forEach(e => { e.textContent = '–'; });
  document.querySelectorAll('#devbox .why').forEach(e => { e.textContent = ''; });
  document.querySelectorAll('#devbox .cell').forEach(e => { e.title = GONE; });
  $('#poseTag').hidden = true;
}
// the walkthrough starts when a new camera's setup is over: its "saved" step (finished, or skipped through) ended
function wtWatch() {
  const t = T(), saved = !!t && (t.kind === 'first' || t.kind === 'new') && t.step === 'saved';
  if (saved) WT.arm = true;
  else if (WT.arm) { WT.arm = false; wtStart(); }
}
function render() { if (!st) return; renderLockModel(); wtWatch(); renderPanel(); if (pad) showPadFocus(); renderPicture(); renderBar(); renderDebug(); looksGone(); if (RECTS && st.sim) rects(); }

// the no-drift check (?rects=1, the simulator only): where the fixed things are, and any text that is cut off
const RECTS = new URLSearchParams(location.search).get('rects') === '1';
function rects() {
  const r = sel => { const e = $(sel); if (!e) return null; const b = e.getBoundingClientRect(); return [b.left, b.top, b.width, b.height].map(Math.round).join(','); };
  const cut = [...document.querySelectorAll('button, .lbl, .srow .val, .cell .v, .sv span, .ttl, .ctx, .one, .curhead b, #say div, .guide, #panel .status, #devbox .v, #devbox .why')]
    .filter(e => e.offsetParent && (e.scrollWidth > e.clientWidth + 1 || e.scrollHeight > e.clientHeight + 1 && getComputedStyle(e).overflow === 'hidden'))
    .map(e => (e.id || e.className || e.tagName) + ':' + e.textContent.trim().slice(0, 40));
  document.body.dataset.rects = JSON.stringify({ pri: r('.slot.pri button'), sec: r('.slot.sec button:not(.backarrow)'), backarrow: r('.slot.sec .backarrow'), pic: r('#pic'), cmd: r('#cmdIn'), go: r('#cmdGo'),
    talk: r('#talk'), stop: r('#stop'), devbox: r('#devbox'), panel: r('#panel'), task: taskKey(), open: st.open, cut });
}

const BACK_ICON = '<svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M19 12H5M11 6l-6 6 6 6"/></svg>';
function backBtn(b, off) { // icon only, left of the step's other buttons; disabled in place (nothing moves)
  if (!b) return '';
  return `<button class="backarrow" data-act="back"${b.b ? ' data-b="1"' : ''} title="Back" aria-label="Back"${b.disabled || off ? ' disabled' : ''}>${BACK_ICON}</button>`;
}
function fbtn(b, primary, off) {
  if (!b) return '';
  if (off) b = Object.assign({}, b, { disabled: true });
  const hint = pad ? padBadge(primary ? 'confirm' : 'back') : '';
  return `<button class="${primary ? 'primary' : ''}${b.two ? ' two' : ''}" data-act="${b.act}"${b.disabled ? ' disabled' : ''}>${hint}<span class="lbl">${esc(b.label)}</span>${!pad && primary ? '<kbd>Enter</kbd>' : ''}</button>`;
}

// the gear of the strip's Settings entry: drawn for this page (no outside source), in the camera icon's style
const GEAR_ICON = '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"><path d="M19.0 10.3L21.5 10.5L21.5 13.5L19.0 13.7L18.2 15.7L19.8 17.6L17.6 19.8L15.7 18.2L13.7 19.0L13.5 21.5L10.5 21.5L10.3 19.0L8.3 18.2L6.4 19.8L4.2 17.6L5.8 15.7L5.0 13.7L2.5 13.5L2.5 10.5L5.0 10.3L5.8 8.3L4.2 6.4L6.4 4.2L8.3 5.8L10.3 5.0L10.5 2.5L13.5 2.5L13.7 5.0L15.7 5.8L17.6 4.2L19.8 6.4L18.2 8.3z"/><circle cx="12" cy="12" r="3"/></svg>';
const CAM_ICON = '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="1.8"><rect x="2.5" y="7" width="13" height="10" rx="2"/><path d="M15.5 10.5l6-3v9l-6-3z"/></svg>';
// the play sign of the Tutorial entry, drawn in the same style
const PLAY_ICON = '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"><circle cx="12" cy="12" r="9.5"/><path d="M9.8 8l6.4 4-6.4 4z"/></svg>';
// which face the panel shows and its title; the step rows only on the Setup face
function face() {
  const t = T();
  if (L.settings) return { title: 'Settings', rows: null };
  if (!t) return { title: 'Cameras', rows: null };
  if (t.kind === 'first') return { title: 'Smart Tracker', rows: ROWS };
  if (isSetup(t)) return { title: t.kind === 'new' ? 'Add a camera' : 'Set up for this head', rows: ROWS.slice(1), back: true };
  return { title: t.kind === 'redo-zone' ? 'Change the safe zone' : 'Run the calibration again', rows: null,
    context: `${esc(st.camera.name)}${headOk() ? ' on the ' + esc(headName()) : ''}` };
}

// the Head and the Controller, above the footer in both faces (V1): its name with the dot, a reason line when it
// can't be driven; the controller's state with the mock's "press any button" hint when there is none
function devBox() {
  const cell = (cls, lab, val, why, title) => `<div class="cell ${cls}" title="${esc(title || why || '')}"><span class="lab">${lab}</span>`
    + `<span class="v">${val}</span><span class="why">${esc(why || '')}</span></div>`;
  const fault = headOk() && st.head.fault; // the head is there but can't move (radio link lost, needs a power cycle)
  const ok = headOk() && !fault;
  const gone = !headOk() && st.head.lost; // the driver lost its connection: looked for again
  const val = fault ? esc(st.head.fault_word || '') : headOk() ? esc(headName().replace(/ head$/, ''))
    : gone ? 'connection lost' : looking() ? 'looking…' : 'not found';
  // a short hint from the full sentence (the tooltip has it whole)
  const full = fault || (headOk() ? '' : gone ? LOST : looking() ? 'Looking for the head…' : noHead());
  const why = fault ? (st.head.fault_hint || '')
    : headOk() ? '' : gone ? 'Looking for it again…' : looking() ? 'Looking for the head…' : headWhy();
  // Look again: at once; its place kept when the head is there, so nothing moves
  const look = `<button class="look" data-act="lookAgain"${headOk() ? ' style="visibility:hidden" tabindex="-1"' : ''}${looking() ? ' disabled' : ''}>Look again</button>`;
  return `<div class="devbox" id="devbox">${cell('head', 'Head', `<span class="dot${ok ? '' : ' off'}"></span><span class="vt">${val}</span>${look}`, why, ok ? st.head.describe : full)}`
    + `${cell('pad', 'Controller', pad ? 'connected' : 'none', pad ? '' : 'Turn it on and press any button.')}</div>`;
}

let panelHtml = '', panelDraw = false; // panelDraw: the panel is being redrawn (a box losing focus to that is not the user leaving it)
function renderPanel() {
  const p = $('#panel');
  const ae = document.activeElement, active = ae && (ae.tagName === 'INPUT' || ae.id === 'tutLink') && p.contains(ae) ? ae.id : null, caret = active && ae.tagName === 'INPUT' ? ae.selectionStart : null;
  const open = st.open;
  let html;
  if (!open) {
    const busy = !!T();
    html = `<button class="rail" data-act="expand" title="${busy ? 'Open setup' : 'Cameras'}"><span class="ra">»</span><span class="rcam">${CAM_ICON}</span>
      <span class="rlab">${busy ? 'Setup' : 'Cameras'}</span>${busy ? '<span class="rdot"></span>' : ''}</button>
      <button class="rail rset" data-act="settings" title="Settings"><span class="rcam">${GEAR_ICON}</span><span class="rlab">Settings</span></button>
      ${tutLink('tutLink', 'rail rset', `<span class="rcam">${PLAY_ICON}</span><span class="rlab">Tutorial</span>`)}`;
  } else {
    const v = view(), f = face();
    const rows = f.rows ? `<ol class="steps">${f.rows.map(([k, label], i) => {
        const { state, val } = rowInfo(k);
        return `<li><div class="srow ${state}"><span class="num">${i + 1}</span><span class="nm">${label}</span><span class="val">${esc(val || '')}</span><span class="mk">${MARK[state]}</span></div></li>`;
      }).join('')}</ol>` : f.context ? `<div class="ctx">${f.context}</div>` : '';
    html = `<div class="ph">${f.back ? `<button class="link back" data-act="cameras">‹ Cameras</button><span class="ttl">${f.title}</span>` : `<span class="brand">${f.title}</span>`}
        ${isSetup(T()) && !L.settings ? tutLink('tutLink', 'tuttext', 'Watch the tutorial') : tutLink('tutLink', 'tuthead', `${PLAY_ICON}Tutorial`)}
        <button class="icon" data-act="collapse" title="Close the panel">«</button></div>
      ${rows}
      <div class="pbody"><div class="guide${v.fixGuide ? ' fix' : ''}">${v.guide}</div><div class="content">${v.body}</div>
        <div class="status${v.statusErr ? ' err' : v.statusOk ? ' ok' : ''}">${v.status || ''}</div></div>
      ${devBox()}
      <div class="pfoot"><div class="slot sec${v.back ? ' withback' : ''}">${backBtn(v.back, v.asking)}${fbtn(v.secondary, false, v.asking)}</div><div class="slot pri">${fbtn(v.primary, true, v.asking)}</div></div>`;
  }
  p.className = open ? 'open' : 'closed';
  if (html !== panelHtml) {
    panelDraw = true; p.innerHTML = html; panelHtml = html; panelDraw = false;
    if (L.lookFor !== null && $('#lookIn')) $('#lookIn').value = L.lookFor; // Look for, half typed: kept over the redraw
    if (active && $('#' + active) && !$('#' + active).disabled) { const el = $('#' + active); el.focus(); if (caret !== null) el.setSelectionRange(caret, caret); }
  }
}

function poseNowText() { const p = pose(); return p ? `Head now: tilt ${deg(p[1])}, pan ${deg(p[0])}` : st.head.moving ? 'Head now: moving…' : 'Head now: not known yet'; }

// pan/tilt diagram: confirmed edges as lines, the finished zone shaded, the current pose as a dot.
// Pan grows to the LEFT in the head's numbers, so the x axis runs the other way.
function diagram(got) {
  const W = 150, Ht = 84, p = pose() || [0, 0];
  const pans = [p[0], ...['left', 'right'].map(k => got[k]).filter(v => v !== undefined)];
  const tilts = [p[1], ...['top', 'bottom'].map(k => got[k]).filter(v => v !== undefined)];
  const tr = st.head.tilt_range;
  const t0 = Math.min(tr ? tr[0] : p[1] - 40, ...tilts) - 2, t1 = Math.max(tr ? tr[1] : p[1] + 40, ...tilts) + 2;
  const pc = (Math.max(...pans) + Math.min(...pans)) / 2, ph = Math.max(90, (Math.max(...pans) - Math.min(...pans)) / 2 + 10);
  const X = v => (pc + ph - v) / (2 * ph) * W, Y = v => Ht - (v - t0) / (t1 - t0) * Ht;
  let s = `<line x1="${X(pc)}" y1="0" x2="${X(pc)}" y2="${Ht}" stroke="#232a33"/><line x1="0" y1="${Y((t0 + t1) / 2)}" x2="${W}" y2="${Y((t0 + t1) / 2)}" stroke="#232a33"/>`;
  if (['top', 'bottom', 'left', 'right'].every(k => got[k] !== undefined)) {
    const x0 = Math.min(X(got.left), X(got.right)), x1 = Math.max(X(got.left), X(got.right)), y0 = Y(Math.max(got.top, got.bottom)), y1 = Y(Math.min(got.top, got.bottom));
    s += `<rect x="${x0}" y="${y0}" width="${x1 - x0}" height="${y1 - y0}" fill="#5aa66f2e" stroke="#5aa66f"/>`;
  } else {
    if (got.top !== undefined) s += `<line x1="0" x2="${W}" y1="${Y(got.top)}" y2="${Y(got.top)}" stroke="#5aa66f" stroke-width="2"/>`;
    if (got.bottom !== undefined) s += `<line x1="0" x2="${W}" y1="${Y(got.bottom)}" y2="${Y(got.bottom)}" stroke="#5aa66f" stroke-width="2"/>`;
    if (got.left !== undefined) s += `<line y1="0" y2="${Ht}" x1="${X(got.left)}" x2="${X(got.left)}" stroke="#5aa66f" stroke-width="2"/>`;
  }
  if (pose()) s += `<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="4" fill="#f26b21"/>`;
  return `<svg class="diag" viewBox="0 0 ${W} ${Ht}" preserveAspectRatio="none">${s}</svg>`;
}

// why the head can't be driven now, over the picture (null: it can); goes away by itself when that ends
const LOST = 'The head\'s connection was lost: looking for it again…';
function headNotice() {
  if (lost || !st.head) return null;
  if (st.head.lost) return LOST; // the engine closed the driver and looks again (calmly): one steady sentence
  if (headOk()) return st.head.fault || null;
  // a look that failed before (why is kept while the next one runs): one steady sentence, not a flicker
  return st.head.why || !looking() ? noHead() + ' Looking for it again…' : 'Looking for the head…';
}
const LOADING_TRACKER = 'Loading the tracker…'; // on the picture while the detector loads; a head notice wins

// the picture: /video.mjpg read with fetch() and painted on the <canvas> (BLACK-FLASH-1.md). Chrome's own MJPEG <img>
// could stop painting with no event (black until a reload). The canvas is never cleared, so a late or bad frame leaves
// the last picture up; decoding keeps only the newest frame (no added delay); nothing painted for 2 s: the stream is
// dropped and opened again (backing off to 4 s), with a small note over the last picture
const PIC_STALL_MS = 2000, CRLF2 = [13, 10, 13, 10];
const pic = { want: '', ctl: null, drawn: 0, opened: 0, tries: 0, timer: null, busy: false, next: null,
  last: null, bytes: 0, parts: 0, bad: 0 }; // last: the newest painted frame (for a lost canvas); counts since it
const bust = u => u + (u.includes('?') ? '&' : '?') + Date.now();
const picLog = why => console.warn(`[picture] ${new Date().toTimeString().slice(0, 8)} ${why}; since the last painted frame `
  + `(${Math.round(performance.now() - pic.drawn)} ms): ${pic.bytes} bytes, ${pic.parts} frames received, ${pic.bad} undecodable`);
// a 2D canvas lost under memory pressure comes back blank: paint the last frame again
$('#scene').addEventListener('contextrestored', () => { if (pic.last) $('#scene').getContext('2d').drawImage(pic.last, 0, 0); });
$('#scene').addEventListener('contextlost', () => console.warn('[picture] canvas context lost'));
function picOpen() {
  if (pic.ctl) pic.ctl.abort();
  clearTimeout(pic.timer); pic.timer = null; pic.ctl = null;
  if (!pic.want) return;
  const ctl = pic.ctl = new AbortController();
  pic.opened = performance.now(); // the watchdog's next reconnect counts from this one
  picRead(ctl).then(() => 'stream ended', e => 'stream failed: ' + e).then(why => { // ended, failed or dropped: open it again, later
    if (!ctl.signal.aborted) picLog(why);
    if (pic.ctl === ctl && pic.want && !pic.timer) pic.timer = setTimeout(picOpen, Math.min(4000, 500 * 2 ** pic.tries++));
  });
}
async function picRead(ctl) {
  const r = await fetch(bust(pic.want), { cache: 'no-store', signal: ctl.signal });
  if (!r.ok || !r.body) throw new Error('HTTP ' + r.status);
  const rd = r.body.getReader();
  let buf = new Uint8Array(0);
  for (;;) {
    const { done, value } = await rd.read();
    if (done) return;
    pic.bytes += value.length;
    const b = new Uint8Array(buf.length + value.length); b.set(buf); b.set(value, buf.length); buf = b;
    for (;;) { // whole parts: "--f", headers with Content-Length, a blank line, the JPEG
      let he = -1;
      for (let i = 0; i + 3 < buf.length; i++) if (CRLF2.every((c, k) => buf[i + k] === c)) { he = i; break; }
      if (he < 0) break;
      const m = /Content-Length:\s*(\d+)/i.exec(new TextDecoder().decode(buf.subarray(0, he)));
      if (!m) { buf = buf.subarray(he + 4); continue; } // not a part's head: skip it
      const end = he + 4 + Number(m[1]);
      if (buf.length < end) break;
      picFrame(buf.slice(he + 4, end)); buf = buf.subarray(end);
    }
    if (buf.length > 16e6) throw new Error('no frame in 16 MB'); // garbage: open the stream again
  }
}
async function picFrame(jpg) { // one decode at a time; frames that arrive meanwhile: only the newest is kept
  pic.next = jpg; pic.parts++;
  if (pic.busy) return;
  pic.busy = true;
  while (pic.next) {
    const j = pic.next; pic.next = null;
    try {
      const bm = await createImageBitmap(new Blob([j], { type: 'image/jpeg' }));
      const c = $('#scene');
      if (pic.want) {
        if (c.width !== bm.width || c.height !== bm.height) { c.width = bm.width; c.height = bm.height; }
        c.getContext('2d').drawImage(bm, 0, 0);
        pic.drawn = performance.now(); pic.tries = 0; $('#picNote').hidden = true;
        pic.bytes = pic.parts = pic.bad = 0; pic.last?.close(); pic.last = bm; // kept for a lost canvas
      } else bm.close();
    } catch (e) { pic.bad++; /* a frame that does not decode: skipped, the last picture stays */ }
  }
  pic.busy = false;
}
setInterval(() => { // the watchdog: nothing painted for 2 s (stream open, tab shown): say so (until a frame), reconnect
  const now = performance.now(), late = !!pic.want && !lost && now - pic.drawn > PIC_STALL_MS;
  $('#picNote').hidden = !late;
  if (late && now - pic.opened > PIC_STALL_MS && pic.ctl && !pic.timer) { picLog('watchdog: reconnecting'); pic.ctl.abort(); }
}, 500);
function renderPicture() {
  const o = $('#picOverlay'), t = T(), cam = st.camera;
  let html = '';
  const con = cam.connecting;
  if (lost) html = `<div class="waiting">${esc(GONE)}</div>`;
  else if (con && con.kind === 'phone') {
    const url = cam.phone_url || '';
    html = `<div class="qr"><img src="/qr.svg?u=${encodeURIComponent(url)}" alt="QR code" width="168" height="168"><div><b>Scan this code with the phone that sits on the head.</b>
      <div class="u">${esc(url)}</div><div class="w">Waiting for the phone…</div></div></div>`;
  } else if (con) html = `<div class="waiting">${esc(con.text)}${cam.error ? `<div class="muted small">${esc(cam.error)}</div>` : ''}</div>`;
  else if (!cam.live) html = t && t.kind === 'new' ? '<div class="waiting">The new camera\'s picture shows here once it is connected.</div>'
    : '<div class="empty"><h2>No camera yet</h2><p>The picture shows here as soon as a camera is connected.</p></div>';
  const hn = headNotice() || (!lost && trackerLoading() ? LOADING_TRACKER : null);
  if (hn) html = `<div class="waiting" id="headNote">${esc(hn)}</div>` + html;
  if (o.dataset.html !== html) { o.innerHTML = html; o.dataset.html = html; }
  // a hidden tab (Page Visibility API) drops its stream: each open tab's MJPEG holds one of the browser's ~6
  // connections per host, and with them all taken every other request (/state, commands) queues forever
  // (a hidden tab keeps its last picture for when it is shown again; no camera: the old picture is dropped)
  const img = $('#scene'), want = cam.live && !document.hidden ? (DEBUG ? '/video.mjpg?debug=1' : '/video.mjpg') : '';
  if (want !== pic.want) { pic.want = want; pic.tries = 0; pic.drawn = performance.now(); img.hidden = !want; if (!cam.live) { img.width = img.height = 0; pic.last?.close(); pic.last = null; } picOpen(); }
  img.style.visibility = lost ? 'hidden' : ''; // the program is gone: no dead picture; in place
  $('#pic').classList.toggle('live', cam.live);
  const a = $('#arrows'), show = canMove() && !calibrating();
  a.hidden = !show;
  // the controls overlay: how to drive with what is connected; can be minimised (remembered)
  const kb = k => `<kbd class="hk">${k}</kbd>`;
  // lock on: only while picking is allowed (not while the safe zone or the calibration is set up)
  // (LOCK-HINT-PLAN.md: a tapped Space locks on, held it talks; Enter still locks on, not listed)
  const lockRow = picking() && (pad ? [padBadge('lock'), '', 'lock on'] : [kb('Space'), 'or click', 'lock on']);
  const rows = pad
    ? [[padBadge('moveStick'), 'Right stick', 'move the head'], zoomable() && [padBadge('zoomStick'), 'Left stick', 'zoom'], lockRow]
    : [[kb('← ↑ ↓ →'), '', 'move the head'], zoomable() && [kb('W') + kb('S'), 'or Scroll', 'zoom'], lockRow,
      aiKey() && [kb('Space'), 'held', 'talk']];
  const inv = st.settings.invert_y;
  const ah = !show ? '' : helpMin ? `<button class="hmin" data-act="helpToggle" title="Show the controls">Controls</button>`
    : `<div class="hhead"><span>Controls</span><button class="hx" data-act="helpToggle" title="Hide the controls">–</button></div>
    ${pad ? '' : `<div class="apad"><button data-act="move" data-arg="0,${JOG_DEG}" class="u" title="Up">▲</button><button data-act="move" data-arg="-${JOG_DEG},0" class="l" title="Left">◀</button>
    <button data-act="move" data-arg="${JOG_DEG},0" class="r" title="Right">▶</button><button data-act="move" data-arg="0,-${JOG_DEG}" class="d" title="Down">▼</button></div>`}
    <ul class="hrows">${rows.filter(Boolean).map(r => `<li><span class="hk1">${r[0]}${r[1] ? `<em>${r[1]}</em>` : ''}</span><span class="hk2">${r[2]}</span></li>`).join('')}</ul>
    ${pad ? `<button class="tog${inv ? ' on' : ''}" data-act="invertY" role="switch" aria-checked="${inv}" title="Up on the stick tilts down, and down tilts up"><span class="hk1">${padBadge('invertY')}<em>Invert Y axis</em></span><span class="sw"><i></i></span></button>` : ''}
    <button class="link wtagain" data-act="wtAgain">${WT_TEXT.again}</button>`;
  a.classList.toggle('min', !!helpMin);
  if (a.dataset.html !== ah) { a.innerHTML = ah; a.dataset.html = ah; }
  updatePose();
  renderHint();
  renderWalk();
  // the camera in use, top right of the picture; opens the panel (the Cameras list, or the setup in progress)
  const c = camNow(), ct = $('#camTag'), ch = `${CAM_ICON}<span>${esc(c ? c.name : 'No camera')}</span>`;
  if (ct.dataset.html !== ch) { ct.innerHTML = ch; ct.dataset.html = ch; }
  ct.disabled = lost;
}

function updatePose() {
  const tag = $('#poseTag'), show = canMove(), p = pose();
  tag.hidden = !show;
  if (show) tag.textContent = (p ? `head: tilt ${deg(p[1])}  pan ${deg(p[0])}` : st.head.moving ? 'head: moving' : 'head: not known yet') + (zoomable() ? `  zoom ${st.zoom.x.toFixed(1)}x` : '');
}

// ---------- the first-time walkthrough on the picture (WALKTHROUGH-PLAN.md) ----------
// After a camera has been added (a setup of kind first / new reached its "saved" step and that ended), and from
// "Show me how": one prompt at a time at the lower centre of the picture, with the pictures of what is connected
// (the controller's, else the keyboard and mouse ones). A prompt goes the moment its action happened; nothing is
// blocked (every control works as normal); Skip (the X button, the X key, a click) ends it all. It hides while a
// setup step is open or there is no picture, and carries on afterwards; a reload ends it. Kept in the page only.
// Every sentence it shows, in one place:
const WT_TEXT = {
  move: 'Move the camera', zoom: 'Zoom in and out', find: 'Find something to track', lock: 'Lock on', stop: 'Stop',
  say: 'Say or type what to follow', skip: 'Skip', again: 'Show me how',
  or: 'or', example: '"follow the train"', box: 'or type in the box below',
};
const WT_ORDER = ['move', 'zoom', 'find', 'lock', 'stop', 'say'];
const WT = { on: false, arm: false, done: {} }; // on: running; arm: a new camera's "saved" step is showing
function wtStart() { WT.on = true; WT.done = {}; if (st) renderWalk(); }
function wtEnd() { WT.on = false; WT.done = {}; if (st) renderWalk(); }
function wtNote(what) { if (WT.on) WT.done[what] = true; } // the user did it (the page's own sends)
const wtLocked = () => { const tr = st && st.tracking, lk = tr && tr.lockon && tr.lockon.lock; return !!lk && lk.state !== 'lost'; };
// a white box shows: what RT / Space / Enter / a click would grab now (smart_tracker/controller.py _draw_lock: the crosshair, a
// preview that found something, for the way of taking it the page sends now, nothing locked) and the server drew it in
// its last picture (preview.drawn); its preview, else null. The RT hint and the pad's pulse both follow this one answer
function whiteBox() {
  const lo = st && st.tracking && st.tracking.lockon, p = lo && lo.preview;
  return lo && lo.crosshair && p && p.ok && p.box && p.drawn !== false && !wtLocked() && p.how === (aim ? 'click' : pad ? 'rt' : 'enter') ? p : null;
}
const wtBox = () => !!whiteBox();
// the small picture on the white box (LOCK-HINT-PLAN.md): the button that takes what is in it, laid on the page (not
// drawn into the frame) just above the box's top-left corner, with the click's mapping of the picture (object-fit:
// contain, any shape). Quiet on purpose: small, see-through, no animation; it never catches a click. It is there
// only while the box is, and moves with it (each /state)
const HINT_PX = 40; // its size at most; smaller on a small picture (twice the first 20)
// the white box as it is on screen: whiteBox() while picking is allowed, over a picture that shows; null otherwise. The
// RT hint (renderHint) and the pad's pulse (pulseOnCandidate) both use it, so they cannot disagree
function shownBox() {
  const img = $('#scene'), p = !lost && canMove() && picking() ? whiteBox() : null;
  return p && !img.hidden && img.width && img.getBoundingClientRect().width ? p : null;
}
function renderHint() {
  const el = $('#lockHint'), img = $('#scene'), p = shownBox();
  const b = img.getBoundingClientRect(), pic = $('#pic').getBoundingClientRect();
  // no picture for the pointer's box: it is white and clickable, but needs no icon (2026-11-29)
  if (!p || p.how === 'click' || img.hidden || !b.width || !img.width) { el.hidden = true; return; }
  const k = Math.min(b.width / img.width, b.height / img.height);
  const w = img.width * k, h = img.height * k;
  const x0 = b.left - pic.left + (b.width - w) / 2, y0 = b.top - pic.top + (b.height - h) / 2;
  const size = Math.max(20, Math.min(HINT_PX, Math.round(h / 13.5)));
  const left = Math.max(x0, Math.min(x0 + w - size, x0 + p.box[0] * k));
  const top = Math.max(y0, Math.min(y0 + h - size, y0 + p.box[1] * k - size - 3));
  const src = `prompts/${p.how === 'enter' ? 'keyboard_space' : padImg('lock')}.svg`; // rt: the controller's lock button
  if (el.getAttribute('src') !== src) el.setAttribute('src', src);
  el.dataset.how = p.how;
  Object.assign(el.style, { left: Math.round(left) + 'px', top: Math.round(top) + 'px', width: size + 'px', height: size + 'px' });
  el.hidden = false;
}
const wtLeftOut = {
  move: () => !headOk() || !!st.head.fault, // the head can't be driven
  zoom: () => !zoomable(),                  // the camera's zoom is fixed
  find: () => false, lock: () => false,
  stop: () => !wtLocked(),                  // nothing (still) locked: nothing to stop
  say: () => !aiKey(),                      // no OpenAI key
};
const wtDone = {
  move: () => !!WT.done.move, zoom: () => !!WT.done.zoom,
  find: () => !!WT.done.lock || wtBox(), // falls back to here when the white box goes before it is used
  lock: () => !!WT.done.lock, stop: () => !!WT.done.stop, say: () => !!WT.done.say,
};
// the prompt to show now (null: none); ends the walkthrough when every prompt is done or left out
function wtNow() {
  if (!WT.on || !st) return null;
  if (wtLocked()) WT.done.lock = true;
  const k = WT_ORDER.find(n => !wtLeftOut[n]() && !wtDone[n]());
  if (!k) { WT.on = false; WT.done = {}; return null; }
  return k;
}
const wtHidden = () => lost || !!T() || !live(); // a setup step open, no picture: hidden, not ended
const wtShowing = () => !!st && WT.on && !wtHidden() && !!wtNow();
const WT_IMG = (n, cls) => `<img class="wti${cls ? ' ' + cls : ''}" src="prompts/${n}.svg" alt="" draggable="false">`;
const WT_KEYS = cls => `<span class="wtarrows ${cls || ''}">${WT_IMG('keyboard_arrow_up', 'ka u')}${WT_IMG('keyboard_arrow_left', 'ka l')}`
  + `${WT_IMG('keyboard_arrow_down', 'ka d')}${WT_IMG('keyboard_arrow_right', 'ka r')}</span>`;
const WT_OR = (t = WT_TEXT.or) => `<span class="wtor">${esc(t)}</span>`;
function wtPics(k) {
  if (pad) return {
    move: WT_IMG(padImg('moveStick'), 'a-wobble'), zoom: WT_IMG(padImg('zoomStick'), 'a-updown'),
    find: WT_IMG(padImg('moveStick'), 'a-wobble small'), lock: WT_IMG(padImg('lock'), 'a-pull'),
    stop: WT_IMG(padImg('back'), 'a-press'), say: WT_IMG(padImg('talk'), 'a-held') + WT_OR(WT_TEXT.example),
  }[k];
  return {
    move: WT_KEYS('a-turn'), zoom: WT_IMG('keyboard_w', 'a-press') + WT_IMG('keyboard_s', 'a-press two') + WT_OR() + WT_IMG('mouse_scroll_vertical', 'a-updown'),
    find: WT_KEYS('a-turn') + WT_OR() + WT_IMG('mouse', 'a-slide'), lock: WT_IMG('keyboard_space', 'a-press') + WT_OR() + WT_IMG('mouse_left', 'a-press'),
    stop: WT_IMG('keyboard_escape', 'a-press'), say: WT_IMG('keyboard_space', 'a-held') + WT_OR(WT_TEXT.box),
  }[k];
}
function renderWalk() {
  const el = $('#wt');
  if (!el) return;
  const k = !wtHidden() ? wtNow() : null;
  const html = !k ? '' : `<div class="wtpics">${wtPics(k)}</div><div class="wtsay">${esc(WT_TEXT[k])}</div>`
    + `<button class="wtskip" data-act="wtSkip">${esc(WT_TEXT.skip)}${WT_IMG(pad ? padImg('skip') : 'keyboard_x', 'sk')}</button>`;
  el.hidden = !k;
  el.classList.toggle('up', k === 'lock'); // the lock-on prompt points up at the white box
  el.dataset.step = k || '';
  if (el.dataset.html !== html) { el.innerHTML = html; el.dataset.html = html; }
  if (k) placeWalk(el);
}
// at the lower centre of the picture; moved left (and kept narrower) when the controls box at the bottom right is
// in the way; the lock-on prompt's pointer stays under the picture's centre
function placeWalk(el) {
  const pic = $('#pic').getBoundingClientRect(), a = $('#arrows');
  const ab = !a.hidden && a.offsetParent ? a.getBoundingClientRect() : null;
  const room = ab ? ab.left - pic.left - 16 : pic.width - 16;
  el.style.maxWidth = Math.max(160, Math.min(room, pic.width - 16)) + 'px';
  el.style.left = '0px'; // measured at the left edge: its own width, not squeezed by where it was
  const w = el.getBoundingClientRect().width;
  const left = Math.max(8, Math.min(pic.width / 2 - w / 2, (ab ? ab.left - pic.left - 8 : pic.width - 8) - w));
  el.style.left = Math.round(left) + 'px';
  el.style.setProperty('--ax', Math.round(Math.max(14, Math.min(w - 14, pic.width / 2 - left))) + 'px');
}

function renderBar() {
  const sh = `Stop ${pad ? padBadge('back') : '<kbd>Esc</kbd>'}`;
  if ($('#stop').dataset.html !== sh) { $('#stop').innerHTML = sh; $('#stop').dataset.html = sh; }
  renderCmd();
}

// the row under the picture: prompt box, Go, push to talk (STOP sits at its right end); the result shows on the picture
const PH_LONG = 'Tell it what to follow, for example: follow the train', PH_SHORT = 'for example: follow the train';
// OpenAI works the sentences out (smart_tracker/ai.py): without a key the box and the talk button are off and say why
const NO_KEY = 'Add an OpenAI API key to type or speak commands.';
const NO_KEY_HOW = 'Put OPENAI_API_KEY=your key in a file called .env in the Smart Tracker folder, then start Smart Tracker again.';
const WORKING = 'Working it out…';
const aiKey = () => !!st && !!st.ai && !!st.ai.key;
const cmdOk = () => live() && !calibrating() && !driving();
let measureCtx = null;
function renderCmd() {
  const key = aiKey(), ok = cmdOk() && key, inp = $('#cmdIn'), talk = $('#talk');
  inp.disabled = !ok; $('#cmdGo').disabled = !ok; talk.disabled = !ok || !micOK;
  if (!ok && L.listening) cancelTalk();
  const how = key ? '' : NO_KEY_HOW;
  for (const e of [inp, $('#cmd'), talk]) if (e.title !== how) e.title = how;
  measureCtx = measureCtx || document.createElement('canvas').getContext('2d');
  measureCtx.font = getComputedStyle(inp).font;
  const room = inp.clientWidth - 24, ph = !key ? NO_KEY : measureCtx.measureText(PH_LONG).width <= room ? PH_LONG : PH_SHORT;
  if (inp.placeholder !== ph) inp.placeholder = ph;
  talk.classList.toggle('on', !!L.listening);
  const th = L.listening ? '<span class="lbl">Listening… release to send</span>'
    : pad ? `${padBadge('talk')}<span class="lbl">Hold ${padLabel('talk')} to talk</span>` : '<span class="lbl">Hold <b>Space</b> to talk</span>';
  if (talk.dataset.html !== th) { talk.innerHTML = th; talk.dataset.html = th; }
  // while a sentence is at OpenAI: what was typed / heard, and that it is being worked out
  const w = L.working, c = w && !(st.command && st.command.working) ? { heard: null, text: WORKING, ok: false } : st.command;
  const heard = w && w.typed ? null : L.heard || (c && c.heard);
  const said = w && w.typed ? `"${esc(w.typed)}"` : heard ? `Heard: "${esc(heard)}"` : '';
  const say = (said ? `<div class="heard">${said}</div>` : '') + (c && c.text ? `<div class="res${c.ok ? ' ok' : ''}">${esc(c.text)}</div>` : '');
  const sb = $('#say'); if (sb.dataset.html !== say) { sb.innerHTML = say; sb.dataset.html = say; }
  sb.hidden = !say || !live();
}

function renderDebug() {
  const d = $('#debug');
  if (!DEBUG) return;
  d.hidden = false;
  const tr = st.tracking;
  d.textContent = tr ? `${tr.state} | target ${tr.target || '-'} | cam ${tr.cam_fps.toFixed(0)} fps, vision ${tr.vision_fps.toFixed(0)} fps | lock ${tr.lockon && tr.lockon.msg}\n`
    + `memory: ${tr.memory.map(m => m.label).join(', ') || '-'}\n` + tr.log.slice(-12).reverse().join('\n') : 'no tracking controller yet';
}

let flashT = 0;
function showFlash(msg) {
  const f = $('#flash'); f.textContent = msg; f.hidden = false;
  clearTimeout(flashT); flashT = setTimeout(() => { f.hidden = true; }, 1800);
}

// ---------- the head, the zoom, stop ----------
async function stop(via) {
  if (wtLocked()) wtNote('stop'); // the walkthrough's Stop prompt: the follow was stopped
  endHeldMove();
  if (L.listening) cancelTalk();
  try { const j = await api('/stop', { via: via || 'button' }); showFlash(j.was_moving ? 'Stopped: head stopped, zoom stopped' : 'Stopped'); }
  catch (e) { showFlash('Not stopped: Smart Tracker is not running.'); }
}
const JOG_DEG = 4; // a tapped arrow key / a click on an arrow on the picture: one jog of this many degrees
function moveHead(dp, dt) { // arrow keys / the arrows on the picture: a JOG_DEG jog
  if (!canMove() || calibrating()) return;
  wtNote('move');
  api('/jog', { pan: dp, tilt: dt }).catch(() => {});
}
// an arrow key / on-screen arrow held past SPACE_HOLD_MS: the head moves until it is let go, through the pad's
// right-stick path (padLoop -> POST /stick {keys: [pan, tilt]}, the same cadence, zeros on release), so the safe
// zone, the refusals, manual wins and the stick's watchdog all apply. The page sends directions only: the speed
// is the server's (smart_tracker/stick.py KEY_SPEED_DPS). A tap stays one jog. The controller's stick in use wins.
// W / S held zoom in / out the same way (POST /stick {zk: +1 / -1}: the left stick's path, its rate the server's).
let hold = null;       // { dirs: Map(key or 'ptr' -> [pan, tilt]), t: the threshold timer, on: driving }
let ptrHeld = false;   // the on-screen arrow was held: its click is not also a jog
const zkeys = new Map(); // W / S held: KeyW -> +1, KeyS -> -1, the last pressed wins
function holdStart(id, dp, dt) {
  if (!canMove() || calibrating()) return;
  hold = hold || { dirs: new Map(), t: null, on: false };
  hold.dirs.set(id, [dp, dt]);
  if (hold.on) { if (id === 'ptr') ptrHeld = true; return; }
  if (!hold.t) hold.t = setTimeout(() => { if (!hold) return; hold.t = null; hold.on = true; padZeros = 0; if (hold.dirs.has('ptr')) ptrHeld = true; }, SPACE_HOLD_MS);
}
function holdEnd(id) {
  if (!hold || !hold.dirs.delete(id) || hold.dirs.size) return;
  if (zkeys.size) { clearTimeout(hold.t); hold = null; } else endHeldMove(); // W / S still held: the zoom goes on
}
function zoomEnd(code) { if (zkeys.delete(code) && !zkeys.size && !hold) endHeldMove(); }
// every way a held arrow / W / S ends: released, blur, hidden, typing, can't move, Stop, the pad's stick
function endHeldMove(zero = true) {
  const was = (hold && hold.on) || zkeys.size > 0;
  if (hold) clearTimeout(hold.t);
  hold = null; zkeys.clear();
  if (was && zero) { stickPost(0, 0, true); padZeros = 1; padSent = performance.now(); }
}
function holdDirs() { // the held arrows as directions: [pan right +, tilt up +] (up is up whatever invert Y says)
  let p = 0, t = 0;
  for (const [dp, dt] of hold.dirs.values()) { p += dp; t += dt; }
  return [Math.sign(p), Math.sign(t)];
}
const zoomDir = () => [...zkeys.values()].pop() || 0;
let zoomT = 0;
function zoomBy(v) { // the wheel over the picture, + / - : a short burst through the zoom plugin
  if (!canMove() || calibrating() || !zoomable()) return;
  const now = performance.now(); if (now - zoomT < 60) return; zoomT = now;
  wtNote('zoom');
  api('/zoom', { v }).catch(() => {});
}

// ---------- push to talk ----------
const micOK = !!(window.isSecureContext && navigator.mediaDevices && navigator.mediaDevices.getUserMedia && window.MediaRecorder);
let stream = null, rec = null, chunks = [], tDown = 0, discard = false;
const SPACE_HOLD_MS = 250; let spaceHold = null; // Space held this long = talk, shorter = a space (the command box) / lock on
async function talkDown(via) {
  if (st && trackerLoading()) return; // too early: nothing (the picture says it is loading)
  if (st && !aiKey()) { showFlash(NO_KEY); return; }
  if (!cmdOk() || L.listening || !micOK) return;
  L.listening = via; L.heard = ''; renderCmd();
  try { stream = stream || await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true } }); }
  catch (e) { L.listening = null; L.heard = ''; renderCmd(); showFlash('The microphone is blocked'); return; }
  if (L.listening !== via) return;
  chunks = []; discard = false; rec = new MediaRecorder(stream);
  rec.ondataavailable = e => { if (e.data.size) chunks.push(e.data); };
  rec.onstop = sendVoice; rec.start(); tDown = performance.now();
}
function talkUp(via) {
  if (L.listening !== via) return;
  L.listening = null; renderCmd();
  if (rec && rec.state === 'recording') rec.stop();
}
function cancelTalk() { discard = true; L.listening = null; if (rec && rec.state === 'recording') rec.stop(); }
// Space outside the text fields (LOCK-HINT-PLAN.md): let go within SPACE_HOLD_MS = a tap, which locks on to what is in
// the white box (as Enter); held longer = push to talk. The recording starts on the key down (without an OpenAI key
// none starts and nothing is said: Space then only locks on); a tap throws it away, nothing goes to OpenAI
let spaceAt = null; // performance.now() of the Space key down while it is held, else null
function spaceDown() {
  spaceAt = performance.now();
  if (aiKey()) talkDown('space');
}
function spaceUp() {
  if (spaceAt === null) return;
  const tap = performance.now() - spaceAt < SPACE_HOLD_MS;
  spaceAt = null;
  if (!tap) { if (L.listening === 'space') talkUp('space'); return; }
  if (L.listening === 'space') { cancelTalk(); renderCmd(); }
  if (canMove() && picking() && !trackerLoading()) keyLock('space');
}
// Space tapped / Enter: lock on to what is in the white box at the centre, like RT
function keyLock(via) { if (!trackerLoading()) api('/lock', { x: 0.5, y: 0.5, via }).catch(() => {}); }
async function sendVoice() {
  if (discard) return;
  if (performance.now() - tDown < 300) return;
  const blob = new Blob(chunks, { type: rec.mimeType });
  L.working = { voice: true }; renderCmd(); wtNote('say');
  try {
    const r = await fetch('/voice', { method: 'POST', headers: { 'content-type': rec.mimeType }, body: blob });
    const j = await r.json(); L.heard = j.text || '';
  } catch (e) { /* the result shows when the state comes */ }
  L.working = null; poll1();
}

// ---------- events ----------
const ACT = {
  stop: () => stop('button'),
  expand: () => { L.settings = false; st.open = true; render(); act('expand'); },
  collapse: () => { st.open = false; L.manage = null; L.settings = false; render(); act('collapse'); },
  settings: () => { L.settings = true; L.manage = null; st.open = true; render(); act('expand'); },
  lmChange: () => { L.lm = true; L.lmPick = null; render(); },
  lmPick: k => { L.lmPick = k; render(); },
  lmCancel: () => { L.lm = false; L.lmPick = null; render(); },
  lmOk: () => { const m = st.lock_model, k = L.lmPick || (m.chosen ? m.model : m.recommended); L.lm = false; L.lmPick = null; render(); act('lock-model', { model: k }); },
  closeTask: () => act('close-task'),
  // "‹ Cameras": adding a camera that has connected asks first (Remove / Keep setting up); else it just leaves
  cameras: () => { const t = T(); if (t && t.kind === 'new' && t.step !== 'saved' && draftSaved(t)) { L.leave = { name: t.draft.name }; render(); } else act('cameras'); },
  leaveYes: () => { L.leave = null; L.formFor = null; act('cameras'); }, leaveNo: () => { L.leave = null; render(); },
  back: () => { L.formFor = null; L.leave = null; act('back'); },
  zoneChange: () => act('zone-change'), calRun: () => act('cal-run'), setupHead: () => act('setup-head'), zoneRemove: () => act('zone-remove'),
  cmdGo: async () => { const i = $('#cmdIn'), text = i.value.trim(); if (!text || !cmdOk() || !aiKey() || trackerLoading()) return; i.value = ''; L.heard = '';
    L.working = { typed: text }; renderCmd(); wtNote('say');
    try { await api('/command', { text }); L.working = null; poll1(); }
    catch (e) { L.working = null; st.command = { text: e.message, ok: false }; renderCmd(); } },
  padNext: () => act('pad', { connected: true }), padSkip: () => act('pad', { connected: false }),
  input: k => { L.focus = ['phone', 'stream', 'device'].indexOf(k); act('input', { kind: k }); },
  selectFocused: () => ACT.input(['phone', 'stream', 'device'][L.focus || 0]),
  toZone: () => act('to-zone'), devices: () => act('devices'),
  formDevice: n => formSet('device', n), formZoom: z => formSet('zoom', z),
  connect: () => { const f = L.form; if (!f) return;
    act('connect', { kind: f.kind, url: f.url, device: f.device, zoom: f.zoom, name: f.name }); },
  zoneGo: () => act('zone-go'), zoneSkip: () => act('zone-skip'), edge: () => act('edge'), zoneCancel: () => act('zone-cancel'),
  move: a => { if (ptrHeld) { ptrHeld = false; return; } const [p, t] = a.split(',').map(Number); moveHead(p, t); },
  showGrid: () => api('/show_grid', {}).then(poll1).catch(() => {}),
  stickyZoom: () => api('/sticky_zoom', { via: 'page' }).then(poll1).catch(() => {}),
  invertY: () => api('/invert_y', { via: 'page' }).catch(() => {}),
  helpToggle: () => { helpMin = !helpMin; try { localStorage.setItem(PREF + 'help-min', helpMin ? '1' : '0'); } catch (e) { /* no storage */ } renderPicture(); },
  calGo: () => act('cal-go'), calSkip: () => act('cal-skip'), calContinue: () => act('cal-continue'), calKeep: () => act('cal-keep'), zoneAgain: () => act('zone-again'), lookAgain: () => act('look-again'),
  add: () => { L.manage = null; L.leave = null; L.formFor = null; L.focus = 0; act('add'); }, pick: n => { L.manage = null; act('pick', { name: n }); },
  rename: () => { L.manage = { mode: 'rename', value: st.camera.name }; render(); const el = $('#renameIn'); if (el) { el.focus(); el.select(); } },
  renameSave: async () => { const m = L.manage, el = $('#renameIn'); const v = (el ? el.value : m.value).trim(); m.value = v;
    try { await api('/setup/rename', { old: st.camera.name, new: v }); L.manage = null; } catch (e) { m.error = e.message; } poll1(); },
  delete: () => { L.manage = { mode: 'delete' }; render(); },
  deleteYes: async () => { L.manage = null; await act('delete', { name: st.camera.name }); },
  camIdle: () => { L.manage = null; render(); },
  wtSkip: () => wtEnd(), wtAgain: () => wtStart(),
};
async function poll1() { try { st = await (await fetch('/state', { cache: 'no-store' })).json(); } catch (e) { /* keep */ } render(); }
function formSet(field, v) {
  const f = L.form; if (!f || (T() && T().sub.busy)) return;
  f[field] = v; if (!f.nameEdited) f.name = suggestName(f);
  render();
}

document.addEventListener('click', e => {
  const tut = e.target.closest('a.tut'); if (tut) { tut.blur(); return; } // back from the video, Enter is the footer's again
  const b = e.target.closest('[data-act]');
  if (!b || b.disabled || (lost && b.dataset.act !== 'stop')) return;
  const fn = ACT[b.dataset.act]; if (fn) fn(b.dataset.arg);
});
// a pointer event -> its place on the picture (0..1), or null: off the picture, on the bars beside it, or on the
// picture's own controls. The picture inside its box (object-fit: contain): any shape, e.g. a phone held upright
// in the 16:9 box; flipped pictures come flipped from the server, so this is what the user sees
function picPoint(e) {
  if (e.target.closest('[data-act], #arrows, .qr')) return null;
  const img = $('#scene'), b = img.getBoundingClientRect();
  if (!b.width || !img.width) return null;
  const k = Math.min(b.width / img.width, b.height / img.height);
  const w = img.width * k, h = img.height * k, x0 = b.left + (b.width - w) / 2, y0 = b.top + (b.height - h) / 2;
  const x = (e.clientX - x0) / w, y = (e.clientY - y0) / h;
  return x < 0 || x > 1 || y < 0 || y > 1 ? null : { x, y };
}
// click on the picture: lock on to what is there (LOCK-ON-PLAN.md)
$('#pic').addEventListener('click', e => {
  if (!canMove() || !picking() || trackerLoading()) return;
  const q = picPoint(e);
  if (q) api('/lock', { x: q.x, y: q.y, via: 'click' }).catch(() => {});
});
// the pointer over the picture: the white box shows what a click there would grab (padLoop sends it with the
// crosshair); off the picture, or a stick / arrow key / W / S used: the box goes back to the centre
let aim = null; // { x, y } on the picture while the pointer was used last over it, else null (the centre)
$('#pic').addEventListener('pointermove', e => { if (e.pointerType !== 'touch') aim = picPoint(e); });
$('#pic').addEventListener('pointerleave', () => { aim = null; });
document.addEventListener('focusin', e => { // the focus ring follows Tab in the camera choices
  if (/^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName)) endHeldMove(); // typing: the arrows are the field's now
  const b = e.target.closest('.item[data-act="input"]');
  if (b) L.focus = ['phone', 'stream', 'device'].indexOf(b.dataset.arg);
});
document.addEventListener('change', e => { // Settings, Advanced options
  if (e.target.id === 'frameSize') advSave('frame-size', { size: +e.target.value });
  if (e.target.id === 'picRate') advSave('picture-rate', { rate: +e.target.value });
});
document.addEventListener('focusout', e => { if (e.target.id === 'lookIn' && !panelDraw && e.target.isConnected) lookForSave(); });
document.addEventListener('input', e => {
  if (e.target.id === 'renameIn' && L.manage) L.manage.value = e.target.value;
  if (e.target.id === 'lookIn') { L.lookFor = e.target.value; L.lookErr = ''; }
  const f = L.form; if (!f) return;
  if (e.target.id === 'url') { f.url = e.target.value; if (!f.nameEdited) { f.name = suggestName(f); const n = $('#nameIn'); if (n) n.value = f.name; } }
  if (e.target.id === 'nameIn') { f.name = e.target.value; f.nameEdited = true; }
});
let markT = 0;
async function mark(via) {
  try { const j = await api('/mark', { via }); showFlash(`Saved debug mark #${j.mark}`); } catch (e) { /* no tracking yet */ }
}
document.addEventListener('keydown', e => {
  if (e.key === 'Escape') { e.preventDefault(); stop('Esc'); return; }
  if ($('#lm').className && e.key !== 'Enter') return; // the lock model dialog: only Enter (its Continue) and Esc (Stop)
  const el = document.activeElement, typing = el && el.tagName === 'INPUT';
  if (el && el.tagName === 'SELECT') return; // a focused dropdown: the arrows, Space and Enter are its own
  // Space (LOCK-HINT-PLAN.md): a tap locks on like Enter, held is push to talk; the recording starts at once (no words
  // lost) and is thrown away on a tap. Never a focused button's click
  if (e.key === ' ' && !typing) { e.preventDefault(); if (!e.repeat) spaceDown(); return; }
  // in the command box: a tap types a space (on release), holding Space talks as everywhere else
  if (e.key === ' ' && el && el.id === 'cmdIn') {
    e.preventDefault();
    if (!e.repeat && !spaceHold && L.listening !== 'space') spaceHold = setTimeout(() => { spaceHold = null; talkDown('space'); }, SPACE_HOLD_MS);
    return;
  }
  if (e.key === 'Enter') {
    if (el && el.id === 'cmdIn') return; // the prompt box's own form sends it
    if (el && el.id === 'renameIn') { e.preventDefault(); return ACT.renameSave(); }
    if (el && el.id === 'lookIn') { e.preventDefault(); el.blur(); return; } // saved as the box loses focus
    // a focused button handles its own Enter, except the arrows on the picture (a mouse click leaves the focus
    // there): Enter always presses the footer's primary (decision 9)
    if (el && el.tagName === 'BUTTON' && !el.closest('.pfoot') && !el.closest('#arrows')) return;
    if (el && el.classList.contains('tut')) return; // the tutorial link, reached with Tab: Enter opens it
    const b = $('.slot.pri button');
    if (b && !b.disabled) { e.preventDefault(); b.click(); return; }
    // else: lock on to what is in the white box at the centre, like RT (KEYBOARD-MOUSE-PLAN.md decision 6)
    if (!typing && !e.repeat && canMove() && picking()) { e.preventDefault(); keyLock('enter'); }
    return;
  }
  if (typing) return;
  // the walkthrough's Skip: the X key while a prompt shows (not while typing in a field)
  if (e.code === 'KeyX' && !e.metaKey && !e.ctrlKey && !e.altKey && wtShowing()) { e.preventDefault(); wtEnd(); return; }
  const zd = { KeyW: 1, KeyS: -1 }[e.code];
  if (zd && !e.metaKey && !e.ctrlKey && !e.altKey) { // W / S held: zoom in / out until let go
    if (canMove() && !calibrating() && zoomable()) {
      e.preventDefault();
      if (!e.repeat) { zkeys.delete(e.code); zkeys.set(e.code, zd); aim = null; padZeros = 0; }
    }
    return;
  }
  if (e.key === '+' || e.key === '=') { zoomBy(0.6); return; }
  if (e.key === '-' || e.key === '_') { zoomBy(-0.6); return; }
  if ((e.key === 'm' || e.key === 'M') && !e.repeat) { mark('M key'); return; }
  if ((e.key === 'z' || e.key === 'Z') && !e.repeat && !e.metaKey && !e.ctrlKey) { // sticky zoom on / off, as the pad's RB
    api('/sticky_zoom', { via: 'Z key' }).then(j => showFlash(j.on ? 'Sticky zoom on' : 'Sticky zoom off')).catch(() => {});
    return;
  }
  const k = { ArrowUp: [0, JOG_DEG], ArrowDown: [0, -JOG_DEG], ArrowLeft: [-JOG_DEG, 0], ArrowRight: [JOG_DEG, 0] }[e.key];
  if (k && canMove()) { // a tap: one jog; held: moving until let go (holdStart)
    e.preventDefault(); aim = null;
    if (!e.repeat) { if (!(hold && hold.on)) moveHead(k[0], k[1]); holdStart(e.key, k[0], k[1]); }
  }
}, true);
document.addEventListener('keyup', e => {
  const el = document.activeElement, typing = el && /^(INPUT|SELECT)$/.test(el.tagName);
  if (e.key === ' ' && !typing) { e.preventDefault(); spaceUp(); } // Space: a tap locks on, held talks; never a click
  if (e.key === ' ' && el && el.id === 'cmdIn') {
    e.preventDefault();
    if (spaceHold) { clearTimeout(spaceHold); spaceHold = null; el.setRangeText(' ', el.selectionStart, el.selectionEnd, 'end'); } // a tap: the space
    else if (L.listening === 'space') talkUp('space');
  }
  if ((e.key === '+' || e.key === '=' || e.key === '-' || e.key === '_') && zoomable()) api('/zoom', { v: 0 }).catch(() => {});
  holdEnd(e.key); zoomEnd(e.code);
}, true);
document.addEventListener('pointerdown', e => {
  if (e.button !== 0) return;
  const b = e.target.closest('#talk');
  if (b && !b.disabled) { e.preventDefault(); talkDown('talk'); }
});
document.addEventListener('pointerup', () => { if (L.listening === 'talk') talkUp('talk'); holdEnd('ptr'); });
// the on-screen arrows: press and hold = moving until let go, off the arrow or cancelled; a click = one jog (ACT.move)
document.addEventListener('pointerdown', e => {
  const b = e.button === 0 && e.target.closest('#arrows [data-act="move"]');
  ptrHeld = false;
  if (b && !b.disabled) { const [p, t] = b.dataset.arg.split(',').map(Number); holdStart('ptr', p, t); }
});
document.addEventListener('pointerout', e => {
  const b = e.target.closest('#arrows [data-act="move"]');
  if (b && !b.contains(e.relatedTarget)) holdEnd('ptr');
});
document.addEventListener('pointercancel', () => holdEnd('ptr'));
window.addEventListener('blur', () => {
  endHeldMove(); if (spaceHold) { clearTimeout(spaceHold); spaceHold = null; } spaceAt = null; if (L.listening) { cancelTalk(); renderCmd(); } });
$('#cmd').addEventListener('submit', e => { e.preventDefault(); ACT.cmdGo(); });
$('#vf').addEventListener('wheel', e => { if (!zoomable() || !canMove() || calibrating()) return; e.preventDefault(); zoomBy(e.deltaY < 0 ? 0.6 : -0.6); }, { passive: false });
window.addEventListener('resize', () => { if (st) { renderCmd(); renderHint(); } });

// ---------- the controller (Gamepad API; decision 8) ----------
// Right stick moves the head, left stick zooms (both raw to POST /stick: the server applies the dead
// zone, the mapping and invert Y; smart_tracker/stick.py), always, also while the panel is open. The lock button
// (RT / R2) locks on the crosshair, back (B / ○) stops whenever something moves and otherwise goes back (the footer's
// secondary), confirm (A / ✕) confirms (the focused choice, else the footer's primary), D-pad up / down moves between
// choices, Menu / Options opens and closes the panel, talk (LB / L1) held talks, View / Share / Create inverts Y,
// Y / △ saves a debug mark, RB / R1 switches sticky zoom (the Z key too). A browser shows a pad only after one of its
// buttons is pressed: the controller step says "press any button".
// The buttons by what they do, at their index in the browser's standard mapping: the same index on an Xbox pad, a
// DualShock 4 and a DualSense (measured on a DualShock 4 in Chrome, USB and Bluetooth), so the input is one table.
// The via words the page sends with them (B, Y, RB, View, rt) are the API's names for these buttons, whatever the pad
const BTN = { confirm: 0, back: 1, skip: 2, mark: 3, talk: 4, stickyZoom: 5, lock: 7, invertY: 8, menu: 9, up: 12, down: 13 };
// what the page shows for each family: the label on a badge (and in text), its colour (PlayStation's shapes), the
// picture (smart_tracker/web/prompts/, Kenney's); found by the pad's id, the first that matches; any other pad: Xbox's
const PS_LOOK = {
  label: { confirm: '✕', back: '○', skip: '□', mark: '△', talk: 'L1', stickyZoom: 'R1', lock: 'R2', invertY: 'Share', menu: 'Options', moveStick: 'R', zoomStick: 'L' },
  tint: { confirm: 'ps-x', back: 'ps-o', skip: 'ps-s', mark: 'ps-t' },
  img: { lock: 'playstation_trigger_r2', back: 'playstation_button_color_circle', talk: 'playstation_trigger_l1',
    skip: 'playstation_button_color_square', moveStick: 'playstation_stick_r', zoomStick: 'playstation_stick_l_vertical' },
};
const PADS = {
  xbox: { match: /xbox|045e/i,
    label: { confirm: 'A', back: 'B', skip: 'X', mark: 'Y', talk: 'LB', stickyZoom: 'RB', lock: 'RT', invertY: 'View', menu: 'Menu', moveStick: 'R', zoomStick: 'L' },
    tint: {},
    img: { lock: 'xbox_rt', back: 'xbox_button_color_b', talk: 'xbox_lb', skip: 'xbox_button_color_x', moveStick: 'xbox_stick_r', zoomStick: 'xbox_stick_l_vertical' } },
  ps5: { match: /dualsense|0ce6|0df2/i, ...PS_LOOK, label: { ...PS_LOOK.label, invertY: 'Create' } }, // before ps4: a DualSense's id has 054c too
  ps4: { match: /054c|dualshock|dualsense|playstation|^wireless controller/i, ...PS_LOOK },
};
const padKindOf = p => Object.keys(PADS).find(k => PADS[k].match.test(p.id)) || 'xbox';
const padLabel = action => PADS[padKind].label[action];
const padImg = action => PADS[padKind].img[action];
// a badge: round for one letter or shape, a pill for a word (LB, R2, Share); a PlayStation shape in its colour
const padBadge = action => {
  const t = padLabel(action), tint = PADS[padKind].tint[action];
  return `<i class="pb${[...t].length > 1 ? ' w' : ''}${tint ? ' ' + tint : ''}">${t}</i>`;
};
const SEND_MS = 50, ACTIVE = 0.1;
let padSent = 0, padZeros = 0, padBusy = false, padWas = {}, xhairSent = 0, endN = null, padFocus = -1, padStick = false;
const AIM_MS = 250; let xhairKey = ''; // the crosshair's heartbeat: every second, and at most this often when the box moves
// pads the browser said are gone (gamepaddisconnected), by index, until it says one is back (gamepadconnected):
// after a Bluetooth drop getGamepads() can keep a stale entry (still "connected", the last stick values frozen)
const padGone = new Set();
// two pads on: the page follows the one last used (a button pressed, a stick moved past ACTIVE, from rest),
// 2026-12-14. What each pad had on last time, by index: a control held (or a stick resting off centre) is not a use.
// A stick counts past PAD_USE, a deliberate push, not ACTIVE: a resting stick can drift to ~0.1 and must not take the page
const PAD_USE = 0.5;
let padLast = null; const padOnBefore = new Map();
const padUsed = p => p.buttons.map((b, i) => (b.pressed || b.value > 0.5) && 'b' + i).concat(p.axes.map((a, i) => Math.abs(a) > PAD_USE && 'a' + i)).filter(Boolean);
function pickPad() {
  const ps = [...(navigator.getGamepads ? navigator.getGamepads() : [])].filter(p => p && p.connected && !padGone.has(p.index));
  for (const p of ps) {
    const now = padUsed(p), was = padOnBefore.get(p.index) || [];
    if (now.some(c => !was.includes(c))) padLast = p.index;
    padOnBefore.set(p.index, now);
  }
  return ps.find(p => p.index === padLast) || ps[0] || null;
}
function stickPost(x, y, keep, z, keys, zk) {
  if (padBusy && !keep) return;
  padBusy = true;
  const body = { x, y, z: z || 0 };
  if (keys && (keys[0] || keys[1])) body.keys = keys; // held arrows: directions (the server has the speed)
  if (zk) body.zk = zk;                               // W / S held
  fetch('/stick', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body), keepalive: !!keep })
    .catch(() => {}).finally(() => { padBusy = false; });
}
const pressed = (p, i) => !!(p.buttons[i] && (p.buttons[i].pressed || p.buttons[i].value > 0.5));
function somethingMoves() {
  const tr = st && st.tracking;
  return !!st && (calibrating() || st.head.moving || !!st.moving_by_itself || (tr && (tr.state !== 'idle' || (tr.lockon && tr.lockon.lock))));
}
// the choices the D-pad walks: the panel's list items and its row buttons, in order
function choices() { return st && st.open ? [...document.querySelectorAll('#panel .item:not(.addrow), #panel .setrow button, #panel .acts button, #panel .ask button, #panel .pfoot .backarrow')].filter(b => !b.disabled) : []; }
function showPadFocus() {
  document.querySelectorAll('#panel .padfocus').forEach(b => b.classList.remove('padfocus'));
  const cs = choices();
  if (padFocus >= cs.length) padFocus = cs.length - 1;
  if (pad && padFocus >= 0 && cs[padFocus]) cs[padFocus].classList.add('padfocus');
}
function padButton(name) { // name: what the button does (BTN)
  if (name === 'confirm') {
    const cs = choices(), f = padFocus >= 0 ? cs[padFocus] : null;
    const b = f || $('.slot.pri button');
    if (b && !b.disabled) b.click();
    padFocus = -1;
  } else if (name === 'back') {
    if (somethingMoves()) stop('B');
    else if (leaving()) ACT.leaveNo();
    else { const b = $('.slot.sec button:not(.backarrow)') || $('.slot.sec .backarrow[data-b]'); if (b && !b.disabled) b.click(); else if (L.manage) ACT.camIdle(); }
    padFocus = -1;
  } else if (name === 'lock') {
    if (canMove() && picking() && !trackerLoading()) api('/lock', { x: 0.5, y: 0.5, via: 'rt' }).catch(() => {});
  } else if (name === 'skip') { if (wtShowing()) wtEnd(); } // the walkthrough's Skip, only while a prompt shows
  else if (name === 'mark') mark('Y');
  else if (name === 'stickyZoom') // sticky zoom on / off (EXPERIMENT, smart_tracker/stickyzoom.py)
    api('/sticky_zoom', { via: 'RB' }).then(j => showFlash(j.on ? 'Sticky zoom on' : 'Sticky zoom off')).catch(() => {});
  else if (name === 'invertY') api('/invert_y', { via: 'View' }).catch(() => {});
  else if (name === 'menu') (st.open ? ACT.collapse : ACT.expand)();
  else if (name === 'up' || name === 'down') {
    const cs0 = choices(), n = cs0.length;
    if (padFocus < 0) padFocus = cs0.findIndex(b => b.classList.contains('focus')); // start where the page's own focus is
    if (n) padFocus = name === 'down' ? Math.min(n - 1, padFocus + 1) : Math.max(0, padFocus - 1);
    const it = choices()[padFocus];
    if (it && it.dataset.act === 'input') L.focus = ['phone', 'stream', 'device'].indexOf(it.dataset.arg);
    showPadFocus();
  }
}
function rumbleOnEnd(fe) {
  if (!fe) return;
  if (endN === null) { endN = fe.n; return; }
  if (fe.n > endN) {
    endN = fe.n; const p = pickPad(), a = p && p.vibrationActuator;
    if (a && a.playEffect) a.playEffect('dual-rumble', { duration: 600, strongMagnitude: 1.0, weakMagnitude: 1.0 }).catch(() => {});
  }
}
// something to lock on (LOCK-ASSIST-PLAN.md, 2026-12-05: the white box and the pulse together): one short pulse on
// both triggers when the white box starts showing (any source; shownBox, as its RT hint: picking allowed, nothing
// locked, drawn in the picture, the picture on screen). The box flickers with the ~3 Hz preview, so it pulses again
// only after no white box for CAND_GAP_MS. A pad without trigger motors: one short light rumble
const CAND_GAP_MS = 500;
let candGone = -Infinity; // since when no white box shows (null: one shows now)
function pulseOnCandidate() {
  const b = shownBox(), now = performance.now();
  if (!b) { if (candGone === null) candGone = now; return; }
  const fresh = candGone !== null && now - candGone >= CAND_GAP_MS;
  candGone = null;
  const p = fresh && pickPad(), a = p && p.vibrationActuator;
  if (!a || !a.playEffect) return;
  if ((a.effects || []).includes('trigger-rumble')) a.playEffect('trigger-rumble', { duration: 100, leftTrigger: 1.0, rightTrigger: 1.0 }).catch(() => {});
  else a.playEffect('dual-rumble', { duration: 100, strongMagnitude: 0.0, weakMagnitude: 0.5 }).catch(() => {});
}
function padLoop() {
  const p = pickPad(), now = performance.now(), kind = p ? padKindOf(p) : padKind;
  if (!!p !== pad || kind !== padKind) { // a pad came or went, or another family's pad is the one in use: the badges and pictures follow
    const was = pad; pad = !!p; padKind = kind;
    if (was && !pad) { // the pad dropped off: its stick and LB let go, the page as without one
      padFocus = -1; padWas = {};
      if (L.listening === 'pad') cancelTalk();
      if (padStick) { stickPost(0, 0, true); padZeros = 3; padStick = false; }
      showFlash('Controller disconnected');
    }
    if (st) render();
  }
  let x = 0, y = 0, lz = 0;
  if (p) {
    for (const [name, i] of Object.entries(BTN)) {
      const on = pressed(p, i);
      if (name === 'talk') { if (on && !padWas.talk) talkDown('pad'); else if (!on && padWas.talk) talkUp('pad'); }
      else if (on && !padWas[name]) padButton(name);
      padWas[name] = on;
    }
    x = p.axes[2] || 0; y = p.axes[3] || 0; lz = p.axes[1] || 0;
  }
  let off = Math.abs(x) > ACTIVE || Math.abs(y) > ACTIVE || Math.abs(lz) > ACTIVE;
  padStick = off;
  if (off) aim = null; // a stick used: the white box back at the centre
  // the crosshair and the white box (what RT / Space / Enter / a click would grab), with or without a controller, while
  // picking is allowed; a hidden tab does not run this loop, so the crosshair goes 2.5 s later (smart_tracker/controller.py)
  if (canMove() && picking() && !document.hidden) {
    const how = aim ? 'click' : p ? 'rt' : 'enter', where = aim ? aim.x.toFixed(3) + ',' + aim.y.toFixed(3) : '';
    if (now - xhairSent > 1000 || (how + where !== xhairKey && now - xhairSent >= AIM_MS)) {
      xhairSent = now; xhairKey = how + where;
      fetch('/crosshair', { method: 'POST', headers: { 'content-type': 'application/json' },
        body: JSON.stringify(aim ? { how, x: aim.x, y: aim.y } : { how }) }).catch(() => {});
    }
  }
  // a held arrow / W / S: ends when the pad's stick is in use (it wins, no second stream) or they no longer apply
  if ((hold || zkeys.size) && (off || !canMove() || calibrating())) endHeldMove(!off);
  if (zkeys.size && !zoomable()) zkeys.clear(); // the zoom became fixed: the next zeros stop it
  const kd = hold && hold.on ? holdDirs() : null, zk = zoomDir();
  if (kd || zk) { x = 0; y = 0; lz = 0; off = !!((kd && (kd[0] || kd[1])) || zk); }
  if (canMove()) {
    if (off) {
      padZeros = 0;
      // the walkthrough: the head driven (the right stick, held arrows), the zoom moved (the left stick, W / S)
      if ((kd && (kd[0] || kd[1])) || Math.abs(x) > ACTIVE || Math.abs(y) > ACTIVE) wtNote('move');
      if (zk || Math.abs(lz) > ACTIVE) wtNote('zoom');
      if (now - padSent >= SEND_MS) { padSent = now; stickPost(x, y, false, lz, kd, zk); }
    }
    else if (padZeros < 3 && (p || padSent) && now - padSent >= SEND_MS) { padSent = now; padZeros++; stickPost(0, 0, true); }
  }
  requestAnimationFrame(padLoop);
}
addEventListener('gamepaddisconnected', e => { if (e.gamepad) padGone.add(e.gamepad.index); stickPost(0, 0, true); });
addEventListener('gamepadconnected', e => { if (e.gamepad) padGone.delete(e.gamepad.index); });
document.addEventListener('visibilitychange', () => { if (document.hidden) { endHeldMove(); stickPost(0, 0, true); } if (st) renderPicture(); });
addEventListener('pagehide', () => { stickPost(0, 0, true); });
requestAnimationFrame(padLoop);

poll();
