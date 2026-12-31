// Offline check of the phone page's zoom glide (site/index.html): runs the page's own zoom code
// in a sandbox with a fake camera track, a fake data channel and a fake clock (60 Hz display
// frames, applyConstraints resolving after 11 ms as measured on the phone).
//   node zoom-glide.test.mjs
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import assert from 'node:assert/strict';

const html = readFileSync(new URL('./site/index.html', import.meta.url), 'utf8');
const code = html.slice(html.indexOf('// zoom (Smart Tracker'), html.indexOf('// data channel:'));
assert.ok(code.includes('ZOOM_GLIDE_S'), 'zoom section not found in site/index.html');

const FRAME_MS = 1000 / 60, APPLY_MS = 11;

function page({ min = 1, max = 10, z = 1 } = {}) {
  let now = 0;
  const timers = []; // [t, fn]
  const at = (t, fn) => { timers.push([t, fn]); timers.sort((a, b) => a[0] - b[0]); };
  const track = { z, inFlight: 0, maxInFlight: 0, applies: [], // [t, z]
    getCapabilities: () => ({ zoom: { min, max } }),
    getSettings: () => ({ zoom: track.z }),
    applyConstraints(c) {
      track.inFlight++; track.maxInFlight = Math.max(track.maxInFlight, track.inFlight);
      return new Promise((res) => at(now + APPLY_MS, () => {
        track.z = c.advanced[0].zoom; track.inFlight--; track.applies.push([now, track.z]); res();
      }));
    } };
  const reports = []; // [t, reported z, track z at that moment]
  const ctx = {
    Math, JSON, Promise,
    performance: { now: () => now },
    requestAnimationFrame: (fn) => at(Math.ceil((now + 1e-9) / FRAME_MS) * FRAME_MS, () => fn(now)),
    setInterval: () => 0,
    stream: { getVideoTracks: () => [track] },
    dc: { readyState: 'open', send: (s) => { const m = JSON.parse(s); reports.push([now, m.z, track.z]); } },
    pc: null, state: 'connected',
  };
  vm.createContext(ctx);
  vm.runInContext(code + ';this.applyZoom = applyZoom; this.ZOOM_GLIDE_S = ZOOM_GLIDE_S;', ctx);
  const flush = () => new Promise((r) => setImmediate(r));
  return {
    track, reports, glideS: ctx.ZOOM_GLIDE_S,
    send: (t, level) => at(t, () => ctx.applyZoom(level)),
    async run(until) {
      while (timers.length && timers[0][0] <= until) { const [t, fn] = timers.shift(); now = t; fn(); await flush(); }
      now = until;
    },
  };
}

const pct = (a, b) => 100 * Math.log(b / a);
let checks = 0;
const ok = (cond, msg) => { assert.ok(cond, msg); checks++; console.log('ok', msg); };

// 1. steady full stick: a level every 100 ms (+-20 ms jitter), each 2^0.1 (7.2 %) on, as phone.py sends
{
  const p = page();
  let level = 1; const sent = [];
  for (let i = 0; i < 15; i++) { level *= 2 ** 0.1; const t = 100 + i * 100 + (i % 3 - 1) * 20; p.send(t, level); sent.push([t, level]); }
  const tLast = sent.at(-1)[0];
  await p.run(tLast + 1000);
  const a = p.track.applies;
  const steps = a.slice(1).map((x, i) => pct(a[i][1], x[1]));
  const mid = a.filter(([t]) => t > 250 && t < tLast).map(([, z]) => z);
  const midSteps = mid.slice(1).map((z, i) => pct(mid[i], z));
  ok(Math.abs(p.track.z - level) < 1e-9, `reaches the last level (${p.track.z.toFixed(4)} vs ${level.toFixed(4)})`);
  ok(steps.every((s) => s >= -1e-9), 'monotonic: never zooms back while zooming in');
  ok(Math.max(...steps) < 2.5, `largest per-frame change ${Math.max(...steps).toFixed(2)} % (was 7.2 % in one frame)`);
  ok(Math.min(...midSteps) > 0.3, `no pauses mid-ramp (smallest per-frame change ${Math.min(...midSteps).toFixed(2)} %)`);
  const settle = a.find(([, z]) => Math.abs(z - level) < 1e-9)[0] - tLast;
  ok(settle <= p.glideS * 1000 + 2 * FRAME_MS, `stop: settles ${settle.toFixed(0)} ms after the last level (limit ZOOM_GLIDE_S ${p.glideS * 1000} ms + 2 frames)`);
  ok(a.every(([, z]) => z <= level + 1e-9), 'stop: no overshoot past the last level asked for');
  const after = a.filter(([t]) => t > tLast).map(([, z]) => z);
  console.log(`   after the last level: the picture still zooms ${pct(after[0], after.at(-1)).toFixed(1)} % more (about ${(p.glideS * 1000).toFixed(0)} ms of the commanded speed), then holds`);
  ok(p.track.maxInFlight === 1, 'never two applyConstraints in flight');
  ok(p.reports.every(([, r, z]) => r === z), `reported zoom = applied zoom at every report (${p.reports.length} reports)`);
  const gaps = p.reports.slice(1).map(([t], i) => t - p.reports[i][0]).filter((_, i) => p.reports[i][0] > 100 && p.reports[i][0] < tLast);
  ok(Math.max(...gaps) <= 100 + 2 * FRAME_MS, `reports while gliding at least every ${Math.max(...gaps).toFixed(0)} ms`);
  ok(Math.abs(p.reports.at(-1)[1] - level) < 1e-9, 'a report when the glide ends');
}

// 2. reversal: zoom in then a level below the current one: glides back from where the picture is
{
  const p = page({ z: 2 });
  p.send(0, 2 * 2 ** 0.1); p.send(100, 2 * 2 ** 0.1 * 2 ** -0.2); // in one step, then back two
  await p.run(600);
  const a = p.track.applies;
  const before = a.filter(([t]) => t <= 100).at(-1)[1], firstBack = a.find(([t]) => t > 100)[1];
  ok(Math.abs(pct(before, firstBack)) < 4, `reversal starts from the applied level (first step ${pct(before, firstBack).toFixed(2)} %)`);
  const back = a.filter(([t]) => t > 100).map(([, z]) => z);
  ok(back.every((z, i) => i === 0 || z <= back[i - 1] + 1e-12), 'reversal: monotonic down');
  ok(Math.abs(p.track.z - 2 * 2 ** -0.1) < 1e-9, 'reversal: reaches the new level');
}

// 3. a level past the limits is clamped
{
  const p = page({ min: 1, max: 10, z: 9 });
  p.send(0, 50);
  await p.run(400);
  ok(p.track.z === 10, 'clamped to the camera max');
}

// 4. one level from rest: a 7 % step becomes a smooth 150 ms glide
{
  const p = page();
  p.send(0, 2 ** 0.1);
  await p.run(400);
  const n = p.track.applies.filter(([, z]) => z > 1 && z < 2 ** 0.1 - 1e-9).length;
  ok(n >= 6, `a single step is spread over ${n + 1} frames`);
}

console.log(`\n${checks} checks passed`);
