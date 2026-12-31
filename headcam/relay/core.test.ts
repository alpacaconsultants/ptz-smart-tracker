// npm test  (tsx relay/core.test.ts)
import assert from 'node:assert/strict';

import { handle, MemoryStore } from './core';

const s = new MemoryStore();
const room = 'a'.repeat(32);
const sid = 'b'.repeat(16);
const req = (method: string, path: string, query: Record<string, string> = {}, body: unknown = null) =>
  handle({ method, path, query, body: body === null ? null : JSON.stringify(body) }, s);

assert.equal((await req('GET', '/api/health')).status, 200);
assert.equal((await req('GET', '/api/rooms/short/offer')).status, 400);
assert.equal((await req('GET', `/api/rooms/${room}/nope`)).status, 404);
let r = await req('GET', `/api/rooms/${room}/offer`);
assert.deepEqual(r.body, { offer: null });
r = await req('POST', `/api/rooms/${room}/offer`, {}, { sid, sdp: 'v=0\r\nx' });
assert.deepEqual(r.body, { ok: true, laptop_age_s: null });
r = await req('GET', `/rooms/${room}/offer`, { from: 'laptop' });
assert.equal((r.body as { offer: { sid: string } }).offer.sid, sid);
r = await req('GET', `/api/rooms/${room}/answer`, { sid });
assert.equal((r.body as { answer: unknown }).answer, null);
assert.equal(typeof (r.body as { laptop_age_s: unknown }).laptop_age_s, 'number');
await req('POST', `/api/rooms/${room}/answer`, {}, { sid, sdp: 'v=0\r\nanswer' });
r = await req('GET', `/api/rooms/${room}/answer`, { sid });
assert.equal((r.body as { answer: string }).answer, 'v=0\r\nanswer');
assert.equal((await req('POST', `/api/rooms/${room}/offer`, {}, { sid: 'x', sdp: 'v=0' })).status, 400);
assert.equal((await req('POST', `/api/rooms/${room}/offer`, {}, { sid, sdp: 'nope' })).status, 400);
assert.equal((await handle({ method: 'POST', path: `/rooms/${room}/offer`, query: {}, body: 'x'.repeat(20000) }, s)).status, 400);
assert.equal((await req('PUT', `/api/rooms/${room}/offer`)).status, 405);
console.log('relay core: ok');
