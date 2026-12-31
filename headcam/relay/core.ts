// WebRTC handshake relay: one offer (phone) + one answer (laptop) per attempt,
// non-trickle ICE, plain HTTP polling. Pure over a tiny Store so the same code
// can run behind Lambda (relay/handler.ts + DynamoDB) or locally later.
//
//   POST /rooms/{room}/offer           {sid, sdp}  phone -> relay (new attempt; replaces the last)
//   GET  /rooms/{room}/offer?from=laptop           laptop polls; also marks the laptop as alive
//   POST /rooms/{room}/answer          {sid, sdp}  laptop -> relay
//   GET  /rooms/{room}/answer?sid=...              phone polls for its answer
//   GET  /health
// Every room response carries laptop_age_s: seconds since the laptop last
// polled (null = never / expired), so the phone can say "is the laptop app
// running?" within seconds instead of after a handshake timeout.

export interface Store {
  get(room: string, key: string): Promise<Record<string, unknown> | null>;
  put(room: string, key: string, value: Record<string, unknown>, expiresAt: number): Promise<void>;
}

export interface Req {
  method: string;
  path: string; // with or without the /api prefix
  query: Record<string, string | undefined>;
  body: string | null;
}

export interface Res {
  status: number;
  body: unknown;
}

export const TTL_S = 600;
export const MAX_BODY = 16 * 1024;
const ROOM = /^[0-9a-f]{32}$/;
const SID = /^[0-9a-f]{16,32}$/;

type Side = 'offer' | 'answer';
type Route = { kind: 'health' } | { kind: 'room'; room: string; side: Side } | null;

function route(path: string): Route {
  const p = path.replace(/^\/api(?=\/)/, '').replace(/\/+$/, '');
  if (p === '/health') return { kind: 'health' };
  const m = /^\/rooms\/([^/]+)\/(offer|answer)$/.exec(p);
  if (!m) return null;
  return { kind: 'room', room: m[1], side: m[2] as Side };
}

function parse(body: string | null): { sid: string; sdp: string } | string {
  if (!body) return 'missing body';
  if (body.length > MAX_BODY) return 'body too large';
  let j: unknown;
  try {
    j = JSON.parse(body);
  } catch {
    return 'body is not JSON';
  }
  if (typeof j !== 'object' || j === null) return 'body is not an object';
  const { sid, sdp } = j as { sid?: unknown; sdp?: unknown };
  if (typeof sid !== 'string' || !SID.test(sid)) return 'bad sid';
  if (typeof sdp !== 'string' || !sdp.startsWith('v=0')) return 'bad sdp';
  return { sid, sdp };
}

async function laptopAge(store: Store, room: string, now: number): Promise<number | null> {
  const s = await store.get(room, 'laptop');
  return s && typeof s.t === 'number' ? Math.round((now - s.t) / 100) / 10 : null;
}

export async function handle(req: Req, store: Store, now = Date.now()): Promise<Res> {
  const r = route(req.path);
  if (!r) return { status: 404, body: { error: 'not found' } };
  if (r.kind === 'health') return { status: 200, body: { ok: true } };
  if (!ROOM.test(r.room)) return { status: 400, body: { error: 'bad room id' } };
  const exp = Math.floor(now / 1000) + TTL_S;

  if (req.method === 'POST') {
    const b = parse(req.body);
    if (typeof b === 'string') return { status: 400, body: { error: b } };
    // one offer slot per room (the newest attempt wins); answers keyed by sid
    await store.put(r.room, r.side === 'offer' ? 'offer' : `answer#${b.sid}`, { sid: b.sid, sdp: b.sdp, t: now }, exp);
    return { status: 200, body: { ok: true, laptop_age_s: await laptopAge(store, r.room, now) } };
  }
  if (req.method !== 'GET') return { status: 405, body: { error: 'method not allowed' } };

  if (r.side === 'offer') {
    if (req.query.from === 'laptop') await store.put(r.room, 'laptop', { t: now }, exp);
    const o = await store.get(r.room, 'offer');
    return {
      status: 200,
      body: {
        offer: o ? { sid: o.sid, sdp: o.sdp, age_s: Math.round((now - (o.t as number)) / 100) / 10 } : null,
      },
    };
  }
  const sid = req.query.sid ?? '';
  if (!SID.test(sid)) return { status: 400, body: { error: 'bad sid' } };
  const a = await store.get(r.room, `answer#${sid}`);
  return { status: 200, body: { answer: a ? a.sdp : null, laptop_age_s: await laptopAge(store, r.room, now) } };
}

/** In-memory Store (tests; a local/offline relay later). */
export class MemoryStore implements Store {
  private m = new Map<string, { v: Record<string, unknown>; exp: number }>();
  async get(room: string, key: string) {
    const e = this.m.get(`${room}|${key}`);
    return e && e.exp * 1000 > Date.now() ? e.v : null;
  }
  async put(room: string, key: string, value: Record<string, unknown>, expiresAt: number) {
    this.m.set(`${room}|${key}`, { v: value, exp: expiresAt });
  }
}
