import fs from 'node:fs';
import path from 'node:path';
import type { IncomingMessage, ServerResponse } from 'node:http';
import type { Plugin } from 'vite';

interface QueuedCommand {
  id: number;
  action: string;
  args: Record<string, unknown>;
  createdAt: string;
  targetClientId?: string;
}

interface RemoteClientState {
  clientId: string;
  connectedAt: string;
  lastSeenAt: string;
  hello?: Record<string, unknown>;
  heartbeat?: Record<string, unknown>;
}

interface RemoteHarnessState {
  serverEpoch: string;
  clients: Record<string, RemoteClientState>;
  pendingCommands: QueuedCommand[];
  results: Array<Record<string, unknown>>;
  logs: Array<Record<string, unknown>>;
}

function readJsonBody(req: IncomingMessage, maxBytes = 8 * 1024 * 1024): Promise<Record<string, unknown>> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    let total = 0;
    req.on('data', (chunk: Buffer) => {
      total += chunk.length;
      if (total > maxBytes) {
        reject(new Error('Request body too large'));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on('end', () => {
      try {
        const text = Buffer.concat(chunks).toString('utf8').trim();
        resolve(text ? (JSON.parse(text) as Record<string, unknown>) : {});
      } catch (err) {
        reject(err);
      }
    });
    req.on('error', reject);
  });
}

function sendJson(res: ServerResponse, status: number, payload: unknown): void {
  const body = JSON.stringify(payload);
  res.statusCode = status;
  res.setHeader('Content-Type', 'application/json; charset=utf-8');
  res.setHeader('Cache-Control', 'no-store');
  res.end(body);
}

function isDirectLocalRequest(req: IncomingMessage): boolean {
  // Cloudflare Tunnel sets cf-connecting-ip / x-forwarded-for for external traffic.
  if (req.headers['cf-connecting-ip'] || req.headers['x-forwarded-for']) {
    return false;
  }
  const addr = req.socket.remoteAddress ?? '';
  return addr === '127.0.0.1' || addr === '::1' || addr === '::ffff:127.0.0.1';
}

/**
 * Dev-only Vite plugin providing an HTTP command/telemetry bridge at `/__remote/*`
 * so a remote mobile device (e.g. iPhone Safari over Cloudflare Quick Tunnel) can
 * be reloaded, benchmarked, and WebGPU-profiled without manual interaction.
 *
 * Strictly inactive in production builds (`configureServer` only).
 */
export function remoteDevPlugin(): Plugin {
  const enabled = process.env.GNM_REMOTE_DEV === '1';
  const token = process.env.GNM_REMOTE_TOKEN ?? '';
  const logDir = process.env.GNM_REMOTE_LOG_DIR ?? '';

  return {
    name: 'gnm-remote-dev-bridge',
    apply: 'serve',
    configureServer(server) {
      if (!enabled) return;

      if (logDir) {
        fs.mkdirSync(logDir, { recursive: true });
      }

      let nextCmdId = 1;
      const state: RemoteHarnessState = {
        serverEpoch: new Date().toISOString(),
        clients: {},
        pendingCommands: [],
        results: [],
        logs: [],
      };

      const persistState = () => {
        if (!logDir) return;
        try {
          fs.writeFileSync(path.join(logDir, 'state.json'), JSON.stringify(state, null, 2));
        } catch {
          // Ignore transient disk errors
        }
      };

      const appendEvent = (event: Record<string, unknown>) => {
        if (!logDir) return;
        try {
          fs.appendFileSync(path.join(logDir, 'events.jsonl'), `${JSON.stringify(event)}\n`);
        } catch {
          // Ignore transient disk errors
        }
      };

      persistState();

      server.middlewares.use(async (req, res, next) => {
        const rawUrl = req.url ?? '';
        if (!rawUrl.startsWith('/__remote/')) {
          next();
          return;
        }

        const parsed = new URL(rawUrl, 'http://127.0.0.1');
        const pathname = parsed.pathname;

        const checkToken = (): boolean => {
          if (!token) return true;
          const qToken = parsed.searchParams.get('t') ?? '';
          const hToken = String(req.headers['x-remote-token'] ?? '');
          return qToken === token || hToken === token;
        };

        try {
          // 1. Phone polls for queued commands
          if (pathname === '/__remote/poll' && req.method === 'GET') {
            if (!checkToken()) {
              sendJson(res, 403, { error: 'Invalid token' });
              return;
            }
            const clientId = parsed.searchParams.get('clientId') ?? 'unknown';
            const after = Number(parsed.searchParams.get('after') ?? '0');
            const now = new Date().toISOString();

            if (!state.clients[clientId]) {
              state.clients[clientId] = { clientId, connectedAt: now, lastSeenAt: now };
            } else {
              state.clients[clientId].lastSeenAt = now;
            }

            const commands = state.pendingCommands.filter(
              (c) => c.id > after && (!c.targetClientId || c.targetClientId === clientId)
            );
            // Prune very old commands once acknowledged
            if (after > 0) {
              state.pendingCommands = state.pendingCommands.filter(
                (c) => c.id > after || (c.targetClientId && c.targetClientId !== clientId)
              );
            }
            persistState();
            sendJson(res, 200, { serverEpoch: state.serverEpoch, commands });
            return;
          }

          // 2. Phone posts telemetry / logs / command results
          if (pathname === '/__remote/event' && req.method === 'POST') {
            if (!checkToken()) {
              sendJson(res, 403, { error: 'Invalid token' });
              return;
            }
            const body = await readJsonBody(req);
            const now = new Date().toISOString();
            const clientId = String(body.clientId ?? 'unknown');
            const type = String(body.type ?? 'unknown');

            if (!state.clients[clientId]) {
              state.clients[clientId] = { clientId, connectedAt: now, lastSeenAt: now };
            } else {
              state.clients[clientId].lastSeenAt = now;
            }

            const record = { ts: now, clientId, type, payload: body.payload ?? null };
            appendEvent(record);

            if (type === 'hello') {
              state.clients[clientId].hello = (body.payload as Record<string, unknown>) ?? {};
            } else if (type === 'heartbeat') {
              state.clients[clientId].heartbeat = (body.payload as Record<string, unknown>) ?? {};
            } else if (type === 'log') {
              state.logs.push(record);
              if (state.logs.length > 200) state.logs.splice(0, state.logs.length - 200);
            } else if (type === 'cmd_result') {
              const payloadObj = (body.payload as Record<string, unknown>) ?? {};
              const completedId = Number(payloadObj.cmdId ?? 0);
              if (completedId > 0) {
                state.pendingCommands = state.pendingCommands.filter((c) => c.id !== completedId);
              }
              state.results.push(record);
              if (state.results.length > 50) state.results.splice(0, state.results.length - 50);
              if (logDir) {
                fs.writeFileSync(
                  path.join(logDir, 'last_result.json'),
                  JSON.stringify(record, null, 2)
                );
              }
            }

            persistState();
            sendJson(res, 200, { ok: true });
            return;
          }

          // 3. Localhost-only control endpoints for the coding agent
          if (!isDirectLocalRequest(req) || !checkToken()) {
            sendJson(res, 403, { error: 'Localhost + token required' });
            return;
          }

          if (pathname === '/__remote/cmd' && req.method === 'POST') {
            const body = await readJsonBody(req);
            const action = String(body.action ?? '');
            if (!action) {
              sendJson(res, 400, { error: 'Missing action' });
              return;
            }
            const cmd: QueuedCommand = {
              id: nextCmdId++,
              action,
              args: (body.args as Record<string, unknown>) ?? {},
              createdAt: new Date().toISOString(),
              targetClientId: body.targetClientId ? String(body.targetClientId) : undefined,
            };
            state.pendingCommands.push(cmd);
            appendEvent({ ts: cmd.createdAt, type: 'cmd_enqueued', cmd });
            persistState();
            sendJson(res, 200, { ok: true, id: cmd.id, cmd });
            return;
          }

          if (pathname === '/__remote/state' && req.method === 'GET') {
            sendJson(res, 200, state);
            return;
          }

          if (pathname === '/__remote/clear' && req.method === 'POST') {
            state.results = [];
            state.logs = [];
            state.pendingCommands = [];
            persistState();
            sendJson(res, 200, { ok: true });
            return;
          }

          sendJson(res, 404, { error: 'Unknown remote endpoint' });
        } catch (err) {
          const msg = err instanceof Error ? err.message : String(err);
          sendJson(res, 500, { error: msg });
        }
      });
    },
  };
}
