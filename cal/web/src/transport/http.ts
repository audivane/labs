// HTTP transport for a running `roomcal ui`. The only module that calls
// fetch or EventSource.

import type { Reply, Snapshot } from "../contract";
import type { CommandOptions, EventHandlers, RoomcalTransport } from "./types";

export function httpTransport(base: string, key: string | null): RoomcalTransport {
  const root = base.replace(/\/+$/, "");
  const headers = (extra: Record<string, string> = {}): Record<string, string> =>
    key ? { ...extra, "X-Roomcal-Key": key } : extra;

  async function getJson<T>(path: string): Promise<T> {
    const r = await fetch(root + path, { headers: headers(), credentials: "same-origin" });
    if (!r.ok) throw new Error(`${r.status} ${path}`);
    return (await r.json()) as T;
  }

  return {
    snapshot: () => getJson<Snapshot>("/api/state"),

    events(h: EventHandlers, opts?: { level?: boolean }) {
      let es: EventSource | null = null;
      let closed = false;
      let retry: ReturnType<typeof setTimeout> | null = null;
      const open = () => {
        if (closed) return;
        h.conn?.("connecting");
        es = new EventSource(`${root}/api/events${opts?.level ? "?level=1" : ""}`, { withCredentials: true });
        es.onopen = () => h.conn?.("open");
        es.addEventListener("hello", (e) => h.hello?.((JSON.parse((e as MessageEvent).data) as { conn: string }).conn));
        es.addEventListener("state", (e) => h.state(JSON.parse((e as MessageEvent).data)));
        es.addEventListener("level", (e) => h.level?.(JSON.parse((e as MessageEvent).data)));
        es.addEventListener("job", (e) => h.job?.(JSON.parse((e as MessageEvent).data)));
        es.onerror = () => {
          h.conn?.("down");
          // EventSource retries by itself unless the server refused it.
          if (es && es.readyState === EventSource.CLOSED) {
            es = null;
            retry = setTimeout(open, 2000);
          }
        };
      };
      open();
      return () => {
        closed = true;
        if (retry) clearTimeout(retry);
        es?.close();
      };
    },

    async command<T>(path: string, body?: unknown, opts: CommandOptions = {}) {
      const q = opts.query ? "?" + new URLSearchParams(opts.query).toString() : "";
      const binary = body instanceof ArrayBuffer || body instanceof Blob;
      const contentType = binary ? "application/octet-stream" : opts.text !== undefined ? "text/plain; charset=utf-8" : "application/json";
      try {
        const r = await fetch(root + path + q, {
          method: opts.method ?? "POST",
          credentials: "same-origin",
          headers: headers({ "Content-Type": contentType }),
          body: binary ? body : opts.text ?? JSON.stringify(body ?? {}),
        });
        let data: Reply<T>;
        try {
          data = (await r.json()) as Reply<T>;
        } catch {
          data = { ok: false, error: r.ok ? "bad_reply" : `http_${r.status}` };
        }
        return { ...data, status: r.status };
      } catch (e) {
        return { ok: false as const, error: "network", detail: String(e), status: 0 };
      }
    },

    read: getJson,

    async readText(path: string) {
      const r = await fetch(root + "/files/" + path.replace(/^\/+/, ""), { headers: headers(), credentials: "same-origin" });
      if (!r.ok) throw new Error(`${r.status} ${path}`);
      return r.text();
    },

    fileUrl: (path: string) => root + "/files/" + path.split("/").map(encodeURIComponent).join("/"),
  };
}
