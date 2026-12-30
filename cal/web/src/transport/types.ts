// The one I/O seam of the page (see "Embedding rules" in the design note).
// Components get a RoomcalTransport through context and never call fetch,
// EventSource or read location themselves.

import type { JobLine, LevelEvent, Reply, Snapshot } from "../contract";

export type ConnState = "connecting" | "open" | "down";

export interface EventHandlers {
  state(s: Snapshot): void;
  level?(e: LevelEvent): void;
  job?(e: JobLine): void;
  conn?(c: ConnState): void;
  /** The stream's id (SSE `hello`): ready acks name it and count only while it is open. */
  hello?(id: string): void;
}

export interface CommandOptions {
  method?: "POST" | "DELETE";
  /** Send this text as the body instead of JSON (mic calibration upload). */
  text?: string;
  query?: Record<string, string>;
}

export interface RoomcalTransport {
  /** GET /api/state. */
  snapshot(): Promise<Snapshot>;
  /** Subscribe to /api/events. Returns an unsubscribe function. */
  events(h: EventHandlers, opts?: { level?: boolean }): () => void;
  /** POST (or DELETE) a command. ArrayBuffer bodies are sent as raw bytes for
   * capture uploads. Network failures resolve to {ok: false}. */
  command<T = Record<string, unknown>>(path: string, body?: unknown, opts?: CommandOptions): Promise<Reply<T> & { status?: number }>;
  /** GET a JSON read under /api, such as a measurement response. */
  read<T>(path: string): Promise<T>;
  /** GET a text file of the open session (report.md). */
  readText(path: string): Promise<string>;
  /** URL of a file in the open session, for <img src>. */
  fileUrl(path: string): string;
}
