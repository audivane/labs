import { createContext, useCallback, useContext, useEffect, useMemo, useReducer, useRef, useState, type ReactNode } from "react";
import type { Reply } from "../contract";
import type { CommandOptions, RoomcalTransport } from "../transport/types";
import { initial, reduce, type Action, type State } from "./reducer";

/** Services the standalone shell (or a host app) provides. All optional. */
export interface ShellHooks {
  /** Only a local, interactive host can offer the system output check. */
  localOutput?: boolean;
  /** Keep the screen on. Call from a user gesture. Returns what it managed. */
  keepAwake?: () => Promise<"lock" | "video" | "none">;
  releaseAwake?: () => void;
  /** Called with a short page title (session and run state). */
  title?: (text: string) => void;
  /** Renders the phone connection card (QR code and URLs). */
  Connect?: (p: { urls: string[]; secure: boolean }) => ReactNode;
  /** Skin picker for the header. */
  SkinPicker?: () => ReactNode;
}

type Send = <T = Record<string, unknown>>(path: string, body?: unknown, opts?: CommandOptions) => Promise<Reply<T>>;

interface Ctx {
  state: State;
  dispatch: (a: Action) => void;
  transport: RoomcalTransport;
  shell: ShellHooks;
  send: Send;
  toast: (text: string, tone?: "bad" | "warn" | "ok") => void;
}

const C = createContext<Ctx | null>(null);

let toastSeq = 1;
/** Ready acks start this long before the countdown ends; the server needs one from its
 * last 0.5 s on an open event stream. */
const READY_LEAD_MS = 1000;
const READY_EVERY_MS = 250;

export function StoreProvider({ transport, shell, init, children }: { transport: RoomcalTransport; shell: ShellHooks; init?: Partial<State>; children: ReactNode }) {
  const [state, dispatch] = useReducer(reduce, init, (i) => initial(i));

  useEffect(() => {
    return transport.events(
      {
        state: (snap) => dispatch({ type: "snapshot", snap, now: Date.now() }),
        level: (e) => dispatch({ type: "level", e }),
        job: (e) => dispatch({ type: "job", e }),
        conn: (conn) => dispatch({ type: "conn", conn }),
        hello: (id) => dispatch({ type: "hello", id }),
      },
      { level: true },
    );
  }, [transport]);

  const toast = useCallback((text: string, tone: "bad" | "warn" | "ok" = "bad") => {
    const id = toastSeq++;
    dispatch({ type: "toast", text, tone, id });
    setTimeout(() => dispatch({ type: "dismiss", id }), tone === "bad" ? 7000 : 4000);
  }, []);

  const send = useCallback<Send>(
    async (path, body, opts) => {
      const r = await transport.command(path, body, opts);
      if (!r.ok) toast(r.detail ?? errorText(r.error));
      return r as never;
    },
    [transport, toast],
  );

  // A countdown starts only when a page tells the server, at its end, that it is open and
  // watching (POST /api/run/ready with the run's token and this page's event stream). A
  // hidden page, or one whose stream is down, does not.
  const run = state.snap?.run;
  const runId = run?.kind === "measure" && run.phase === "countdown" ? run.id : null;
  const token = runId ? run!.token : "";
  const startsAt = runId ? run!.starts_at : 0;
  const offsetRef = useRef(state.offset);
  offsetRef.current = state.offset;
  const streamRef = useRef(state.stream);
  streamRef.current = state.stream;
  useEffect(() => {
    if (!runId) return;
    let stop = false;
    const tick = () => {
      if (stop) return;
      const left = startsAt - (Date.now() + offsetRef.current);
      const conn = streamRef.current;
      if (left <= READY_LEAD_MS && conn && document.visibilityState === "visible") {
        void transport.command("/api/run/ready", { id: runId, token, conn });
      }
    };
    // A phone that comes back during the last moments acks at once, not on the next tick.
    const onVisible = () => {
      if (document.visibilityState === "visible") tick();
    };
    tick();
    const id = setInterval(tick, READY_EVERY_MS);
    document.addEventListener("visibilitychange", onVisible);
    return () => {
      stop = true;
      clearInterval(id);
      document.removeEventListener("visibilitychange", onVisible);
    };
  }, [runId, token, startsAt, transport]);

  const value = useMemo(
    () => ({ state, dispatch, transport, shell, send, toast }),
    [state, transport, shell, send, toast],
  );
  return <C.Provider value={value}>{children}</C.Provider>;
}

function errorText(e: string): string {
  switch (e) {
    case "busy": return "A run is in progress. Stop it first.";
    case "network": return "Could not reach roomcal. Is it still running?";
    case "forbidden":
    case "http_403": return "Access key refused. Open the link roomcal printed again.";
    default: return `Request failed (${e})`;
  }
}

export function useRC(): Ctx {
  const c = useContext(C);
  if (!c) throw new Error("useRC outside StoreProvider");
  return c;
}

/** Server time, refreshed every `ms` while `active`. */
export function useServerNow(active: boolean, ms = 100): number {
  const { state } = useRC();
  const [now, setNow] = useState(() => Date.now());
  const off = useRef(state.offset);
  off.current = state.offset;
  useEffect(() => {
    if (!active) return;
    const id = setInterval(() => setNow(Date.now()), ms);
    return () => clearInterval(id);
  }, [active, ms]);
  return (active ? now : Date.now()) + off.current;
}
