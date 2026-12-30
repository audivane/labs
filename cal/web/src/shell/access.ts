// Access key and transport choice for the standalone page. Only the shell
// reads location.

const STORE = "roomcal-key";

/** Reads ?k= (and keeps it for this tab), then drops it from the address bar. */
export function takeKey(): string | null {
  let key: string | null = null;
  try {
    const u = new URL(window.location.href);
    key = u.searchParams.get("k");
    if (key) {
      sessionStorage.setItem(STORE, key);
      u.searchParams.delete("k");
      window.history.replaceState(null, "", u.toString());
    } else {
      key = sessionStorage.getItem(STORE);
    }
  } catch {
    /* storage blocked: the cookie set on the first load still works */
  }
  return key;
}

export function wantsMock(): boolean {
  const q = new URLSearchParams(window.location.search);
  if (q.has("mock")) return true;
  if (q.has("live")) return false;
  return import.meta.env.DEV && import.meta.env.VITE_RC_TRANSPORT !== "http";
}

export function mockScenario(): "spread" | "fresh" | "nosession" {
  const v = new URLSearchParams(window.location.search).get("mock");
  return v === "fresh" || v === "nosession" ? v : "spread";
}

/** Dev and screenshot aid: ?step=setup&tab=spots sets the first view. */
export function initialView(): { view?: string; tab?: string } {
  const q = new URLSearchParams(window.location.search);
  return { view: q.get("step") ?? undefined, tab: q.get("tab") ?? undefined };
}

export function baseUrl(): string {
  return window.location.origin + window.location.pathname.replace(/\/[^/]*$/, "");
}
