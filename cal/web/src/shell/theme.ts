// Copied from Audivane DSP dsp/app/src/theme.ts. Keep in sync. Local changes:
// the storage key is "roomcal-skin" and the default is System, since phones
// open this page first.
// Skin choice (System / Dark / Light), persisted per viewer.

import { useSyncExternalStore } from "react";

export type Skin = "system" | "dark" | "light";
export const SKINS: { id: Skin; label: string }[] = [
  { id: "system", label: "System" },
  { id: "dark", label: "Dark" },
  { id: "light", label: "Light" },
];

const KEY = "roomcal-skin";
const listeners = new Set<() => void>();
let current: Skin = read();

function read(): Skin {
  try {
    const v = localStorage.getItem(KEY);
    if (v === "midnight" || v === "graphite") {
      try {
        localStorage.setItem(KEY, "dark");
      } catch {
        // Read-only storage still has a valid preference.
      }
      return "dark";
    }
    if (v === "system" || v === "dark" || v === "light") return v;
  } catch {
    /* ignore */
  }
  return "system";
}

function prefersDark(): boolean {
  try {
    return window.matchMedia("(prefers-color-scheme: dark)").matches;
  } catch {
    return true;
  }
}

export function resolvedSkin(s: Skin = current): Exclude<Skin, "system"> {
  return s === "system" ? (prefersDark() ? "dark" : "light") : s;
}

function apply() {
  document.documentElement.setAttribute("data-skin", resolvedSkin());
  for (const l of listeners) l();
}

export function setSkin(s: Skin) {
  current = s;
  try {
    localStorage.setItem(KEY, s);
  } catch {
    /* ignore */
  }
  apply();
}

export function initTheme() {
  apply();
  // Other tabs of this page pick up a skin change through storage events.
  try {
    window.addEventListener("storage", (e) => {
      if (e.key !== KEY && e.key !== null) return;
      current = read();
      apply();
    });
  } catch {
    /* ignore */
  }
  try {
    window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
      if (current === "system") apply();
    });
  } catch {
    /* ignore */
  }
}

export function useSkin(): Skin {
  return useSyncExternalStore(
    (fn) => {
      listeners.add(fn);
      return () => listeners.delete(fn);
    },
    () => current,
  );
}

/** Read a CSS custom property from the root (for canvas painters). */
export function cssVar(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}
