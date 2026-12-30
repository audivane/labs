import { afterEach, expect, it, vi } from "vitest";

afterEach(() => {
  vi.unstubAllGlobals();
  vi.resetModules();
});

async function setup(saved: string | null, readOnly = false) {
  const local = new Map<string, string>([["avdsp-skin", "light"]]);
  if (saved) local.set("roomcal-skin", saved);
  const media = Object.assign(new EventTarget(), { matches: false });
  const win = Object.assign(new EventTarget(), { matchMedia: () => media });
  const root = new Map<string, string>();
  vi.stubGlobal("document", { documentElement: { setAttribute: root.set.bind(root) } });
  vi.stubGlobal("window", win);
  vi.stubGlobal("localStorage", {
    getItem: (k: string) => local.get(k) ?? null,
    setItem: (k: string, v: string) => {
      if (readOnly) throw Error("read only");
      local.set(k, v);
    },
  });
  const theme = await import("./theme");
  theme.initTheme();
  return { theme, local, media, win, skin: () => root.get("data-skin") };
}

it.each(["graphite", "midnight"])("migrates %s in Roomcal storage only", async (old) => {
  const { skin, local, theme } = await setup(old);
  expect(theme.SKINS.map(({ id }) => id)).toEqual(["system", "dark", "light"]);
  expect(skin()).toBe("dark");
  expect(local.get("roomcal-skin")).toBe("dark");
  expect(local.get("avdsp-skin")).toBe("light");
});

it("retains a legacy dark preference even when storage writes fail", async () => {
  const { skin, theme } = await setup("graphite", true);
  expect(skin()).toBe("dark");
  theme.setSkin("light");
  expect(skin()).toBe("light");
});

it("follows the system by default and responds to explicit picks and storage events", async () => {
  const { theme, skin, local, media, win } = await setup(null);
  expect(skin()).toBe("light");
  media.matches = true;
  media.dispatchEvent(new Event("change"));
  expect(skin()).toBe("dark");
  theme.setSkin("light");
  media.dispatchEvent(new Event("change"));
  expect(skin()).toBe("light");
  expect(local.get("roomcal-skin")).toBe("light");
  local.set("roomcal-skin", "dark");
  win.dispatchEvent(Object.assign(new Event("storage"), { key: "roomcal-skin" }));
  expect(skin()).toBe("dark");
  local.clear();
  media.matches = false;
  win.dispatchEvent(Object.assign(new Event("storage"), { key: null }));
  expect(skin()).toBe("light");
});
