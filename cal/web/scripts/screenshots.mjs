// Screenshots of the page with the mock transport (no server needed).
// Usage: npm run screenshots [-- <outDir>] [--views a,b] [--skins light,dark] [--sizes 390x844,1280x800]
import { createServer } from "vite";
import { chromium, expect } from "@playwright/test";
import { mkdirSync } from "node:fs";
import { resolve } from "node:path";

const args = process.argv.slice(2);
const opt = (name, def) => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : def;
};
const outDir = resolve(args.find((a, i) => !a.startsWith("--") && !(i > 0 && args[i - 1].startsWith("--"))) ?? "../target/screenshots");
const skins = opt("--skins", "light,dark").split(",");
const sizes = opt("--sizes", "390x844,1280x800").split(",").map((s) => s.split("x").map(Number));

// name: [query, optional page action]
const VIEWS = {
  remote: ["mock&tab=remote"],
  spots: ["mock&tab=spots"],
  setup: ["mock&step=setup"],
  "setup-fresh": ["mock=fresh&step=setup"],
  "mic-found": ["mock&step=setup", async (p) => {
    await p.getByRole("button", { name: /^Mic\b/ }).first().click();
    await p.getByRole("button", { name: "Test mic" }).click();
    await expect(p.getByRole("table", {name: "Burst level per channel"})).toBeVisible();
  }],
  "reach-menu": ["mock&step=spread", async (p, w) => {
    if (w < 720) return false;
    await p.locator(".rc-pattern select").first().click();
    await expect(p.getByRole("listbox")).toBeVisible();
  }],
  "setup-room": ["mock&step=setup", async (p) => { await p.getByRole("button", { name: /^Room/ }).click(); await p.waitForTimeout(300); }],
  "setup-level": ["mock&step=setup", async (p) => {
    await p.getByRole("button", { name: /^Level/ }).click();
    for (const b of await p.getByRole("button", { name: "Play again" }).all()) { await b.click(); await p.waitForTimeout(1700); }
  }],
  "setup-ears": ["mock&step=setup", async (p) => {
    await p.getByRole("button", { name: /^Ear measurements/ }).click();
    await p.getByRole("button", { name: "Create demo take" }).scrollIntoViewIfNeeded();
  }],
  "setup-ears-hrtf": ["mock&step=setup", async (p) => {
    await p.getByRole("button", { name: /^Ear measurements/ }).click();
    await p.getByRole("button", { name: "HRTF direction" }).click();
    await p.getByText(/^Inputs & gate/).click();
    await p.getByRole("button", { name: "Create demo take" }).scrollIntoViewIfNeeded();
  }],
  "setup-ears-history": ["mock&step=setup", async (p) => {
    await p.getByRole("button", { name: /^Ear measurements/ }).click();
    await p.getByRole("button", { name: "Create demo take" }).click();
    await p.getByRole("link", { name: "capture.json" }).scrollIntoViewIfNeeded();
  }],
  phase: ["mock&step=phase"],
  spread: ["mock&step=spread", async (p) => { await p.locator(".rc-spot").nth(3).click(); await p.waitForTimeout(500); }],
  "design-library": ["mock&step=design", async (p) => {
    await p.getByLabel("Speaker Lab library").selectOption("Listening room.csv");
    await expect(p.getByText(/Listening room.csv ·/)).toBeVisible();
    await p.getByText("Advanced settings", { exact: true }).click();
    await p.getByLabel("Maximum bass boost (dB)").fill("3.5");
    await p.getByLabel("Modal EQ range (Hz) upper bound").fill("25");
    await expect(p.locator(".rc-design form:invalid")).toHaveCount(1);
    await p.getByLabel("Modal EQ range (Hz) upper bound").fill("250");
    await expect(p.locator(".rc-design form:valid")).toHaveCount(1);
    await p.getByText("Advanced settings", { exact: true }).click();
    await p.getByRole("button", { name: "Run design" }).click();
    await p.locator(".rc-design-card").first().getByText("Done", { exact: true }).waitFor();
    await p.locator(".rc-design-card").first().getByText("Report", { exact: true }).click();
    await expect(p.locator(".rc-design")).not.toContainText(/--[a-z]|roomcal (design|verify)|Extra arguments/);
    await p.locator(".rc-design-card").first().getByRole("button", { name: "Refine" }).click();
    await p.getByText("Advanced settings", { exact: true }).click();
    await expect(p.getByLabel("Maximum bass boost (dB)")).toHaveValue("3.5");
    await expect(p.getByLabel("Modal EQ range (Hz) upper bound")).toHaveValue("250");
    await p.getByText("Advanced settings", { exact: true }).evaluate((el) => el.scrollIntoView());
    await expect(p.locator(".rc-header")).toBeInViewport();
    expect(await p.locator("main").evaluate((el) => el.scrollWidth - el.clientWidth)).toBeLessThanOrEqual(1);
  }],
  "side-view": ["mock&step=spread", async (p) => {
    const summary = p.getByText("Side view", { exact: true });
    if (!(await p.locator(".rc-side-view").isVisible())) await summary.click();
    await expect(p.locator(".rc-side-view")).toBeVisible();
    await summary.evaluate((el) => el.scrollIntoView({ block: "center" }));
  }],
  "design-csv": ["mock&step=design", async (p) => {
    await p.getByLabel("Upload CSV or capture").setInputFiles({
      name: "Listening room.csv", mimeType: "text/csv", buffer: Buffer.from("frequency_hz,gain_db\n20,4\n1000,0\n20000,-2"),
    });
    await p.getByRole("button", { name: "Remove target" }).waitFor();
    await p.getByText("Target curve", { exact: true }).scrollIntoViewIfNeeded();
  }],
  "design-neutral": ["mock&step=design", async (p) => {
    const file = { name: "Room.csv", mimeType: "text/csv", buffer: Buffer.from("frequency_hz,gain_db\n20,4\n1000,0\n20000,-2") };
    await p.getByLabel("Upload CSV or capture").setInputFiles(file);
    await p.getByRole("button", { name: "Remove target" }).waitFor();
    // Hold a replacement read until the preset supersedes both targets.
    await p.evaluate(() => {
      const read = File.prototype.arrayBuffer;
      File.prototype.arrayBuffer = function () {
        return new Promise((resolve) => { window.finishRead = async () => resolve(await read.call(this)); });
      };
    });
    await p.getByLabel("Replace target").setInputFiles(file);
    await p.getByText("Reading target").waitFor();
    await p.getByRole("button", { name: "Neutral for Speaker Lab" }).click();
    await expect(p.getByRole("button", { name: "Run design" })).toBeEnabled();
    await p.evaluate(() => window.finishRead());
    await expect(p.getByRole("slider", { name: /Target tilt/ })).toHaveValue("0");
    await expect(p.getByRole("slider", { name: /Bass shelf/ })).toHaveValue("0");
    await p.getByText("Target curve", { exact: true }).evaluate((el) => el.scrollIntoView());
  }],
  design: ["mock&step=design", async (p) => { await p.getByRole("button", { name: "Run design" }).click(); await p.waitForTimeout(3500); }],
  load: ["mock&step=design", async (p) => {
    await p.getByRole("button", { name: "Run design" }).click();
    await p.waitForTimeout(3500);
    await p.getByRole("button", { name: "Load a variant" }).first().click();
    await p.getByRole("button", { name: /^Load room-/ }).click();
    await p.waitForTimeout(2000);
  }],
  verify: ["mock&step=design", async (p) => {
    await p.getByRole("button", { name: "Run design" }).click();
    await p.waitForTimeout(3500);
    await p.getByRole("button", { name: "Load a variant" }).first().click();
    await p.getByRole("button", { name: /^Load room-/ }).click();
    await p.waitForTimeout(2000);
    await p.getByRole("button", { name: "Go to Verify" }).first().click();
    await p.getByRole("button", { name: "Use the default spots" }).click();
    await p.waitForTimeout(400);
  }],
  countdown: ["mock&tab=remote", async (p) => { await p.getByRole("button", { name: "Measure", exact: true }).first().click(); await p.waitForTimeout(1200); }],
  sessions: ["mock=nosession"],
  "skin-menu": ["mock&tab=remote", async (p, w) => {
    if (w >= 720) return false;
    await p.locator(".rc-session-btn").click();
    await p.getByLabel("Skin").waitFor();
  }],
  plan3d: ["mock&step=spread", async (p, w) => { if (w < 720) return false; await p.getByRole("button", { name: "3D" }).click(); await p.locator(".rc-3d-canvas canvas").waitFor(); }],
};
const views = opt("--views", Object.keys(VIEWS).join(",")).split(",");
mkdirSync(outDir, { recursive: true });

const server = await createServer({ server: { port: 5792, strictPort: false }, logLevel: "warn" });
await server.listen();
const url = server.resolvedUrls.local[0];
const browser = await chromium.launch({args:["--mute-audio"]});
const errors = [];
try {
  for (const skin of skins) {
    for (const [w, h] of sizes) {
      for (const view of views) {
        const [query, act] = VIEWS[view];
        const ctx = await browser.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: w < 720 ? 2 : 1 });
        await ctx.addInitScript((s) => localStorage.setItem("roomcal-skin", s), skin);
        const page = await ctx.newPage();
        page.setDefaultTimeout(8000);
        page.on("pageerror", (e) => errors.push(`${skin} ${view}: ${e.message}`));
        page.on("console", (m) => m.type() === "error" && errors.push(`${skin} ${view}: ${m.text()}`));
        await page.goto(`${url}?${query}`);
        await page.waitForSelector(".rc-root");
        await page.waitForTimeout(500);
        if (act && (await act(page, w)) === false) {
          await ctx.close();
          continue;
        }
        const file = resolve(outDir, `${view}-${skin}-${w}.png`);
        await page.screenshot({ path: file, fullPage: false });
        console.log(file);
        await ctx.close();
      }
    }
  }
} finally {
  await browser.close();
  await server.close();
}
if (errors.length) {
  console.error(errors.join("\n"));
  process.exit(1);
}
