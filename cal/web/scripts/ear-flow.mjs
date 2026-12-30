// Exercise the built-in HTTP transport with intercepted requests and a synthetic
// event stream. No request can reach an audio backend.
import { readFileSync } from "node:fs";
import { createServer } from "vite";
import { chromium, expect } from "@playwright/test";

const snap = JSON.parse(readFileSync(new URL("../src/fixtures/snapshot.json", import.meta.url)));
const session = snap.session.name;
const route = { main_device: "Test DAC", output_pair: [3, 4], capture: { backend: "alsa", device: "Test ADC", channels: 10 } };
const data = { session, route, sofa: true, takes: [], exports: [] };
const posts = [];
let refuseCapture = true;
const server = await createServer({ server: { port: 5793, strictPort: false }, logLevel: "warn" });
await server.listen();
const browser = await chromium.launch();
try {
  const p = await browser.newPage();
  p.setDefaultTimeout(5000);
  const errors = [];
  p.on("pageerror", e => errors.push(e.message));
  await p.addInitScript(() => {
    window.EventSource = class extends EventTarget {
      constructor() { super(); window.stream = this; }
      close() {}
    };
  });
  await p.route("**/api/**", async r => {
    const req = r.request();
    const url = new URL(req.url());
    const action = url.pathname.split("/").at(-1);
    if (req.method() === "GET") return r.fulfill({ json: action === "ears" ? data : snap });
    if (action === "upload") {
      posts.push({ action, session: url.searchParams.get("session"), raw: req.postDataBuffer().toString() });
      return r.fulfill({ json: { ok: true, upload: "test-upload" } });
    }
    const body = req.postDataJSON();
    posts.push({ action, ...body });
    if (body.mode === "capture" && refuseCapture) {
      refuseCapture = false;
      return r.fulfill({ status: 409, json: { ok: false, error: "changed", detail: "Route changed" } });
    }
    const id = "t" + posts.length;
    if (action === "take" && body.mode !== "capture") {
      data.takes.unshift({ ...body, id, passed: true, errors: [], warnings: [], paths: {},
        files: { "capture.json": "ears/" + id + "/capture.json" } });
    }
    if (body.kind === "library") return r.fulfill({ json: { ok: true, filename: "Test-room.wav" } });
    if (action === "export") data.exports.unshift({ id, kind: body.kind, files: { "transfer.npz": "ears/export/transfer.npz" } });
    await r.fulfill({ json: { ok: true, id } });
  });
  await p.goto(server.resolvedUrls.local[0] + "?live&step=setup");
  await p.waitForFunction(() => window.stream);
  const emit = async () => {
    snap.rev++;
    await p.evaluate(s => {
      const stream = window.stream;
      stream.onopen();
      stream.dispatchEvent(new MessageEvent("hello", { data: JSON.stringify({ conn: "watch" }) }));
      stream.dispatchEvent(new MessageEvent("state", { data: JSON.stringify(s) }));
    }, snap);
  };
  await emit();
  const button = name => p.getByRole("button", { name, exact: typeof name === "string" });
  const click = name => button(name).click();
  await expect(p.locator(".rc-setup .rc-ears")).toHaveCount(0);
  await click(/^Ear measurements/);
  await expect(p.getByRole("heading", { name: "Ear measurements" })).toBeVisible();
  await expect(p.getByRole("complementary", {name:"Measure"})).toHaveCount(0);
  expect(posts).toEqual([]);
  await expect(button("Live")).toBeDisabled();
  await expect(p.getByText("Command line")).toHaveCount(0);
  await click("Create demo take");
  await expect(p.getByRole("link", { name: "capture.json" })).toHaveAttribute("href", /ears\/t1\/capture.json$/);
  await expect(button("Save to DSP library")).toHaveCount(0);
  await click("New take");
  await click("Blocked canal");
  await click("Create demo take");
  await expect(p.getByText("Session takes (2)")).toBeVisible();
  await click("Export");
  for (const item of await p.locator(".rc-ears-list input").all()) await item.check();
  await click("Create export");
  await expect(p.getByRole("link", { name: "transfer.npz" })).toBeVisible();
  expect(posts.at(-1)).toMatchObject({ ids: ["t1", "t2"], kind: "transfer", session });
  await click("New take");
  await click("HRTF direction");
  await p.getByText(/^Inputs & gate/).click();
  await p.getByLabel("Gate end (ms)").fill("31");
  await expect(button("Create demo take")).toBeDisabled();
  await p.getByLabel("Gate end (ms)").fill("9");
  await p.getByLabel("Timing", { exact: true }).fill("1");
  await expect(button("Create demo take")).toBeDisabled();
  await p.getByLabel("Timing", { exact: true }).fill("10");
  await click("Import");
  const file = text => ({ name: text + ".txt", mimeType: "text/plain", buffer: Buffer.from(text) });
  await p.getByLabel("Left calibration").setInputFiles(file("left"));
  await p.getByLabel("Right calibration").setInputFiles(file("right"));
  await p.getByLabel("Gain note").fill("unity");
  await p.getByLabel("48 kHz recording").setInputFiles({ ...file("RIFF"), name: "test.wav", mimeType: "audio/wav" });
  await click("Import recording");
  await expect(p.getByText("Session takes (3)")).toBeVisible();
  expect(posts.at(-2)).toEqual({ action: "upload", session, raw: "RIFF" });
  expect(posts.at(-1)).toMatchObject({ mode: "import", cal_left: "left", cal_right: "right", gate_ms: [0, 9], det_ch: 9, upload: "test-upload" });
  snap.server.dry = false;
  await emit();
  await click("New take");
  await click("Live");
  const level = p.getByRole("slider", { name: /Sweep level/ });
  await expect(level).toHaveValue("-12");
  await click("Headphone");
  await expect(level).toHaveValue("-40");
  await level.press("End");
  await expect(level).toHaveValue("-12");
  await click("HRTF direction");
  await click("Headphone");
  await expect(level).toHaveValue("-40");
  await click("HRTF direction");
  route.output_pair = [5, 6];
  snap.devices.scanned_at++;
  await emit();
  await expect(p.getByText(/outputs 6 \/ 7/)).toBeVisible();
  await expect(p.getByText(/L sweep · R electrical sync only/)).toBeVisible();
  await level.press("ArrowLeft");
  const numeric = p.getByRole("spinbutton", { name: "Sweep level in dBFS" });
  await expect(numeric).toHaveValue("-12.1");
  await numeric.fill("-11");
  await expect(button("Capture")).toBeDisabled();
  await numeric.fill("-13");
  await numeric.press("Enter");
  await expect(level).toHaveValue("-13");
  expect(posts).toHaveLength(5);
  await click("Capture");
  await expect(p.getByText("Route changed")).toBeVisible();
  await expect(p.getByRole("dialog")).toHaveCount(0);
  expect(posts).toHaveLength(6);
  expect(posts.at(-1)).toMatchObject({ ...route, mode: "capture", conn: "watch", level_db: -13, sequence: 1 });
  await click("Capture");
  await expect.poll(() => posts.length).toBe(7);
  expect(posts.at(-1)).toMatchObject({ ...route, mode: "capture", conn: "watch", level_db: -13, sequence: 2 });
  snap.run = { kind: "ears", id: "t6", starts_at: Date.now(), started_at: Date.now(), expected_s: 15, phase: "running" };
  await emit();
  await p.locator(".rc-header .rc-stop-sm").click();
  expect(posts.at(-1).action).toBe("stop");
  snap.run = null;
  data.failures = ["Stopped test capture"];
  data.takes.unshift({ ...data.takes[0], id: "t8", kind: "brir", synthetic: false, mode: "capture",
    files: { "ir.wav": "ears/t8/ir.wav" } });
  await emit();
  await expect(p.getByText(/Stopped test capture/)).toBeVisible();
  await click("Save to DSP library");
  await expect(p.getByText("Saved to DSP library · Test-room.wav")).toBeVisible();
  expect(posts.at(-1)).toEqual({ action: "export", session, kind: "library", id: "t8", file: "ir.wav" });
  // An unresolved calibration read cannot arm or start a capture.
  await click("New take");
  await p.evaluate(() => {
    File.prototype.text = () => new Promise(resolve => { window.finishRead = resolve; });
  });
  await p.getByLabel("Left calibration").setInputFiles(file("slow"));
  await p.waitForFunction(() => window.finishRead);
  await expect(button("Capture")).toBeDisabled();
  await click("Open Setup");
  await p.evaluate(() => window.finishRead("late calibration"));
  await expect(p.locator(".rc-ears fieldset")).toHaveCount(0);
  expect(posts.filter(b => b.mode === "capture")).toHaveLength(2);
  expect(errors).toEqual([]);
  console.log("Ear workflow passed");
} finally {
  await browser.close();
  await server.close();
}
