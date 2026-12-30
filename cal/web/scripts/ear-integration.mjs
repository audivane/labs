// Against the packaged UI and an ephemeral dry Roomcal server. No playback.
import { spawn } from "node:child_process";
import { once } from "node:events";
import { readFile } from "node:fs/promises";
import { createInterface } from "node:readline";
import { fileURLToPath } from "node:url";
import { chromium, expect } from "@playwright/test";

const cwd = fileURLToPath(new URL("../../", import.meta.url));
const server = spawn(process.env.ROOMCAL_PYTHON || cwd+".venv/bin/python", ["-Bu", "-c", `
from roomcal.server import http
import tempfile,threading
with tempfile.TemporaryDirectory() as directory:
    server, app = http.make(directory, dry_source="synthetic", port=0, local=True)
    app.start()
    app.command("/api/sessions", {"name":"test"})
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        print(app.urls["local"])
        input()
    finally:
        app.shutdown()
        server.shutdown()
        server.server_close()
        thread.join()
`], {cwd, stdio:["pipe","pipe","inherit"]});
const lines = createInterface({input:server.stdout});
const closed = once(server, "exit");
let browser;
try {
  const url = await Promise.race([once(lines,"line").then(([line]) => line), closed.then(() => { throw Error("Dry server failed"); })]);
  browser = await chromium.launch({args:["--mute-audio"]});
  const page = await browser.newPage({viewport:{width:1280,height:880}});
  const errors = [];
  page.on("pageerror", e => errors.push(e.message));
  page.on("response", r => {if (r.status() >= 400) errors.push(r.status()+" "+new URL(r.url()).pathname);});
  const btn = name => page.getByRole("button",{name,exact:true});
  await page.goto(url+"&step=setup");
  const panel = page.locator(".rc-ears");
  await page.getByRole("button",{name:/^Ear measurements/}).click();
  await expect(btn("Live")).toBeDisabled();
  for (const [index, label] of ["Open entrance","Blocked canal"].entries()) {
    await btn(label).click();
    await btn("Create demo take").click();
    await expect(panel.getByText("QC passed")).toBeVisible({timeout:30000});
    await expect(panel.locator("select option")).toHaveCount(index + 1);
    if (index === 0) await btn("New take").click();
  }
  const recording = await Promise.all([page.waitForEvent("download"), panel.getByRole("link",{name:"rec.wav"}).click()]);
  const samples = await readFile(await recording[0].path());
  expect(samples.subarray(0,4).toString()).toBe("RIFF");
  await btn("Export").click();
  const checks = panel.locator(".rc-ears-list input");
  await expect(checks).toHaveCount(2);
  for (const item of await checks.all()) await item.check();
  await btn("Create export").click();
  const [dl] = await Promise.all([page.waitForEvent("download"),panel.getByRole("link",{name:"transfer.npz"}).click()]);
  expect((await readFile(await dl.path())).subarray(0,2).toString()).toBe("PK");
  await btn("New take").click();
  await btn("Import").click();
  for (const side of ["Left","Right"]) await panel.getByLabel(side+" calibration").setInputFiles({
    name:"flat.txt",mimeType:"text/plain",buffer:Buffer.from("20 0\n20000 0\n")});
  await panel.getByLabel("Gain note").fill("synthetic replay");
  await panel.getByLabel("48 kHz recording").setInputFiles({name:"take.wav",mimeType:"audio/wav",buffer:samples});
  await btn("Import recording").click();
  await expect(panel.locator("select option")).toHaveCount(3,{timeout:30000});
  await expect(panel.getByText("QC passed")).toBeVisible();
  await page.setViewportSize({width:390,height:844});
  // The dedicated workspace remains selected when the navigation moves to the tab bar.
  await expect(page.locator(".rc-narrow-main .rc-ears")).toBeVisible();
  await expect(btn("Ear measurements")).toHaveAttribute("aria-pressed", "true");
  await btn("Open Setup").click();
  await expect(page.locator(".rc-setup")).toBeVisible();
  await btn("Ear measurements").click();
  await expect(panel.getByRole("heading", {name:"Ear measurements"})).toBeVisible();
  await btn("History").click();
  await expect(panel.getByText("QC passed")).toBeVisible();
  await panel.getByRole("link",{name:"ir.wav"}).scrollIntoViewIfNeeded();
  await page.evaluate(() => new Promise(ok=>requestAnimationFrame(()=>requestAnimationFrame(ok))));
  if (process.env.ROOMCAL_TEST_SHOT) await page.screenshot({path:process.env.ROOMCAL_TEST_SHOT});
  if (await page.evaluate(() => document.documentElement.scrollWidth > 390))
    console.log(await page.evaluate(()=>[...document.querySelectorAll('*')].filter(el=>el.getBoundingClientRect().right>391).slice(0,20).map(el=>[el.tagName,el.className,Math.round(el.getBoundingClientRect().right)])));
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  expect(errors).toEqual([]);
  console.log("Dry Roomcal demo, QC, downloads, transfer, recording import and mobile layout passed.");
} finally {
  await browser?.close();
  server.stdin.end("\n");
  await closed;
}
