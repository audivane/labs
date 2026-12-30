import { afterEach, expect, it, vi } from "vitest";
import { httpTransport } from "./http";

afterEach(() => { vi.unstubAllGlobals(); });

it("posts profile bytes unchanged and leaves CSV clients on JSON", async () => {
  const send = vi.fn(async (_url: string, _init: RequestInit) => Response.json({ ok: true }));
  vi.stubGlobal("fetch", send);
  const t = httpTransport("", "key");
  const query = { session: "room", name: "A & B.avcapture" };
  const bytes = new Uint8Array([80, 75, 0, 255]).buffer;
  await t.command("/api/target-capture", bytes, { query });
  expect(send.mock.calls[0][0]).toBe("/api/target-capture?session=room&name=A+%26+B.avcapture");
  expect(send.mock.calls[0][1].body).toBe(bytes);
  expect(send.mock.calls[0][1].headers).toEqual({ "X-Roomcal-Key": "key", "Content-Type": "application/octet-stream" });
  const csv = { session: "room", name: "curve.csv", text: "frequency_hz,gain_db\n20,4\n20000,0" };
  await t.command("/api/target-csv", csv);
  expect(send.mock.calls[1][1].body).toEqual(JSON.stringify(csv));
});
