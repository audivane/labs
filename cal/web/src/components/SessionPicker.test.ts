import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { expect, it } from "vitest";
import { StoreProvider } from "../store/context";
import { mockTransport } from "../transport/mock";
import { SessionList, SessionPicker } from "./SessionPicker";

it("offers draft actions in the picker and menu without exposing the storage location", async () => {
  const transport = mockTransport({ scenario: "nosession" });
  const snap = await transport.snapshot();
  snap.sessions.push({ name: "protected", modified: 0, runs: 0 });
  for (const view of [createElement(SessionPicker), createElement(SessionList, { onClose: () => {} })]) {
    const html = renderToStaticMarkup(createElement(StoreProvider, { shell: {}, transport, init: { snap }, children: view }));
    expect(html).toContain("Rename living-room");
    expect(html).toContain("Delete living-room");
    expect(html).toContain("protected");
    expect(html).not.toContain("Rename protected");
    expect(html).not.toContain("Delete protected");
    expect(html).not.toContain(snap.server.dir);
  }
});

it("requires the selected version and explicit confirmation to trash a renamed draft", async () => {
  const transport = mockTransport({ scenario: "fresh", speed: 100 });
  const { name, draft } = (await transport.snapshot()).sessions[0];
  const rename = { name, draft, session: name, new_name: "studio" };
  expect((await transport.command("/api/sessions/rename", rename)).ok).toBe(true);
  const snap = await transport.snapshot();
  expect(snap.session?.name).toBe("studio");
  const body = { name: "studio", session: "studio", draft: snap.sessions[0].draft };
  const path = "/api/sessions/delete";
  expect((await transport.command(path, body)).ok).toBe(false);
  expect((await transport.command(path, { ...body, draft, confirm: true })).ok).toBe(false);
  expect((await transport.command(path, { ...body, confirm: true })).ok).toBe(true);
  expect(await transport.snapshot()).toMatchObject({ session: null, sessions: [] });
});
