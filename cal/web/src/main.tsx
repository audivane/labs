// Standalone shell: access key, theme, wake lock, QR and document title.
// A host app renders <RoomCal transport={...} /> with its own shell hooks.

import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "./styles/fonts.css";
import "./styles/tokens.css";
import "./styles/roomcal.css";
import "./shell/shell.css";
import { installSelectMenus } from "./lib/selectMenu/index.js";
import "./lib/selectMenu/menu.css";
import { initTheme } from "./shell/theme";
import { RoomCal } from "./components/RoomCal";
import { httpTransport } from "./transport/http";
import type { RoomcalTransport } from "./transport/types";
import type { ShellHooks } from "./store/context";
import type { State } from "./store/reducer";
import type { Step } from "./contract";
import { baseUrl, initialView, mockScenario, takeKey, wantsMock } from "./shell/access";
import { keepAwake, releaseAwake } from "./shell/wakeLock";
import { Connect } from "./shell/Connect";
import { SkinPicker } from "./shell/SkinPicker";

initTheme();
installSelectMenus();

const shell: ShellHooks = {
  localOutput: ["127.0.0.1", "localhost", "[::1]"].includes(location.hostname),
  keepAwake,
  releaseAwake,
  title: (t) => { document.title = t; },
  Connect,
  SkinPicker,
};

async function transport(): Promise<RoomcalTransport> {
  if (wantsMock()) {
    const { mockTransport } = await import("./transport/mock");
    return mockTransport({ scenario: mockScenario() });
  }
  return httpTransport(baseUrl(), takeKey());
}

const STEPS: Step[] = ["setup", "phase", "seat", "spread", "design", "load", "verify"];
const iv = initialView();
const init: Partial<State> = {};
if (iv.view && (STEPS as string[]).includes(iv.view)) {
  init.view = iv.view as Step;
  init.tab = "step";
}
if (iv.view === "ears") init.tab = "ears";
if (iv.tab === "ears" || iv.tab === "remote" || iv.tab === "spots" || iv.tab === "step") init.tab = iv.tab;

void transport().then((t) => {
  createRoot(document.getElementById("root")!).render(
    <StrictMode>
      <RoomCal transport={t} shell={shell} init={init} />
    </StrictMode>,
  );
});
