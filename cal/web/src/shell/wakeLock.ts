// Keep the phone screen on during a session. The Screen Wake Lock API needs a
// secure context; over plain HTTP a muted, looping, inline 1 s video started
// from the Measure tap keeps iOS Safari and Android Chrome awake.

import videoUrl from "./keepawake.mp4";

type Mode = "lock" | "video" | "none";

let sentinel: WakeLockSentinel | null = null;
let video: HTMLVideoElement | null = null;
let mode: Mode | null = null;

async function lock(): Promise<boolean> {
  try {
    sentinel = await navigator.wakeLock.request("screen");
    return true;
  } catch {
    return false;
  }
}

function onVisible() {
  if (document.visibilityState !== "visible") return;
  if (mode === "lock" && (!sentinel || sentinel.released)) void lock();
  if (mode === "video" && video?.paused) void video.play().catch(() => undefined);
}

/** Call from a user gesture (the Measure tap). */
export async function keepAwake(): Promise<Mode> {
  if (mode === "lock" || mode === "video") return mode;
  document.addEventListener("visibilitychange", onVisible);
  if (window.isSecureContext && "wakeLock" in navigator && (await lock())) {
    mode = "lock";
    return mode;
  }
  try {
    if (!video) {
      video = document.createElement("video");
      video.src = videoUrl;
      video.muted = true;
      video.loop = true;
      video.playsInline = true;
      video.setAttribute("playsinline", "");
      video.setAttribute("aria-hidden", "true");
      Object.assign(video.style, { position: "fixed", width: "1px", height: "1px", opacity: "0.01", pointerEvents: "none", left: "0", bottom: "0" });
      document.body.appendChild(video);
    }
    await video.play();
    mode = "video";
  } catch {
    mode = "none";
  }
  return mode;
}

export function releaseAwake(): void {
  document.removeEventListener("visibilitychange", onVisible);
  void sentinel?.release().catch(() => undefined);
  sentinel = null;
  video?.pause();
  mode = null;
}
