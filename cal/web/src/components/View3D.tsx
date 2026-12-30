// 3D view of the same data as the plan: speakers, seat, spots with their x sd
// and the next spot. Loaded lazily (three.js is its own chunk), desktop only.
// roomcal axes (x right, y forward, z up) map to three.js (x, z up, -y).

import { useEffect, useRef } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import type { Snapshot } from "../contract";
import { useRC } from "../store/context";
import { planSpots, spotTone } from "./PlanView";

const v3 = (p: { x: number; y: number; z: number }) => new THREE.Vector3(p.x, p.z, -p.y);

interface Scene3 {
  renderer: THREE.WebGLRenderer;
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  controls: OrbitControls;
  dynamic: THREE.Group;
  render: () => void;
}

function colors(el: Element) {
  const cs = getComputedStyle(el);
  const c = (n: string, f: string) => new THREE.Color(cs.getPropertyValue(n).trim() || f);
  return {
    ok: c("--ok", "#17915a"), warn: c("--warn", "#b7791f"), bad: c("--bad", "#d13438"), off: c("--muted", "#4f535b"),
    l: c("--ch-l", "#1d4fd8"), r: c("--ch-r", "#d9622b"), s: c("--muted", "#4f535b"),
    bg: c("--graph-bg", "#f9fafc"), grid: c("--line-strong", "#c4c6cc"), accent: c("--accent", "#1d4fd8"), fg: c("--fg", "#141417"),
  };
}

function disposeGroup(g: THREE.Group) {
  g.traverse((o) => {
    const m = o as THREE.Mesh;
    m.geometry?.dispose();
    const mat = m.material as THREE.Material | THREE.Material[] | undefined;
    if (Array.isArray(mat)) mat.forEach((x) => x.dispose());
    else mat?.dispose();
  });
  g.clear();
}

function fill(s3: Scene3, snap: Snapshot, el: Element, selected: string | null) {
  const col = colors(el);
  s3.scene.background = col.bg;
  disposeGroup(s3.dynamic);
  const g = s3.dynamic;
  const grid = new THREE.GridHelper(500, 20, col.grid, col.grid);
  (grid.material as THREE.Material).transparent = true;
  (grid.material as THREE.Material).opacity = 0.5;
  grid.position.y = -110;
  g.add(grid);

  const room = snap.setup.room;
  (["L", "R", "S"] as const).forEach((k) => {
    const p = room[k];
    if (!p) return;
    const box = new THREE.Mesh(
      new THREE.BoxGeometry(22, k === "S" ? 40 : 36, 24),
      new THREE.MeshStandardMaterial({ color: k === "L" ? col.l : k === "R" ? col.r : col.s, roughness: 0.6 }),
    );
    box.position.copy(v3(p));
    box.lookAt(new THREE.Vector3(0, box.position.y, 0));
    g.add(box);
  });

  // The seat: a head-sized ring at ear height.
  const head = new THREE.Mesh(new THREE.TorusGeometry(9, 0.8, 8, 40), new THREE.MeshBasicMaterial({ color: col.fg }));
  head.rotation.x = Math.PI / 2;
  g.add(head);

  for (const m of planSpots(snap)) {
    const x = m.pos?.x.value ?? m.planned?.x;
    if (x === undefined || x === null) continue;
    const p = { x, y: m.pos?.y.value ?? m.planned?.y ?? 0, z: m.pos?.z.value ?? m.planned?.z ?? 0 };
    const tone = spotTone(m);
    const c = col[tone];
    const hollow = !m.pos || m.pos.x.source !== "lr_timing" || room.assumed;
    const sphere = new THREE.Mesh(
      m.role === "seat" ? new THREE.BoxGeometry(5, 5, 5) : new THREE.SphereGeometry(2.6, 20, 14),
      hollow ? new THREE.MeshBasicMaterial({ color: c, wireframe: true }) : new THREE.MeshStandardMaterial({ color: c, roughness: 0.4, transparent: tone === "off", opacity: tone === "off" ? 0.4 : 1 }),
    );
    sphere.position.copy(v3(p));
    sphere.userData.id = m.id;
    g.add(sphere);
    const sd = m.pos?.x.sd ?? 0;
    if (sd > 0) {
      const bar = new THREE.Mesh(new THREE.CylinderGeometry(0.5, 0.5, 2 * sd, 8), new THREE.MeshBasicMaterial({ color: c, transparent: true, opacity: 0.6 }));
      bar.rotation.z = Math.PI / 2;
      bar.position.copy(v3(p));
      g.add(bar);
    }
    if (m.id === selected) {
      const ring = new THREE.Mesh(new THREE.TorusGeometry(5.5, 0.5, 8, 32), new THREE.MeshBasicMaterial({ color: col.accent }));
      ring.position.copy(v3(p));
      ring.rotation.x = Math.PI / 2;
      g.add(ring);
    }
  }
  const nx = snap.next?.planned;
  if (nx && snap.next?.role !== "phase") {
    const ring = new THREE.Mesh(new THREE.TorusGeometry(6, 0.4, 6, 32), new THREE.MeshBasicMaterial({ color: col.accent, transparent: true, opacity: 0.8 }));
    ring.position.copy(v3(nx));
    ring.rotation.x = Math.PI / 2;
    g.add(ring);
  }
  s3.render();
}

export default function View3D() {
  const { state, dispatch } = useRC();
  const host = useRef<HTMLDivElement>(null);
  const s3 = useRef<Scene3 | null>(null);
  const snap = state.snap!;

  useEffect(() => {
    const el = host.current!;
    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true });
    } catch {
      el.textContent = "3D needs WebGL, which this browser does not offer.";
      return;
    }
    renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
    el.appendChild(renderer.domElement);
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(40, 1, 1, 5000);
    camera.position.set(50, 110, 165);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.target.set(0, 0, -55);
    controls.enableDamping = false;
    controls.maxDistance = 1500;
    scene.add(new THREE.HemisphereLight(0xffffff, 0x666677, 2.2));
    const dir = new THREE.DirectionalLight(0xffffff, 1.2);
    dir.position.set(100, 300, 200);
    scene.add(dir);
    const dynamic = new THREE.Group();
    scene.add(dynamic);
    const render = () => renderer.render(scene, camera);
    controls.addEventListener("change", render);
    controls.update();
    const size = () => {
      const w = el.clientWidth;
      const h = Math.max(260, Math.min(520, w * 0.75));
      renderer.setSize(w, h);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      render();
    };
    const ro = new ResizeObserver(size);
    ro.observe(el);
    size();

    // Click (not drag) picks a spot.
    const ray = new THREE.Raycaster();
    let down: { x: number; y: number } | null = null;
    const onDown = (e: PointerEvent) => (down = { x: e.clientX, y: e.clientY });
    const onUp = (e: PointerEvent) => {
      if (!down || Math.hypot(e.clientX - down.x, e.clientY - down.y) > 4) return;
      const r = renderer.domElement.getBoundingClientRect();
      ray.setFromCamera(new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1), camera);
      const hit = ray.intersectObjects(dynamic.children).find((h) => h.object.userData.id);
      if (hit) dispatch({ type: "select", id: hit.object.userData.id as string });
    };
    renderer.domElement.addEventListener("pointerdown", onDown);
    renderer.domElement.addEventListener("pointerup", onUp);

    s3.current = { renderer, scene, camera, controls, dynamic, render };
    return () => {
      ro.disconnect();
      controls.dispose();
      disposeGroup(dynamic);
      renderer.dispose();
      renderer.domElement.remove();
      s3.current = null;
    };
  }, [dispatch]);

  useEffect(() => {
    const el = host.current;
    const scene = s3.current;
    if (!el || !scene) return;
    const paint = () => fill(scene, snap, el, state.selected);
    paint();
    // Unlike the SVG plots, WebGL materials retain a snapshot of CSS colours.
    // Observe the host skin as well as the standalone shell without importing it.
    const observer = new MutationObserver(paint);
    for (let node: Element | null = el; node; node = node.parentElement) {
      observer.observe(node, { attributeFilter: ["data-skin"] });
    }
    return () => observer.disconnect();
  }, [snap, state.selected]);

  return (
    <div className="rc-3d">
      <div ref={host} className="rc-3d-canvas" aria-label="3D view of the spots. Drag to turn, scroll to zoom, click a spot to select it." role="img" />
      <p className="rc-small rc-muted">Drag to turn, scroll to zoom, click a spot. Wireframe spots have an assumed x. Heights are assumed.</p>
    </div>
  );
}
