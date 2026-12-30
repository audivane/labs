// Embedding guard: network and location stay in the transport and the shell,
// and nothing imports Tauri.
import { describe, expect, it } from "vitest";
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join, relative, resolve } from "node:path";

const SRC = resolve(__dirname);

function files(dir: string): string[] {
  return readdirSync(dir).flatMap((n) => {
    const p = join(dir, n);
    return statSync(p).isDirectory() ? files(p) : [p];
  });
}

const code = files(SRC).filter((f) => /\.(ts|tsx)$/.test(f) && !/\.test\.tsx?$/.test(f));
const rel = (f: string) => relative(SRC, f).replaceAll("\\", "/");
const strip = (s: string) => s.replace(/\/\*[\s\S]*?\*\//g, "").replace(/(^|[^:])\/\/.*$/gm, "$1");

describe("embedding rules", () => {
  it("only the transport calls fetch or EventSource", () => {
    const bad = code.filter((f) => !rel(f).startsWith("transport/") && /\bfetch\s*\(|\bEventSource\b|XMLHttpRequest|WebSocket/.test(strip(readFileSync(f, "utf8"))));
    expect(bad.map(rel)).toEqual([]);
  });

  it("only the shell reads location or history", () => {
    const bad = code.filter((f) => !rel(f).startsWith("shell/") && rel(f) !== "main.tsx" && /\b(window\.)?location\b|\bhistory\.(push|replace)State/.test(strip(readFileSync(f, "utf8"))));
    expect(bad.map(rel)).toEqual([]);
  });

  it("nothing imports Tauri", () => {
    const bad = code.filter((f) => /@tauri-apps/.test(readFileSync(f, "utf8")));
    expect(bad.map(rel)).toEqual([]);
  });

  it("component CSS uses rc- classes and container queries, not viewport media queries", () => {
    const css = readFileSync(join(SRC, "styles/roomcal.css"), "utf8").replace(/\/\*[\s\S]*?\*\//g, "");
    expect(css).not.toMatch(/@media[^{]*(min|max)-width/);
    // Split rule preludes on top-level commas (not inside :where(...)).
    const selectors = css.replace(/\{[^}]*\}/g, "\n").split("\n").flatMap((line) => {
      const out: string[] = [];
      let depth = 0;
      let cur = "";
      for (const ch of line) {
        if (ch === "(") depth++;
        if (ch === ")") depth--;
        if (ch === "," && depth === 0) {
          out.push(cur);
          cur = "";
        } else cur += ch;
      }
      out.push(cur);
      return out;
    }).map((s) => s.trim()).filter((s) => s && !s.startsWith("@") && !s.startsWith("}"));
    const bad = selectors.filter((s) => !/^\.rc-/.test(s));
    expect(bad).toEqual([]);
  });

  it("no em dashes in source", () => {
    const bad = files(SRC).filter((f) => /\.(ts|tsx|css|json)$/.test(f) && readFileSync(f, "utf8").includes(String.fromCharCode(0x2014)));
    expect(bad.map(rel)).toEqual([]);
  });
});
