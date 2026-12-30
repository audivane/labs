import { technical } from "../lib/presentation";
import { useEffect, useState } from "react";
import { useRC } from "../store/context";
import { parseMarkdown, type Inline } from "../lib/markdown";

function join(base: string, rel: string): string {
  if (/^[a-z]+:/i.test(rel) || rel.startsWith("/")) return rel;
  const parts = base.split("/").filter(Boolean);
  for (const p of rel.split("/")) {
    if (p === "..") parts.pop();
    else if (p !== ".") parts.push(p);
  }
  return parts.join("/");
}

/** Renders a Markdown file of the open session. Images resolve next to it. */
export function MarkdownFile({ path, onImages }: { path: string; onImages?: (paths: string[]) => void }) {
  const { transport } = useRC();
  const [text, setText] = useState<string | null>(null);
  const [err, setErr] = useState(false);
  useEffect(() => {
    let live = true;
    setText(null);
    setErr(false);
    transport.readText(path).then((t) => live && setText(t.replace(/^```[^\n]*[\s\S]*?^```.*$/gm, "")
      .split("\n").map((line) => line.startsWith("The verification script") ?
        "Load a variant, then use Verify to compare new measurements with the prediction." :
        technical(line) ? "" : line).join("\n"))).catch(() => live && setErr(true));
    return () => {
      live = false;
    };
  }, [path, transport]);
  const base = path.split("/").slice(0, -1).join("/");
  const blocks = text ? parseMarkdown(text) : [];
  useEffect(() => {
    if (!onImages || !text) return;
    const imgs: string[] = [];
    const walk = (xs: Inline[]) => xs.forEach((x) => x.t === "img" && imgs.push(join(base, x.src)));
    for (const b of parseMarkdown(text)) {
      if (b.t === "p" || b.t === "h") walk(b.text);
      if (b.t === "ul") b.items.forEach(walk);
      if (b.t === "table") [...b.head, ...b.rows.flat()].forEach(walk);
    }
    onImages(imgs);
  }, [text, base, onImages]);
  if (err) return <p className="rc-small rc-muted">No report yet.</p>;
  if (text === null) return <p className="rc-small rc-muted">Loading report</p>;
  return (
    <div className="rc-md">
      {blocks.map((b, i) => {
        switch (b.t) {
          case "h": {
            const H = (`h${Math.min(4, b.level + 1)}`) as "h2" | "h3" | "h4";
            return <H key={i}><Inl xs={b.text} base={base} /></H>;
          }
          case "p":
            return <p key={i}><Inl xs={b.text} base={base} /></p>;
          case "ul":
            return <ul key={i}>{b.items.map((it, k) => <li key={k}><Inl xs={it} base={base} /></li>)}</ul>;
          case "pre":
            return null;
          case "table":
            return (
              <div key={i} className="rc-table-wrap">
                <table className="rc-table">
                  <thead><tr>{b.head.map((c, k) => <th key={k}><Inl xs={c} base={base} /></th>)}</tr></thead>
                  <tbody>{b.rows.map((r, k) => <tr key={k}>{r.map((c, j) => <td key={j}><Inl xs={c} base={base} /></td>)}</tr>)}</tbody>
                </table>
              </div>
            );
        }
      })}
    </div>
  );
}

function Inl({ xs, base }: { xs: Inline[]; base: string }) {
  const { transport } = useRC();
  return (
    <>
      {xs.map((x, i) =>
        x.t === "img" ? <img key={i} className="rc-report-img" src={transport.fileUrl(join(base, x.src))} alt={x.alt} loading="lazy" />
        : x.t === "code" ? <span key={i}>{x.v}</span>
        : x.t === "b" ? <strong key={i}>{x.v}</strong>
        : <span key={i}>{x.v}</span>,
      )}
    </>
  );
}
