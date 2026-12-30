// Phone connection card: a QR code (made in the browser) for the LAN URL with
// the access key, the URL list and what to check when the phone cannot connect.

import { useMemo, useState } from "react";
import { encode } from "uqr";

export function QrCode({ text, size = 168 }: { text: string; size?: number }) {
  const path = useMemo(() => {
    const qr = encode(text, { ecc: "M", border: 2 });
    let d = "";
    qr.data.forEach((row, y) => row.forEach((on, x) => { if (on) d += `M${x} ${y}h1v1h-1z`; }));
    return { d, n: qr.size };
  }, [text]);
  return (
    <svg className="rc-qr" width={size} height={size} viewBox={`0 0 ${path.n} ${path.n}`} shapeRendering="crispEdges" role="img" aria-label="QR code for the phone link">
      <rect width={path.n} height={path.n} fill="#fff" />
      <path d={path.d} fill="#000" />
    </svg>
  );
}

export function Connect({ urls, secure }: { urls: string[]; secure: boolean }) {
  const [i, setI] = useState(0);
  const [help, setHelp] = useState(false);
  if (!urls.length) {
    return (
      <section className="rc-card rc-connect">
        <h3>Phone</h3>
        <p className="rc-muted rc-small">Local session only.</p>
      </section>
    );
  }
  const url = urls[Math.min(i, urls.length - 1)];
  const port = (() => { try { return new URL(url).port || "80"; } catch { return ""; } })();
  return (
    <section className="rc-card rc-connect">
      <h3>Phone remote</h3>
      <div className="rc-connect-body">
        <QrCode text={url} />
        <div className="rc-stack rc-small">
          <p className="rc-muted">Scan on the same network.</p>
          <button type="button" className="rc-link" onClick={() => setHelp(!help)}>{help ? "Hide help" : "Connection help"}</button>
        </div>
        {urls.length > 1 && (
          <select className="rc-select" value={i} onChange={(e) => setI(Number(e.target.value))} aria-label="Address">
            {urls.map((u, k) => <option key={u} value={k}>{u.replace(/\?k=.*/, "")}</option>)}
          </select>
        )}
      </div>
      {help && (
        <ul className="rc-help rc-small">
          <li>Allow TCP port <span className="rc-num">{port}</span> in this computer's firewall.</li>
          <li>Use the main Wi-Fi network.</li>
          <li>Try another listed address.</li>
          {!secure && <li>Motion checks require HTTPS.</li>}
        </ul>
      )}
    </section>
  );
}
