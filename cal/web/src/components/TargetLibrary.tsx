import { useEffect, useState } from "react";
import { useRC } from "../store/context";

export function TargetLibrary({ disabled, select }: { disabled: boolean; select: (name: string) => void }) {
  const { transport } = useRC();
  const [names, setNames] = useState<string[] | null>(null);
  const [version, refresh] = useState(0);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    let live = true;
    setNames(null);
    setFailed(false);
    transport.read<{ names: string[] }>("/api/target-library")
      .then((r) => { if (live) setNames(r.names); })
      .catch(() => { if (live) setFailed(true); });
    return () => { live = false; };
  }, [version, transport]);
  return <div className="rc-row rc-wrap">
    <select className="rc-select" aria-label="Speaker Lab library" disabled={disabled || !names?.length}
      value="" onChange={(e) => select(e.target.value)}>
      <option disabled value="">{failed ? "Library unavailable" : !names ? "Reading library" :
        names.length ? "Choose from Speaker Lab" : "No Speaker Lab curves yet"}</option>
      {names?.map((name) => <option key={name} value={name}>{name}</option>)}
    </select>
    <button className="rc-link rc-small" type="button" disabled={disabled} onClick={() => refresh((v) => v + 1)}>Refresh library</button>
  </div>;
}
