import { SKINS, setSkin, useSkin, type Skin } from "./theme";

export function SkinPicker() {
  const skin = useSkin();
  return (
    <select className="rc-select rc-skin" aria-label="Skin" value={skin} onChange={(e) => setSkin(e.target.value as Skin)}>
      {SKINS.map((s) => <option key={s.id} value={s.id}>{s.label}</option>)}
    </select>
  );
}
