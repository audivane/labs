import { message } from "../lib/presentation";
import { useRC } from "../store/context";
import { IX } from "./icons";

export function Toasts() {
  const { state, dispatch } = useRC();
  if (!state.toasts.length) return null;
  return (
    <div className="rc-toasts" role="alert">
      {state.toasts.map((t) => (
        <div key={t.id} className={`rc-toast rc-${t.tone}`}>
          <span>{message(t.text)}</span>
          <button type="button" className="rc-icon-btn" aria-label="Dismiss" onClick={() => dispatch({ type: "dismiss", id: t.id })}><IX /></button>
        </div>
      ))}
    </div>
  );
}
