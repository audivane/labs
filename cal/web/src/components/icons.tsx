// Inline stroke icons (no arrows on buttons, see the design rules).
import type { ReactNode } from "react";

const I = ({ children, size = 16 }: { children: ReactNode; size?: number }) => (
  <svg className="rc-i" width={size} height={size} viewBox="0 0 24 24" aria-hidden="true">{children}</svg>
);

export const IStop = (p: { size?: number }) => <I {...p}><rect x="6" y="6" width="12" height="12" rx="2" /></I>;
export const IMic = (p: { size?: number }) => <I {...p}><rect x="9" y="3" width="6" height="11" rx="3" /><path d="M5 11a7 7 0 0 0 14 0M12 18v3" /></I>;
export const ICheck = (p: { size?: number }) => <I {...p}><path d="M5 12.5l4.5 4.5L19 7.5" /></I>;
export const IWarn = (p: { size?: number }) => <I {...p}><path d="M12 4l9 16H3z" /><path d="M12 10v4M12 17.5v.01" /></I>;
export const IX = (p: { size?: number }) => <I {...p}><path d="M6 6l12 12M18 6L6 18" /></I>;
export const ICircle = (p: { size?: number }) => <I {...p}><circle cx="12" cy="12" r="7.5" /></I>;
export const ISpeaker = (p: { size?: number }) => <I {...p}><rect x="6" y="3" width="12" height="18" rx="2" /><circle cx="12" cy="14" r="3" /><circle cx="12" cy="7" r="1" /></I>;
export const IRefresh = (p: { size?: number }) => <I {...p}><path d="M20 11a8 8 0 1 0-2.3 5.7M20 5v6h-6" /></I>;
export const IUpload = (p: { size?: number }) => <I {...p}><path d="M12 15V4M7.5 8.5L12 4l4.5 4.5M5 20h14" /></I>;
export const ICube = (p: { size?: number }) => <I {...p}><path d="M12 3l8 4.5v9L12 21l-8-4.5v-9z" /><path d="M4 7.5l8 4.5 8-4.5M12 12v9" /></I>;
export const IPlan = (p: { size?: number }) => <I {...p}><rect x="4" y="4" width="16" height="16" rx="2" /><circle cx="12" cy="13" r="2" /><path d="M8 7h.01M16 7h.01" /></I>;
export const IList = (p: { size?: number }) => <I {...p}><path d="M9 6h11M9 12h11M9 18h11M4.5 6h.01M4.5 12h.01M4.5 18h.01" /></I>;
export const IPhone = (p: { size?: number }) => <I {...p}><rect x="7" y="3" width="10" height="18" rx="2" /><path d="M11 18h2" /></I>;
export const ITrash = (p: { size?: number }) => <I {...p}><path d="M5 7h14M10 7V4h4v3M7 7l1 13h8l1-13" /></I>;
export const IRedo = (p: { size?: number }) => <I {...p}><path d="M4 12a8 8 0 0 1 14-5.3M18 3v4h-4M20 12a8 8 0 0 1-14 5.3" /></I>;
export const IFolder = (p: { size?: number }) => <I {...p}><path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z" /></I>;
export const IHeadphone = (p: { size?: number }) => <I {...p}><path d="M4 15v-2a8 8 0 0 1 16 0v2" /><rect x="3" y="14" width="4" height="6" rx="1.5" /><rect x="17" y="14" width="4" height="6" rx="1.5" /></I>;
export const IDownload = (p: { size?: number }) => <I {...p}><path d="M12 4v11M7.5 11L12 15.5 16.5 11M5 20h14" /></I>;
export const ICopy = (p: { size?: number }) => <I {...p}><rect x="9" y="9" width="11" height="11" rx="2" /><path d="M5 15V6a2 2 0 0 1 2-2h9" /></I>;
