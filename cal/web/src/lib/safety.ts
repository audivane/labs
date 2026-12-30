/** New room sessions only. Existing levels change on an explicit edit. */
export const ROOM_LEVELS = { burst_dbfs: -12, level_dbfs: -12, verify_level_dbfs: -12 } as const;

export function roomLevel(text: string, min: number, max: number): number | null {
  if (!/^-?\d+(?:\.\d)?$/.test(text)) return null;
  const level = Number(text);
  return Number.isFinite(level) && level >= min && level <= max ? level : null;
}
