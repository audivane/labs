// Older sessions can contain instructions from command-line tools.
export function technical(text: string) {
  return /--[a-z]|\b(?:roomcal\s+(?:design|ui|verify|measure|ears|load|scan)|avdsp\s+ctl|python[\d.]*\s|(?:AUDIVANE|ROOMCAL|XDG)_\w+|traceback|extra_args|argv)\b|\b\S+\.sh\b|(?:^|\s)(?:export\s+)?[A-Z_]{2,}=|\$[A-Z_]+|(?:^|\s)\/(?:home|tmp|usr|opt|var)\//i.test(text);
}

export function message(text: string, fallback = "Check the current settings and try again.") {
  return technical(text) ? fallback : text;
}

// Only expose recognised stage readings. File names and process output stay out of the UI.
export function stages(lines: string[]) {
  return lines.flatMap((line) => {
    const match = /^\[(\d+)\]\s+(on|off)\s+(.+?)\s+gain ([-+]?[\d.]+) dB$/.exec(line);
    if (!match) return [];
    const name = match[3].split(" (")[0];
    return [{
      label: /^[\w -]+$/.test(name) && !technical(name) ? name : "Stage " + (Number(match[1]) + 1),
      enabled: match[2] === "on", gain: Number(match[4]),
    }];
  });
}
