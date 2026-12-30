import { expect, it } from "vitest";
import { groups, optionValue, updateOption } from "./designOptions";
import { defaultForm, designBody } from "./refine";
import { message, stages, technical } from "./presentation";

const options = groups.flatMap((g) => g.options);
it("keeps defaults implicit and preserves unrelated settings on edits", () => {
  for (const option of options) {
    expect(optionValue("", option)).toBe(option.initial);
    expect(updateOption("", option, option.initial)).toBe("");
  }
  const band = options.find((o) => o.key === "modal-band")!;
  const old = "--listener 'my room.json' --modal-band=30,250 --modal-band 50,120";
  expect(optionValue(old, band)).toBe("50,120");
  const extra = updateOption(old, band, "40,220");
  expect(designBody({ ...defaultForm(), extra }).extra_args).toEqual(["--listener", "my room.json", "--modal-band", "40,220"]);
});
it("omits shelf transition when a custom curve replaces it", () => {
  const target = { id: "a".repeat(64), name: "room.csv", points: 2, lo_hz: 20, hi_hz: 20000 };
  expect(designBody({ ...defaultForm(), target, extra: "--bass-shelf-band 40,80 --hf-trend" }).extra_args).toEqual(["--hf-trend"]);
});
it("displays stage readings without command text or filenames", () => {
  expect(stages(["avdsp ctl conv list", "[0] on   Room calibration (/tmp/a.wav)  gain +1.50 dB"])).toEqual([
    { label: "Room calibration", enabled: true, gain: 1.5 },
  ]);
  for (const line of ["roomcal verify", "use --local", "AUDIVANE_DSP=/opt/audio", "run bundles/verify.sh"]) {
    expect(technical(line)).toBe(true);
    expect(message(line)).not.toContain(line);
  }
  expect(message("Signal clipped at 100 Hz")).toBe("Signal clipped at 100 Hz");
});
