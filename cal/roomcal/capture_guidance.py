"""Suggest checks for selected B-minus-A observations in a v1 stereo comparison.

Thresholds limit the number of prompts. They are not significance tests.
No conclusions about individual drivers, absolute levels or causes.
"""

_REFLECTIONS = {
    "early_ratio_db": ("5-50 ms energy relative to direct", 2., "dB"),
    "late_ratio_db": ("50-250 ms energy relative to direct", 2., "dB"),
    "strongest_reflection_db": ("5-80 ms peak relative to direct", 2., "dB"),
    "strongest_reflection_delay_ms": ("5-80 ms peak delay", 1., "ms"),
}


def _band_context(profiles, label):
    spreads = [m["repeatability"]["channels"][ch]["bands_db"][label]
               for m in profiles for ch in ("L", "R")]
    if any(v is None for v in spreads):
        return "Repeat spread is unavailable for at least one channel or capture."
    return (f"The largest reported channel repeat spread here is {max(spreads):.2f} dB. "
            "It measures shape variation within a position, not uncertainty in this difference.")


def _observations(comp, profiles):
    balance = comp["balance"]
    delta = balance["norm_band_delta_db"]
    label = "500-2000"
    if abs(delta) < .5:
        label, delta = max(balance["bands_db"].items(), key=lambda item: abs(item[1]))
        if abs(delta) < 1:
            label = None
    if label:
        yield dict(
            category="balance",
            observation=f"L minus R at {label} Hz changed by {delta:+.2f} dB.",
            uncertainty="Normalised repeat spectra cannot establish channel gain stability.",
            confirm="Repeat L and R separately with fixed gain, mic position and channel routing.")

    bands = [(name, row) for name, row in comp["target"]["bands"].items()
             if row["rms_delta_db"] is not None and row["rms_delta_db"] >= 1]
    if bands:
        label, row = max(bands, key=lambda item: item[1]["rms_delta_db"])
        yield dict(
            category="band",
            observation=(f"Stereo shape at {label} Hz changed by {row['rms_delta_db']:.2f} dB RMS "
                         f"(mean {row['mean_delta_db']:+.2f} dB over {row['points']} shared points)."),
            uncertainty=_band_context(profiles, label),
            confirm="Repeat at the marked seat, then at nearby offsets. Compare the same band on each channel.")

    delay = comp["timing"]["median_delta_ms"]
    if abs(delay) >= .2:
        a, b = (m["timing"]["lr_delay_ms_iqr"] for m in profiles)
        yield dict(
            category="timing",
            observation=f"Median R minus L arrival changed by {delay:+.3f} ms.",
            uncertainty=(f"Position IQRs are {a:.3f} and {b:.3f} ms. "
                         "They do not measure timing repeatability."),
            confirm="Repeat both arrival measurements at the marked seat with the same timing reference.")

    decay = []
    reflections = []
    for ch, changes in comp["channels"].items():
        ca, cb = (m["channels"][ch] for m in profiles)
        for centre, change in changes["decay_delta_s"].items():
            if change is not None and abs(change) >= .05:
                decay.append((abs(change), ch, centre, change,
                              ca["decay_positions"][centre], cb["decay_positions"][centre]))
        for key, (name, threshold, unit) in _REFLECTIONS.items():
            change = changes["reflection_delta"][key]
            if abs(change) < threshold:
                continue
            # A largest peak in a nearly silent tail can be a noise sample.
            strength = "strongest_reflection_db" if unit == "ms" else key
            if min(c["reflection"][strength]["median"] for c in (ca, cb)) < -40:
                continue
            reflections.append((abs(change)/threshold, ch, name, change, unit,
                                ca["reflection"][key]["iqr"], cb["reflection"][key]["iqr"]))
    if decay:
        _, ch, centre, change, na, nb = max(decay)
        yield dict(
            category="decay",
            observation=f"{ch} median T20 at {centre} Hz changed by {change:+.3f} s.",
            uncertainty=(f"Supporting positions in A and B number {na} and {nb}. "
                         "They may cover different seats and noise floors."),
            confirm="Repeat with equal recording tails in a quiet room. Check decay above the noise floor.")
    if reflections:
        _, ch, name, change, unit, a, b = max(reflections)
        yield dict(
            category="reflection",
            observation=f"{ch} median {name} changed by {change:+.2f} {unit}.",
            uncertainty=(f"Position IQRs are {a:.2f} and {b:.2f} {unit}. "
                         "The strongest peak can switch between paths."),
            confirm="Repeat with the mic fixed. Align direct arrivals and compare the same impulse windows.")


def guidance(comp, ma, mb):
    """Return bounded prompts separately from the underlying measurements."""
    reasons = []
    provenance = comp["provenance"]
    if provenance["measurements_match"]:
        reasons.append("Measurement content matches. Make an independent capture to check drift.")
    if not provenance["mic_cal_match"]:
        reasons.append("Mic calibration differs. Reprocess both captures with the same calibration.")
    if ma["positions"] != mb["positions"]:
        reasons.append("Position counts or weights differ. Compare the same positions and weights.")
    if reasons:
        return {"cautions": reasons, "checks": []}
    cautions = ["Verify the same mic locations, order, gain and DSP settings. The profiles cannot confirm them."]
    if min(comp["position_counts"]) == 1:
        cautions.append("One position cannot establish variation across seats.")
    if any(m["repeatability"]["positions_with_repeats"] < m["positions"]["count"] for m in (ma, mb)):
        cautions.append("Repeat sweeps do not cover every position in both captures.")
    return {"cautions": cautions, "checks": list(_observations(comp, (ma, mb)))}


def format_guidance(section):
    lines = ["", "Checks for possible drift (B minus A)",
             "These prompts cannot identify a cause or establish audibility."]
    lines.extend(f"  {text}" for text in section["cautions"])
    if not section["checks"]:
        lines.append("  No individual change flagged. This does not establish stability.")
    for item in section["checks"]:
        lines.extend([f"  {item['observation']}", f"    {item['uncertainty']}",
                      f"    {item['confirm']}"])
    return lines
