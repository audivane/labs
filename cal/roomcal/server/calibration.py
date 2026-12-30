"""Target import, filter design, calibration load and restore, and Verify jobs."""
import copy
import json
import math
import os
import re
import shlex
import sys

from .. import audio_io
from . import recovery, rig as RG, session as S, targets
from .api import ApiError, _num, bad

VARIANTS = ("full", "minphase")
DESIGN_RESERVED = {"--out", "--positions", "--centre", "--cal", "--variants", "--label", "--follower", "--help", "--target-csv"}


def design_warnings(r):
    """Warnings from the design report: each bundle's, and the crossover dip."""
    out = list(r.get("design_warnings") or [])
    for v, b in (r.get("bundles") or {}).items():
        out += [f"{v}: {w}" for w in b.get("warnings", [])]
    dip = r.get("crossover_dip")
    if dip and dip.get("fired"):
        from .. import xocheck
        out.append(xocheck.warning_text(dip))
    return out


class CalibrationCommands:
    """Design completion follows the owning session across session switches.
    Load and restore reserve the current session under App.lock via _job.
    Verify playback and its safety checks stay in App's run scheduler.
    """

    def _design(self, did):
        s = self._need_session()
        d = next((x for x in s.d["designs"] if x["id"] == did), None)
        if d is None:
            raise ApiError(404, "not_found", f"no design {did}")
        return s, d

    def cmd_target_capture(self, body, q):
        # Archive validation may take time. Keep the lock available to Stop
        # and recheck the active session in cmd_target_csv before publishing.
        with self.lock:
            if q.get("session") != self._need_session().name:
                raise bad("session changed, select the target again")
        try:
            text = targets.capture_text(q.get("name"), body)
        except (ValueError, OSError) as exc:
            raise bad(str(exc)) from exc
        return self.cmd_target_csv({"session": q["session"], "name": q["name"], "text": text}, {})

    def cmd_target_csv(self, body, q):
        with self.lock:
            s = self._need_session()
            if body.get("session") != s.name:
                raise bad("session changed, select the target again")
            try:
                source = targets.store(self.session_dir(), body.get("name"), body.get("text"))
            except (ValueError, OSError) as e:
                raise bad(str(e)) from e
            s.d.setdefault("target_files", {}).setdefault(source["id"], {})[source["name"]] = source
            self._save()
            return {"target_csv": source}

    def cmd_design(self, body, q):
        from .. import cli, design3
        with self.lock:
            s = self._need_session()
            if self._active_designs:
                raise ApiError(409, "busy", "a design is running")
            ids, centre = s.design_positions()
            if centre is None:
                raise bad("measure the seat first: the design needs an included seat run as its centre")
            v = body.get("variants", list(VARIANTS))
            v = [x.strip() for x in v.split(",")] if isinstance(v, str) else v
            if not isinstance(v, list) or not v or not set(v) <= set(VARIANTS):
                raise bad("variants: full, minphase or both")
            label = body.get("label") or s.name
            if not isinstance(label, str) or not re.match(r"^[A-Za-z0-9][A-Za-z0-9 ._-]{0,39}$", label):
                raise bad("label: up to 40 letters, digits, spaces, '.', '_' or '-'")
            args = ["--variants", ",".join(v), "--label", label, "--positions", ",".join(ids), "--centre", centre]
            source = None
            if "target_csv" in body:
                ref = body["target_csv"]
                if (body.get("session") != s.name or not isinstance(ref, dict)
                        or not isinstance(ref.get("id"), str) or not isinstance(ref.get("name"), str)):
                    raise bad("select a target CSV uploaded to this session")
                source = s.d.get("target_files", {}).get(ref["id"], {}).get(ref["name"])
                if not source:
                    raise bad("unknown target CSV in this session")
                if any(body.get(k) is not None for k in ("tilt", "bass_shelf")):
                    raise bad("a target CSV replaces tilt and bass shelf")
                try:
                    args += ["--target-csv", targets.checked_file(self.session_dir(), source["id"])]
                except (ValueError, OSError) as e:
                    raise bad(str(e)) from e
            if body.get("tilt") is not None:
                args += ["--tilt", f"{_num(body['tilt'], -3.0, 3.0, 'tilt'):g}"]
            if body.get("bass_shelf") is not None:
                args += ["--bass-shelf", f"{_num(body['bass_shelf'], -6.0, 12.0, 'bass_shelf'):g}"]
            for k, flag in (("align_lr", "--align-lr"), ("modal_eq", "--modal-eq")):
                if body.get(k) is not None and not isinstance(body[k], bool):
                    raise bad(f"{k} must be true or false")
                if body.get(k):
                    args.append(flag)
            if body.get("ring_cut"):
                args += ["--ring-cut", f"{_num(body['ring_cut'], 0.0, 12.0, 'ring_cut'):g}"]
            extra = body.get("extra_args") or []
            if isinstance(extra, str):
                try:
                    toks = shlex.split(extra)
                except ValueError as e:
                    raise bad(f"extra_args: {e}")
            elif isinstance(extra, list) and all(isinstance(x, str) for x in extra):
                toks = [x for x in extra if x.strip()]
            else:
                raise bad("extra_args: a list of design arguments (or one string)")
            if sum(len(x) for x in toks) > 2000:
                raise bad("extra_args: too long")
            extra = " ".join(toks)
            flags = cli.design_flags()
            i = 0
            while i < len(toks):
                tk = toks[i]
                name = tk.split("=", 1)[0]
                if name not in flags or name in DESIGN_RESERVED:
                    raise bad(f"extra_args: {name} is not a design flag the UI passes through")
                if source and name in ("--tilt", "--bass-shelf", "--bass-shelf-band"):
                    raise bad(f"extra_args: {name} conflicts with the target CSV")
                if flags[name] and "=" not in tk:
                    if i + 1 >= len(toks) or toks[i + 1].startswith("--"):
                        raise bad(f"extra_args: {name} needs a value")
                    i += 1
                i += 1
            try:
                design3.design_routing(self.session_dir(), ids)
            except (OSError, ValueError) as e:
                raise bad(str(e)) from e
            did = s.new_design_id()
            rel = f"designs/{did}"
            args = ["--out", rel] + args + toks
            warnings = [] if len(ids) >= 5 else [f"only {len(ids)} position(s): measure a few more spread spots "
                                                 "for a design that holds around the seat"]
            guidance = {i: {"role": s.get(i)["role"], "xyz": copy.deepcopy(S.pos_xyz(s.get(i)))} for i in ids}
            rec = {"id": did, "created": S.now_ms(), "args": args, "positions": ids, "centre": centre,
                   "position_guidance": guidance,
                   "status": "running", "dir": rel, "pngs": [], "variants": [], "warnings": warnings}
            if source:
                rec["target_csv"] = source.copy()
            s.d["designs"].append(rec)
            self._save()
            sdir = self.session_dir()
            sj = S.path_of(self.dir, s.name)
            key = (s.name, did)
            self._active_designs.add(key)
            self._log_locked(f"design {did}: {len(ids)} positions, centre {centre}" + (f", {extra}" if extra else ""))

        def done(job, res, err):
            base = os.path.join(sdir, rel)
            rep = os.path.join(base, "report")
            pngs = sorted(f"{rel}/report/{f}" for f in os.listdir(rep) if f.endswith(".png")) \
                if os.path.isdir(rep) else []
            variants = [x for x in v if os.path.isfile(os.path.join(base, "bundles", x, "bundle.json"))]
            try:
                with open(os.path.join(rep, "design.json")) as fh:
                    report = json.load(fh)
            except (OSError, ValueError):
                report = {}
            found_warnings = design_warnings(report)
            with self.lock:
                try:
                    owner = self.sess if self.sess and self.sess.name == s.name else S.load(sj)
                    record = next(x for x in owner.d["designs"] if x["id"] == did)
                    record.update(status="failed" if err else "done", pngs=pngs, variants=variants,
                                  physical_destinations=report.get("physical_destinations"),
                                  warnings=warnings + found_warnings + ([f"design failed: {err}"] if err else []))
                    owner.log(f"design {did} " + (f"failed: {err}" if err else "done"))
                    S.save(sj, owner)
                finally:
                    self._active_designs.discard(key)

        try:
            self._proc_job("design", [sys.executable, "-m", "roomcal", "design", "."] + args, sdir, done)
        except Exception as e:
            done(None, None, e)
            raise
        return {"design": did}

    def cmd_load(self, body, q):
        with self.lock:
            s, d = self._design(body.get("design"))
            v = body.get("variant")
            if d["status"] != "done" or v not in d["variants"]:
                raise bad(f"design {d['id']} has no finished variant {v!r}")
            if not self.dry and not getattr(self.rig, "avdsp", None):
                raise bad("loading needs Audivane DSP (avdsp not found)")
            self._busy()
            return self._calibration_job(s, d, v)

    def cmd_restore(self, body, q):
        if set(body) != {"revision"} or not isinstance(body["revision"], str) or not body["revision"]:
            raise bad("restore needs only the current calibration revision")
        with self.lock:
            self._busy()
            s = self._need_session()
            offer = recovery.offer(s.d)
            if not offer or body["revision"] != offer["revision"]:
                raise ApiError(409, "changed", "The loaded calibration changed. Check the current load.")
            if not offer["available"]:
                raise ApiError(409, "changed", offer["reason"])
            return self._calibration_job(s, restore=offer)

    def _calibration_job(self, s, design=None, variant=None, restore=None):
        # Called under self.lock. The load reservation lasts through the final save.
        root = self.session_dir()
        data = {k: copy.deepcopy(s.d[k]) for k in ("designs", "loaded", "load_history")}
        label = restore["label"] if restore else f"{design['id']} {variant}"
        attempted = False
        before = None

        def fn(on_line):
            nonlocal attempted, before
            previous = recovery.checked_history(data)[-2] if restore else None
            if restore:
                on_line("Checking the current calibration. Avoid changes in other clients during restore.")
                bundle = recovery.saved_bundle(root, data["designs"], previous)
            else:
                bundle = recovery.Bundle(root, design, variant)
            if bundle:
                boost = RG.bundle_boost_db(bundle.path)
                on_line(f"largest filter gain: {boost:+.1f} dB (verify sweeps start this much lower; "
                        "Audivane DSP holds the confirmed level)")

            # Check again after the gain calculation. The CLI has no atomic compare-and-load.
            aud, before = recovery.read_state(self.rig)
            affected = set(bundle.followers if bundle else ())
            if bundle:
                recovery.Bundle(root, bundle.design, bundle.variant).check_files(bundle.files)
            if restore:
                if not before or before.get("calibration_revision") != restore["revision"]:
                    raise RG.RigError(recovery.CHANGED)
                history = recovery.prior(root, data, aud, before)
                affected.update(history[-1]["routes"].keys() - {"master"})
                if not affected.issubset(previous.get("followers", {})):
                    raise RG.RigError(recovery.FOLLOWERS)
                recovery.check_routes(aud, previous, bundle)
                if bundle and self._pair_warning(bundle.design, aud):
                    raise RG.RigError(recovery.ROUTES)
                recovery.check_followers(history[-1], recovery.follower_hashes(self.rig, before, affected))
                history = history[:-2]
            else:
                try:
                    history = recovery.prior(root, data, aud, before)
                    affected.update(history[-1]["routes"].keys() - {"master"})
                    hashes = recovery.follower_hashes(self.rig, before, affected)
                    recovery.check_followers(history[-1], hashes, extending=True)
                except RG.RigError as e:
                    history = [{"reason": str(e)}]
                    on_line(f"Cannot restore the previous calibration: {e}")

            attempted = True
            if bundle is None:
                self.rig.unload_bundle(on_line)
                aud, current = recovery.read_state(self.rig)
                if current is not None:
                    raise RG.RigError("Unload was not confirmed. Check Audivane DSP.")
                recovery.check_routes(aud, previous, None)
                recovery.check_followers(previous, recovery.follower_hashes(self.rig, current, affected))
                return None, [], aud

            calibration = self.rig.load_bundle(bundle.path, on_line)
            revision = calibration["calibration_revision"]
            aud, current = recovery.read_state(self.rig)
            recovery.Bundle(root, bundle.design, bundle.variant).check_files(bundle.files)
            loaded = self._loaded_bundle(bundle, boost, calibration, aud, on_line)
            if not restore and loaded["verify_note"]:
                # Preserve the existing diagnostic for a load without usable Verify routes.
                loaded["recovery_note"] = loaded["verify_note"]
                return loaded, [], aud
            if (not current or not isinstance(revision, str) or not revision
                    or current.get("calibration_revision") != revision
                    or current.get("path") != bundle.path or current.get("enabled") is not True
                    or revision == (before or {}).get("calibration_revision")
                    or (restore and revision == previous["calibration_revision"])
                    or audio_io.calibration_follower_bindings(bundle.followers, current) != loaded["follower_bindings"]):
                raise RG.RigError("Load was not confirmed. Check Audivane DSP.")
            try:
                record = bundle.record(aud, current)
                if self._pair_warning(loaded, aud):
                    raise RG.RigError(recovery.ROUTES)
                hashes = recovery.follower_hashes(self.rig, current, affected)
                if restore:
                    recovery.check_followers(previous, hashes)
                    if "followers" in previous:
                        record["followers"] = previous["followers"]
                    if record != dict(previous, calibration_revision=revision):
                        raise RG.RigError(recovery.CHANGED)
                else:
                    record["followers"] = hashes
            except RG.RigError as e:
                if restore:
                    raise
                loaded["recovery_note"] = str(e)
                on_line(f"Restore unavailable: {e}")
                return loaded, [], aud
            history = history + [record]
            loaded["history_sha256"] = recovery.digest(history)
            return loaded, history, aud

        def done(job, res, err):
            if err:
                # A refused command need not disarm the previous, still verified load.
                # A timeout or failed readback may have changed the DSP. Fail closed.
                if attempted:
                    try:
                        unchanged = (recovery.calibration_fields(before)
                                     == recovery.calibration_fields(self.rig.show_bundle()))
                    except RG.RigError:
                        unchanged = False
                    if not unchanged:
                        with self.lock:
                            s.d.update(loaded=None, load_history=[])
                            self._save()
                self.log(f"{'Restoring' if restore else 'Loading'} {label} failed: {err}")
                return
            loaded, history, aud = res
            with self.lock:
                s.d.update(loaded=loaded, load_history=history)
                if self.devices is not None:
                    self.devices = dict(self.devices, audivane=aud)
                self._log_locked(f"{'Restored' if restore else 'Loaded'} {label}."
                                 + (" Check the convolution list shows only the room calibration on." if loaded else ""))
                self._save()

        return {"job": self._job("load", fn, done)}

    def _loaded_bundle(self, bundle, boost, calibration, aud, on_line):
        """Rebuild the Verify state from each new load, including a restore."""
        bindings = audio_io.calibration_follower_bindings(bundle.followers, calibration)
        routes = {n: [] for n in "LR"}
        destinations = {n: [] for n in "LR"}
        note = None
        if bindings is None:
            note = "Verify needs an installed follower binding from Audivane DSP. Check the follower and reload."
            on_line(note)
        else:
            # Processing ahead of the matrix (Stereo Image, crossfeed) can carry one
            # input to both of a device's channels, so a target's sweep may play on
            # either output of every device it enters, not only the matrix rows.
            for device, matrix in audio_io.calibration_outputs(bundle.devices, bindings).items():
                for c, n in enumerate("LR"):
                    if matrix.get(c):
                        routes[n].append({"device": device, "channel": c})
                        destinations[n].extend({"device": device, "channel": o} for o in (0, 1))
        loaded = {"design": bundle.design["id"], "variant": bundle.variant, "at": S.now_ms(), "boost_db": boost,
                  "calibration_revision": calibration["calibration_revision"], "routes": routes,
                  "destinations": destinations, "physical_destinations": bundle.design.get("physical_destinations"),
                  "follower_bindings": bindings, "verify_note": note}
        warning = self._pair_warning(loaded, aud)
        if warning:
            on_line(warning)
        return loaded

    def _verify_default(self, d, guidance):
        """The design's centre plus the three original spread spots farthest apart."""
        centre = d["centre"]
        if not guidance.get(centre, {}).get("xyz"):
            raise bad(f"no original position guidance for {centre}: pick Verify spots with known positions")
        chosen = [centre]
        pts = [guidance[centre]["xyz"]]
        cand = [i for i, g in guidance.items() if i != centre and g["role"] == "spread" and g["xyz"]]
        for _ in range(3):
            if not cand:
                break
            best = max(cand, key=lambda i: min(math.dist([guidance[i]["xyz"][k] for k in "xyz"],
                                                         [p[k] for k in "xyz"]) for p in pts))
            chosen.append(best)
            pts.append(guidance[best]["xyz"])
            cand.remove(best)
        return chosen

    def cmd_verify_plan(self, body, q):
        with self.lock:
            self._busy()
            s, d = self._design(body.get("design"))
            v = body.get("variant")
            if d["status"] != "done" or v not in d["variants"]:
                raise bad(f"design {d['id']} has no finished variant {v!r}")
            guidance = s.position_guidance(d)
            pos = body.get("positions")
            if pos is None:
                pos = self._verify_default(d, guidance)
            if not isinstance(pos, list) or not pos or not all(isinstance(x, str) and x in d["positions"] for x in pos):
                raise bad(f"positions: some of design {d['id']}'s positions")
            missing = [i for i in pos if not guidance.get(i, {}).get("xyz")]
            if missing:
                raise bad(f"no original position guidance for {', '.join(missing)}")
            s.d["verify"] = {"design": d["id"], "variant": v, "plan": list(dict.fromkeys(pos)), "png": None,
                             "json": None}
            s.d["step"] = "verify"
            lo = s.d.get("loaded")
            self._save()
        if not lo or (lo["design"], lo["variant"]) != (d["id"], v):
            self.log(f"verify plan for {d['id']} {v}, but that calibration is not the one loaded: load it first")
        return {"plan": s.d["verify"]["plan"]}

    def cmd_verify_analyse(self, body, q):
        s = self._need_session()
        with self.lock:
            v = s.d.get("verify")
            if not v:
                raise bad("make a verify plan first")
            runs = {}
            for m in s.verify_runs(v):          # good runs made with this plan's bundle playing
                if m["verify"]["of"] in v["plan"]:
                    runs[m["verify"]["of"]] = m["file"]
            if not runs:
                raise bad("measure at least one verify position first")
            d = next(x for x in s.d["designs"] if x["id"] == v["design"])
            out = f"verify/{v['design']}-{v['variant']}"
            os.makedirs(os.path.join(self.session_dir(), out), exist_ok=True)
            argv = [sys.executable, "-m", "roomcal", "verify", f"{d['dir']}/report/predicted.npz",
                    *[runs[k] for k in v["plan"] if k in runs], "--variant", v["variant"],
                    "--png", f"{out}/verify.png", "--json", f"{out}/verify.json"]
            sdir = self.session_dir()

        def done(job, res, err):
            with self.lock:
                if not err and self.sess is s and s.d.get("verify") is v:
                    v["png"], v["json"] = f"{out}/verify.png", f"{out}/verify.json"
                    self._save()
            self.log(f"verify {v['design']} {v['variant']}: " + (f"failed: {err}" if err else
                                                                  f"{len(runs)} position(s) compared"))
        return {"job": self._proc_job("verify", argv, sdir, done)}
