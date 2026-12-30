"""One watched, bypassed ear take, owned by the same Stop button as a room sweep."""
import secrets
import threading

from .. import audio_io, ears
from . import rig as RG, session as S


def message(error):
    detail = str(error).strip().removeprefix("ears: ").removeprefix("ear-filters: ")
    if isinstance(error, OSError) or "--" in detail or " /" in detail or detail.startswith("/") or "\n" in detail:
        return "Check the ear recording, device settings and file permissions, then try again."
    return detail[:400] or "Check the ear measurement settings and try again."


def readiness(app):
    """Describe Setup's exact ear route."""
    problems = {}
    result = dict(route=None, blockers=problems)
    if app.dry or app.rig.kind != "local" or not app.sess:
        problems["devices"] = "Live capture needs a local session with audio enabled."
        return result
    setup = app.sess.setup
    devices = app.devices or {}
    aud = devices.get("audivane") or {}
    routes = app.resolved_routes(aud, role="seat")
    main = app.main_device(aud)
    master = next((o for o in aud.get("outputs", []) if o.get("role") == "master"), {})
    pair = master.get("output_channels")
    if not aud.get("running"):
        problems["devices"] = "Start Audivane DSP and rescan devices."
    elif not aud.get("measure_run"):
        problems["devices"] = "Update Audivane DSP for measurement playback, then rescan."
    elif aud.get("dsp_enabled") is False:
        problems["devices"] = "Turn on DSP in Audivane, then rescan."
    elif issue := RG.mute_issue(aud):
        problems["devices"] = issue
    elif aud.get("error"):
        problems["devices"] = "Resolve the audio error in Audivane DSP, then rescan."
    elif not main or main == "master" or not audio_io.valid_output_pair(pair):
        problems["devices"] = "Select a main stereo output pair in Audivane DSP and rescan."
    elif (setup["playback"]["backend"] != "audivane" or
          any((routes or {}).get(n) != [[main, ch, pair[ch]]] for ch, n in enumerate("LR"))):
        problems["route"] = "Route L and R directly to channels 1 and 2 of the Audivane main device."

    cap = {k: setup["capture"][k] for k in ("backend", "device", "channels")}
    count = cap["channels"]
    source = next((d for d in devices.get("capture", [])
                   if d["backend"] == cap["backend"] and d["id"] == cap["device"]), None)
    if cap["backend"] not in ("alsa", "pw") or not cap["device"].strip() or not source:
        problems["input"] = "Select a scanned capture device in Mic or rescan devices."
    elif (devices.get("tools") or {}).get("arecord" if cap["backend"] == "alsa" else "pw_record") is False:
        name = "ALSA" if cap["backend"] == "alsa" else "PipeWire"
        problems["input"] = f"{name} recording is unavailable. Select another input or restore {name} and rescan."
    elif source.get("rate_ok") is not True:
        problems["input"] = ("Choose an input that opens at 48 kHz." if source.get("rate_ok") is False
                             else "Rescan to verify that this input opens at 48 kHz.")
    elif type(count) is not int or not 2 <= count <= 64:
        problems["input"] = "A mono mic works for room sweeps. Select at least two simultaneous ear inputs."
    elif ((cap["backend"] == "alsa" and count not in (source.get("channel_counts") or []))
          or (cap["backend"] == "pw" and count != source.get("channels"))):
        problems["input"] = f"{cap['device']} does not offer {count} inputs at 48 kHz. Check Mic and rescan."
    if not problems:
        result["route"] = dict(main_device=main, output_pair=list(pair), capture=cap)
    return result


def route(app):
    return readiness(app)["route"]


def start(app, argv, out, body):
    """Start with app.lock held. Only server-built plan arguments go to the child."""
    from .app import ApiError, bad
    sess = app._need_session()
    app._busy()
    if not app.conn_live(body.get("conn")):
        raise bad("Start this take on a connected page with a Stop button")
    page = next(q for q, _ in app.subs if q.conn == body["conn"])
    # Consume each gesture once on its initiating event stream, even if the route changed.
    sequence = body.get("sequence")
    if (type(sequence) is not int or not 0 < sequence <= 2**53 - 1
            or any(key in body for key in ("review", "confirm", "token"))):
        raise bad("Use Capture on the connected page.")
    if sequence <= getattr(page, "ear_sequence", 0):
        raise ApiError(409, "changed", "This capture request has already been used.")
    page.ear_sequence = sequence
    status = readiness(app)
    current = status["route"]
    if current is None:
        raise bad(" ".join(status["blockers"].values()))
    if (not audio_io.valid_output_pair(body.get("output_pair")) or not isinstance(body.get("capture"), dict)
            or type(body["capture"].get("channels")) is not int
            or any(body.get(k) != v for k, v in current.items())):
        raise ApiError(409, "changed", "The ear capture devices changed. Check the route and try again")
    cap = current["capture"]
    argv = [*argv, "--capture", "--expect-main-device", current["main_device"],
            "--expect-output-pair", *map(str, current["output_pair"]),
            "--cap-backend", cap["backend"], "--cap-dev", cap["device"], "--cap-ch", str(cap["channels"])]
    try:
        args = ears._server_args(argv)
        cfg, _, _ = ears._plan(args)
    except (SystemExit, ValueError, OSError) as e:
        raise bad("Check the ear input channels, calibration files and timing gate.") from e
    expected = RG.expected_seconds(dict(targets=cfg["targets"], sweep_s=cfg["sweep_len"],
                                        gap_s=cfg["gap_s"], preroll_s=cfg["preroll_s"], f1_hz=cfg["f1"]))
    now = S.now_ms()
    run = {"id": out.name, "kind": "ears", "token": secrets.token_hex(8), "phase": "running",
           "starts_at": now, "started_at": now, "cue_until": now - 2000, "expected_s": expected,
           "target": None, "purpose": None, "stop_status": None, "_cancel": threading.Event(),
           "_ack": (body["conn"], now), "_sess": sess, "_level": args.level,
           **app._playback_snapshot("seat")}
    worker = threading.Thread(target=_capture, args=(app, run, current, argv, out), daemon=True)
    run["_thread"] = worker
    app.run = run
    try:
        worker.start()
    except RuntimeError:
        app.run = None
        raise
    return {"id": run["id"]}


def _capture(app, run, confirmed, argv, out):
    def check():
        app._check_play(run)  # fresh DSP status, session, owner and requesting page
        with app.lock:
            if route(app) != confirmed:
                raise RG.RigError("The ear capture devices changed. Check the route")

    try:
        try:
            app._close_probe()
            app.rig.ears(argv, out, run, check)
        finally:
            app._settle(run)
        app.log(f"Ear capture {run['id']} saved")
    except Exception as e:
        why = "stopped" if isinstance(e, RG.Cancelled) else message(e)
        app.log(f"Ear capture {run['id']} failed: {why}")
        try:
            with out.with_name(out.name + ".error").open("x", encoding="utf-8") as f:
                f.write(why + "\n")
        except OSError as error:
            app.log(f"Could not save the ear capture error: {error}")
    finally:
        try:
            for side in ("left", "right"):
                path = out.parent / f"{out.name}-{side}.txt"
                if path.exists() and out.is_dir():
                    path.rename(out/f"cal-{side}.txt")
                else:
                    path.unlink(missing_ok=True)
        except OSError as error:
            app.log(f"Could not archive ear calibration: {error}")
        finally:
            app._end_run(run)
