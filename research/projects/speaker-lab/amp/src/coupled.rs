//! Offline only. The input and output here are at the electrical solver rate.
//! The Python bridge applies identical interpolation and decimation to all taps.
use crate::{RATE, model, speaker::Speaker};
use audivane_dsp_core::harmonics::circuit::coupled::{Port, StereoPort};
use audivane_protocol::CircuitModel;
use serde_json::{Value, json};
use std::error::Error;
use std::fs;
use std::io::{BufWriter, Write};

const SKIRT: usize = 39;

// Source jack volts for 0 dBFS, calibrated once on the unmodified 8 ohm
// stock graphs at 48 kHz. Keep them fixed when changing load or sample rate.
// Check against the public graph builder below.
fn drive_peak(amp: &str) -> Result<f64, String> {
    match amp {
        "set" | "set_tube" => Ok(2.2510250584592018),
        "pp" => Ok(1.5355767470615553),
        "ss" => Ok(1.5),
        "ideal" => Ok(5.0),
        _ => Err("unknown coupled amplifier".into()),
    }
}

#[derive(Default)]
struct Meters {
    tw_current: f64,
    tw_excursion: f64,
    tw_temp: f64,
    tw_pressure: f64,
    excursion: f64,
    current: f64,
    current2: f64,
    terminal: f64,
    load: f64,
    power: f64,
    peak_t: f64,
    final_t: f64,
    flow: f64,
    pressure: f64,
    kcl: f64,
    iterations: usize,
    max_iterations: usize,
}

pub(super) fn run(args: &[String]) -> Result<(), Box<dyn Error>> {
    let [config, src, dst] = args else {
        return Err("expected coupled CONFIG.json INPUT OUTPUT".into());
    };
    let params: Value = serde_json::from_slice(&fs::read(config)?)?;
    let name = params["amp"].as_str().ok_or("missing amplifier")?;
    let reference = drive_peak(name)?;
    let factor = match params["factor"].as_u64() {
        Some(4) => 4,
        Some(8) => 8,
        _ => return Err("expected 4x or 8x electrical simulation".into()),
    };
    let rate = RATE * factor as f64;
    let re = params["driver"]["re"].as_f64().ok_or("missing Re")?;
    if !(2.0..=16.0).contains(&re) {
        return Err("invalid Re".into());
    }
    let shared = params["shared"].as_bool().unwrap_or(false);
    let lanes = if shared { 2 } else { 1 };
    let (mut mono, mut stereo, idle) = if name == "ideal" {
        if shared {
            return Err("ideal source has no supply".into());
        }
        (None, None, 0.)
    } else {
        let mut circuit = model(name)?;
        if let CircuitModel::SeTriode(amp) = &mut circuit {
            amp.transformer.primary_h = params["primary_h"].as_f64().ok_or("missing primary H")?;
        }
        circuit.validate()?;
        if shared {
            let port = StereoPort::new(&circuit, rate, reference, re)?;
            let idle = port.idle_v();
            (None, Some(port), idle)
        } else {
            let port = Port::new(&circuit, rate, reference, re)?;
            let idle = port.idle_v();
            (Some(port), None, idle)
        }
    };
    let mut speakers = (0..lanes)
        .map(|_| Speaker::new(&params, rate, idle))
        .collect::<Result<Vec<_>, _>>()?;
    let bytes = fs::read(src)?;
    let (words, tail) = bytes.as_chunks::<8>();
    let frames = words.len() / lanes;
    let pad = SKIRT * factor;
    if !tail.is_empty()
        || !words.len().is_multiple_of(lanes)
        || frames <= pad * 2
        || !frames.is_multiple_of(factor)
    {
        return Err("invalid oversampled stream".into());
    }
    let n = frames - 2 * pad;
    // UI playback never reads electrical traces. Keep diagnostics available
    // on the solver clock and avoid writing three unused streams per lane.
    let traces = if params["radiators_only"].as_bool().unwrap_or(false) {
        2
    } else {
        5
    };
    let mut output = BufWriter::with_capacity(256 * 1024, fs::File::create(dst)?);
    let mut meters = [Meters::default(), Meters::default()];
    for (idx, frame) in words.chunks_exact(lanes).enumerate() {
        let mut x = [0.; 2];
        for (v, word) in x.iter_mut().zip(frame) {
            *v = f64::from_le_bytes(*word);
            if !v.is_finite() {
                return Err("nonfinite input".into());
            }
        }
        let evaluate = |ch: usize, volts| {
            let (current, sample) = speakers[ch].trial(volts)?;
            Ok::<_, String>((current, (current, sample)))
        };
        // Neither speaker is advanced until both coupled solves succeed.
        let (left, right) = if let Some(pair) = &mut stereo {
            let [l, r] = pair
                .step(x, evaluate)
                .map_err(|e| format!("tick {idx}: {e}"))?;
            (l, Some(r))
        } else {
            let l = match &mut mono {
                Some(amp) => amp
                    .step(x[0], |v| evaluate(0, v))
                    .map_err(|e| format!("tick {idx}: {e}"))?,
                None => {
                    let v = reference * x[0];
                    (v, evaluate(0, v)?.1, 0.0, 0)
                }
            };
            (l, None)
        };
        for (channel, (volts, (current, sample), kcl, steps)) in
            std::iter::once(left).chain(right).enumerate()
        {
            speakers[channel].commit(sample);
            let m = &mut meters[channel];
            let values = [
                sample.woofer_pa,
                sample.tweeter_pa,
                volts - idle,
                current - idle / re,
                sample.current_a - idle / re,
            ];
            if !values.iter().all(|v| v.is_finite()) || !kcl.is_finite() {
                return Err(format!("nonfinite coupled signal at {idx}").into());
            }
            for value in &values[..traces] {
                output.write_all(&value.to_le_bytes())?;
            }
            m.kcl = m.kcl.max(kcl.abs());
            m.max_iterations = m.max_iterations.max(steps);
            m.iterations += steps;
            if (pad..pad + n).contains(&idx) {
                m.tw_current = m.tw_current.max(sample.tw_current_a.abs());
                m.tw_temp = m.tw_temp.max(sample.tw_temp_c);
                m.tw_excursion = m.tw_excursion.max(sample.tw_excursion_m.abs());
                m.tw_pressure = m.tw_pressure.max(sample.tweeter_pa.abs());
                m.excursion = m.excursion.max(sample.excursion_m.abs());
                m.current = m.current.max(sample.current_a.abs());
                m.current2 += sample.current_a.powi(2);
                m.terminal = m.terminal.max(volts.abs());
                m.load = m.load.max(current.abs());
                m.power += volts * current;
                m.peak_t = m.peak_t.max(sample.temp_c);
                m.final_t = sample.temp_c;
                m.flow = m.flow.max(sample.port_m3_s.abs());
                m.pressure = m.pressure.max(sample.woofer_pa.abs());
            }
        }
    }
    output.flush()?;
    let report = meters[..lanes]
        .iter()
        .map(|m| {
            json!({
                "tw_peak_current_a":m.tw_current, "tw_peak_temp_rise_c":m.tw_temp,
                "tw_peak_excursion_mm":m.tw_excursion*1000., "tw_peak_pressure_pa":m.tw_pressure,
                "solver_rate":rate, "drive_peak_v":reference, "idle_v":idle,
                "peak_excursion_mm":m.excursion*1000., "peak_current_a":m.current,
                "rms_current_a":(m.current2/n as f64).sqrt(), "peak_terminal_v":m.terminal,
                "peak_load_a":m.load, "mean_power_w":m.power/n as f64,
                "peak_temp_rise_c":m.peak_t, "final_temp_rise_c":m.final_t,
                "peak_port_speed_m_s":m.flow / (std::f64::consts::PI * (0.055_f64/2.).powi(2)),
                "peak_pressure_pa":m.pressure, "max_kcl_a":m.kcl, "max_iterations":m.max_iterations,
                "mean_iterations":m.iterations as f64 / frames as f64
            })
        })
        .collect::<Vec<_>>();
    if shared {
        println!("{}", Value::Array(report));
    } else {
        println!("{}", report[0]);
    }
    Ok(())
}

#[test]
fn fixed_drives_match_stock_jacks() {
    for name in ["set", "set_tube", "pp", "ss"] {
        let graph = crate::wiring::native_reference_graph(
            model(name).unwrap(),
            Default::default(),
            audivane_protocol::LoadRef::Resistor { ohm: 8. },
            RATE,
        );
        assert!(
            (graph.devices[0].outputs[0].nominal_peak_v - drive_peak(name).unwrap()).abs() < 1e-7
        );
    }
}
