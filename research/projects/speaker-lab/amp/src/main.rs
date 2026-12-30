mod coupled;
#[path = "../../../../../dsp/crates/dsp-core/tests/common/harmonics_reference.rs"]
mod harmonics_reference;
mod speaker;
#[path = "../../../../../dsp/crates/dsp-core/tests/common/harmonics_wiring.rs"]
mod wiring;
use audivane_dsp_core::{Stage, harmonics::Harmonics};
use audivane_protocol::{
    CircuitModel, HarmonicsDeviceKind, ImpedanceCurve, ImpedancePoint, LoadRef, circuit::*,
};
use serde_json::json;
use std::{env, fs};
const RATE: f64 = 48000.;

fn model(id: &str) -> Result<CircuitModel, String> {
    Ok(match id {
        "set" => CircuitModel::SeTriode(SE_TRIODE_REFERENCE),
        "set_tube" => {
            let mut amp = SE_TRIODE_REFERENCE;
            amp.supply.kind = SupplyKind::TubeRectifier;
            CircuitModel::SeTriode(amp)
        }
        "pp" => CircuitModel::PpPentode(PpPentodeCircuit {
            dual_mono: false,
            supply: PP_SILICON_SUPPLY,
            transformer: PP_OUTPUT_TRANSFORMER,
            screen_feed_ohm: 2200.,
        }),
        "ss" => CircuitModel::SsFeedback(SS_FEEDBACK_REFERENCE),
        _ => return Err("expected set, set_tube, pp or ss".into()),
    })
}

fn curve(bytes: &[u8]) -> Result<LoadRef, String> {
    let rows: Vec<[f64; 3]> = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
    let curve = ImpedanceCurve {
        name: "Speaker Lab".into(),
        points: rows
            .into_iter()
            .map(|[hz, re, im]| ImpedancePoint {
                hz,
                ohm: re.hypot(im),
                deg: Some(im.atan2(re).to_degrees()),
            })
            .collect(),
    };
    curve.validate()?;
    Ok(LoadRef::Curve(curve))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<_> = env::args().collect();
    if a.get(1).is_some_and(|name| name == "coupled") {
        return coupled::run(&a[2..]);
    }
    if !(5..=6).contains(&a.len()) {
        return Err("usage: speaker-amp AMP LOAD.json INPUT OUTPUT [PRIMARY_H]".into());
    }
    let load = curve(&fs::read(&a[2])?)?;
    let bytes = fs::read(&a[3])?;
    let (frames, tail) = bytes.as_chunks::<8>();
    let mut data: Vec<_> = frames.iter().map(|b| f64::from_le_bytes(*b)).collect();
    if data.is_empty() || !tail.is_empty() || !data.iter().all(|x| x.is_finite() && x.abs() <= 1.) {
        return Err("expected normalized mono f64le".into());
    }
    let samples = data.len();
    let excited = data.iter().any(|&x| x != 0.);
    // Lock both jack scales before changing the load or transformer.
    let mut graph = wiring::native_reference_graph(
        model(&a[1])?,
        Default::default(),
        LoadRef::Resistor { ohm: 8. },
        RATE,
    );
    let drive = graph.devices[0].outputs[0].nominal_peak_v;
    let output = graph.devices[2].inputs[0].nominal_peak_v;
    if drive != graph.devices[1].inputs[0].nominal_peak_v {
        return Err("reference calibration failed".into());
    }
    graph.devices[2].inputs[0].impedance = load;
    let HarmonicsDeviceKind::Amplifier(amp) = &mut graph.devices[1].kind else {
        unreachable!()
    };
    let m = &mut amp.circuit.as_mut().unwrap().model;
    let primary = match m {
        CircuitModel::SeTriode(c) => {
            if let Some(h) = a.get(5) {
                c.transformer.primary_h = h.parse()?;
            }
            Some(c.transformer.primary_h)
        }
        _ if a.len() == 6 => return Err("primary_h requires set".into()),
        _ => None,
    };
    m.validate()?;
    let mut stage = Harmonics::try_new(&graph, RATE, 1)?;
    let delay = stage.latency_frames();
    data.resize(samples + delay, 0.);
    for block in data.chunks_mut(512) {
        stage.process(&mut [block]);
    }
    if !data.iter().all(|x| x.is_finite()) {
        return Err("nonfinite solver output".into());
    }
    let y = &mut data[delay..];
    for v in &mut *y {
        *v *= output;
    }
    let peak = y.iter().fold(0f64, |p, x| p.max(x.abs()));
    let muted = excited && peak == 0.;
    let c = stage.last_circuit().ok_or("missing circuit")?;
    let s = c.solve_stats();
    println!(
        "{}",
        json!({"amp":a[1],"primary_h":primary,"samples":samples,"delay":delay,"peak_v":peak,"muted":muted,
        "drive_peak_v":drive,"output_scale_v":output,"native_peak_v":c.native_voltage_reference(),"solver_rate":c.circuit_rate(),
        "failed":s.failed,"skipped":s.skipped,"cap_denials":s.cap_denials,"resets":s.resets,"clipped":s.clipped})
    );
    if !peak.is_finite() || muted || s.failed + s.skipped + s.cap_denials + s.resets + s.clipped > 0
    {
        return Err("invalid render".into());
    }
    fs::write(
        &a[4],
        y.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
    )?;
    Ok(())
}

#[test]
fn complex_load() {
    let LoadRef::Curve(c) = curve(b"[[2,3,4],[100,8,0],[20000,3,-4]]").unwrap() else {
        panic!()
    };
    assert_eq!(c.points[0].ohm, 5.);
    assert!((c.points[2].deg.unwrap() + 53.130102).abs() < 1e-6);
    assert!(curve(b"[[2,3,4],[2,8,0],[20000,3,-4]]").is_err());
}
