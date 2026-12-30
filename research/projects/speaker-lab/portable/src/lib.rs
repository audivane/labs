//! Continuous small-signal response at 1 m, before crossover and propagation.

use num_complex::Complex64;
use std::f64::consts::TAU;

mod abi;

const RHO: f64 = 1.184;
const SOUND_SPEED: f64 = 343.0;
const PORT_Q: f64 = 7.0;
pub const POINTS: usize = 24 + 241;

#[derive(Clone, Copy, Debug)]
pub struct Design {
    pub vented: bool,
    pub volume_l: f64,
    pub tuning_hz: f64,
    pub fs_hz: f64,
    pub vas_l: f64,
    pub qes: f64,
    pub qms: f64,
    pub re_ohm: f64,
    pub le_mh: f64,
    pub sd_cm2: f64,
}

pub struct Plot {
    pub hz: [f64; POINTS],
    /// Smoothed pressure level relative to its mean in the 500 Hz to 2 kHz band.
    pub db: [f64; POINTS],
    /// Magnitude of the terminal impedance.
    pub ohm: [f64; POINTS],
    pub f3_hz: Option<f64>,
}

struct Driver {
    re: f64,
    le: f64,
    bl: f64,
    mass: f64,
    k: f64,
    damping: f64,
    sd: f64,
    cab: f64,
    port: Option<(f64, f64)>,
}

impl Design {
    fn driver(self) -> Result<Driver, &'static str> {
        // Match physical.LIMITS, including tuning when the box is sealed.
        for (name, value, low, high) in [
            ("volume_l", self.volume_l, 4., 150.),
            ("tuning_hz", self.tuning_hz, 10., 120.),
            ("fs_hz", self.fs_hz, 10., 150.),
            ("vas_l", self.vas_l, 3., 150.),
            ("qes", self.qes, 0.2, 1.5),
            ("qms", self.qms, 1., 12.),
            ("re_ohm", self.re_ohm, 2., 16.),
            ("le_mh", self.le_mh, 0.05, 3.),
            ("sd_cm2", self.sd_cm2, 35., 500.),
        ] {
            if !(low..=high).contains(&value) {
                return Err(name);
            }
        }
        let w0 = TAU * self.fs_hz;
        let wb = TAU * self.tuning_hz;
        let sd = self.sd_cm2 * 1e-4;
        let bulk = RHO * SOUND_SPEED.powi(2);
        let k = bulk * sd.powi(2) / (self.vas_l * 1e-3);
        let mass = k / w0.powi(2);
        let cab = self.volume_l * 1e-3 / bulk;
        let mp = 1. / (wb.powi(2) * cab);
        Ok(Driver {
            re: self.re_ohm,
            le: self.le_mh * 1e-3,
            bl: (w0 * mass * self.re_ohm / self.qes).sqrt(),
            mass,
            k,
            damping: w0 * mass / self.qms,
            sd,
            cab,
            port: self.vented.then_some((mp, wb * mp / PORT_Q)),
        })
    }

    /// Invalid controls return the corresponding physical.py field name.
    pub fn analyze(self) -> Result<Plot, &'static str> {
        let driver = self.driver()?;
        let hz = frequencies();
        let mut power = [0.; POINTS];
        let ohm = std::array::from_fn(|i| {
            let (z, p) = driver.response(hz[i]);
            power[i] = p.norm_sqr();
            z.norm()
        });
        let db = response_db(&hz, &power);
        Ok(Plot {
            hz,
            db,
            ohm,
            f3_hz: bass_f3(&hz, &db),
        })
    }
}

impl Driver {
    // Complex terminal ohms and Pa/V at 1 m. Dynamic stiffness keeps DC finite.
    fn response(&self, hz: f64) -> (Complex64, Complex64) {
        let s = Complex64::new(0., TAU * hz);
        let (box_stiffness, flow_ratio) = match self.port {
            None => (Complex64::from(1. / self.cab), Complex64::from(1.)),
            Some((mp, rp)) => {
                let port_z = rp + s * mp;
                let t = s * self.cab * port_z;
                // The port opposes cone flow below tuning. Combine before division.
                (s * port_z / (1. + t), t / (1. + t))
            }
        };
        let stiffness =
            self.k + s * (self.damping + s * self.mass) + self.sd.powi(2) * box_stiffness;
        let z = self.re + s * self.le + s * self.bl.powi(2) / stiffness;
        let velocity = s * self.bl / (stiffness * z);
        let pressure = (RHO / TAU) * s * self.sd * velocity * flow_ratio;
        (z, pressure)
    }
}

fn frequencies() -> [f64; POINTS] {
    // lab.py joins two NumPy geomspace grids. Preserve the rounding of both
    // cutoff bins so comparisons for F3 and reference level agree on all hosts.
    std::array::from_fn(|i| match i {
        0..24 => 10. * 2_f64.powf(i as f64 / 24.),
        104 => 200_f64.next_up(),
        184 => 2000_f64.next_up(),
        _ => 20. * 10_f64.powf((i - 24) as f64 / 80.),
    })
}

fn response_db(hz: &[f64; POINTS], power: &[f64; POINTS]) -> [f64; POINTS] {
    // scipy.ndimage.gaussian_filter1d with sigma 3.4 and nearest edge extension.
    const RADIUS: usize = 14;
    let weights: [f64; 2 * RADIUS + 1] =
        std::array::from_fn(|i| (-0.5 * ((i as f64 - RADIUS as f64) / 3.4).powi(2)).exp());
    let sum = weights.iter().sum::<f64>();
    let mut db: [f64; POINTS] = std::array::from_fn(|i| {
        let smooth = weights
            .iter()
            .enumerate()
            .map(|(j, weight)| weight * power[(i + j).saturating_sub(RADIUS).min(POINTS - 1)])
            .sum::<f64>()
            / sum;
        10. * smooth.max(1e-15).log10()
    });
    let band = &db[hz.partition_point(|&f| f < 500.)..hz.partition_point(|&f| f <= 2000.)];
    let reference = band.iter().sum::<f64>() / band.len() as f64;
    db.iter_mut().for_each(|v| *v -= reference);
    db
}

fn bass_f3(hz: &[f64], db: &[f64]) -> Option<f64> {
    let mut peak = 0;
    for i in 1..hz.partition_point(|&f| f <= 200.) {
        if db[i] > db[peak] {
            peak = i;
        }
    }
    let threshold = db[peak] - 3.;
    let i = db[..peak].iter().rposition(|&d| d < threshold)?;
    let fraction = (threshold - db[i]) / (db[i + 1] - db[i]);
    Some(hz[i] * (hz[i + 1] / hz[i]).powf(fraction))
}

#[cfg(test)]
mod tests {
    use super::*;

    const DEFAULT: Design = Design {
        vented: true,
        volume_l: 20.,
        tuning_hz: 36.02670176517383,
        fs_hz: 55.,
        vas_l: 35.,
        qes: 0.35,
        qms: 2.8,
        re_ohm: 6.4,
        le_mh: 0.7,
        sd_cm2: 133.,
    };

    #[test]
    fn complex_response_matches_virtual_speaker_at_resonance_and_dc() {
        // rounds/2026-12-29-virtual-speaker/virtual_speaker.py solve(55, box)
        for (vented, z, p) in [
            (
                false,
                Complex64::new(8.447181127548983, 10.27309015931642),
                Complex64::new(-0.051104213589136485, 0.0965411754614822),
            ),
            (
                true,
                Complex64::new(7.490676462467531, 6.071240075592268),
                Complex64::new(-0.10589698551054717, 0.10836715433769183),
            ),
        ] {
            let d = Design { vented, ..DEFAULT }.driver().unwrap();
            let (actual_z, actual_p) = d.response(DEFAULT.fs_hz);
            assert!((actual_z - z).norm() < 1e-12);
            assert!((actual_p - p).norm() < 1e-14);
            assert_eq!(
                d.response(0.),
                (Complex64::from(DEFAULT.re_ohm), Complex64::ZERO)
            );
        }
    }

    #[test]
    fn crossing_uses_nearest_dip_before_first_peak_and_log_hz() {
        let hz = [10., 20., 40., 80., 160., 320.];
        assert_eq!(bass_f3(&hz, &[0.; 6]), None);
        let db = [-10., -1., -6., 0., 0., 10.];
        assert!((bass_f3(&hz, &db).unwrap() - 40. * 2_f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn invalid_abi_request_clears_previous_result() {
        let compute =
            |vented, fs| abi::compute(vented, 20., 36., fs, 35., 0.35, 2.8, 6.4, 0.7, 133.);
        assert_eq!(abi::version(), 1);
        assert_eq!(compute(1, 55.), 1);
        assert_eq!(abi::length(), POINTS as i32);
        assert!(abi::f3().is_finite());
        for (vented, fs) in [(2, 55.), (0, f64::NAN), (1, 9.99), (0, f64::INFINITY)] {
            assert_eq!(compute(vented, fs), 0);
            assert_eq!(abi::length(), 0);
            assert!(abi::f3().is_nan());
            assert!(abi::hz().is_null() && abi::ohm().is_null() && abi::db().is_null());
        }
    }
}
