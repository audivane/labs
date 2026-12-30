//! Synchronous C/Wasm boundary. Pointers are read-only and valid on the
//! calling thread until the next compute call or the thread exits.

use super::{Design, POINTS, Plot};
use std::cell::RefCell;

thread_local! {
    static LAST: RefCell<Option<Plot>> = const { RefCell::new(None) };
}

#[unsafe(no_mangle)]
pub extern "C" fn version() -> i32 {
    1
}

#[unsafe(no_mangle)]
pub extern "C" fn compute(
    vented: i32,
    volume_l: f64,
    tuning_hz: f64,
    fs_hz: f64,
    vas_l: f64,
    qes: f64,
    qms: f64,
    re_ohm: f64,
    le_mh: f64,
    sd_cm2: f64,
) -> i32 {
    let design = Design {
        vented: vented == 1,
        volume_l,
        tuning_hz,
        fs_hz,
        vas_l,
        qes,
        qms,
        re_ohm,
        le_mh,
        sd_cm2,
    };
    let result = match vented {
        0 | 1 => design.analyze().ok(),
        _ => None,
    };
    let success = result.is_some();
    LAST.set(result);
    success.into()
}

#[unsafe(no_mangle)]
pub extern "C" fn length() -> i32 {
    LAST.with_borrow(|p| if p.is_some() { POINTS as i32 } else { 0 })
}

#[unsafe(no_mangle)]
pub extern "C" fn hz() -> *const f64 {
    LAST.with_borrow(|p| p.as_ref().map_or(std::ptr::null(), |v| v.hz.as_ptr()))
}

#[unsafe(no_mangle)]
pub extern "C" fn db() -> *const f64 {
    LAST.with_borrow(|p| p.as_ref().map_or(std::ptr::null(), |v| v.db.as_ptr()))
}

#[unsafe(no_mangle)]
pub extern "C" fn ohm() -> *const f64 {
    LAST.with_borrow(|p| p.as_ref().map_or(std::ptr::null(), |v| v.ohm.as_ptr()))
}

#[unsafe(no_mangle)]
pub extern "C" fn f3() -> f64 {
    LAST.with_borrow(|p| p.as_ref().and_then(|v| v.f3_hz).unwrap_or(f64::NAN))
}
