//! Rule 4 at Lappi's own boundary: `qd_train::run_control` is ojas-train's run control (re-exported,
//! card ft-d066187f), and a registered run must still name its wall-clock cap. Only a run that says
//! quick gets the quick cap. `python/tests/test_wall_clock_cap_required.py` pins the Python twin to
//! the same value and refusal.

use qd_train::run_control::{QUICK_CAP_S, RunControlError, WallClockCap};

#[test]
fn a_run_with_no_cap_that_is_not_quick_is_refused() {
    let err = WallClockCap::resolve(None, false).unwrap_err();
    let RunControlError::Invalid(message) = err else {
        panic!("expected a refusal, got {err:?}");
    };
    assert!(
        message.contains("must name its wall-clock cap"),
        "{message:?}"
    );
}

#[test]
fn quick_gets_the_quick_cap_and_a_named_cap_needs_no_quick() {
    assert_eq!(QUICK_CAP_S, 1_800.0);
    assert_eq!(
        WallClockCap::resolve(None, true).unwrap().cap_s(),
        QUICK_CAP_S
    );
    assert_eq!(
        WallClockCap::resolve(Some(32_400.0), false).unwrap().cap_s(),
        32_400.0
    );
    for bad in [0.0, -1.0, f64::NAN] {
        assert!(WallClockCap::resolve(Some(bad), false).is_err(), "{bad}");
    }
}
