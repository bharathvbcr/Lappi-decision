//! Rule 4 at Lappi's own boundary: `qd_train::run_control` is ojas-train's run control (re-exported,
//! card ft-d066187f), and a registered run must still name its wall-clock cap. Only a run that says
//! quick gets the quick cap. `python/tests/test_wall_clock_cap_required.py` pins the Python twin to
//! the same value and refusal.

use std::cell::Cell;

use qd_train::run_control::{Clock, QUICK_CAP_S, RunClock, RunControlError, WallClockCap};

/// A clock the test moves by hand, so a cap expires in microseconds of real time (no real wait).
struct Manual(Cell<f64>);

impl Clock for Manual {
    fn now_s(&self) -> f64 {
        self.0.get()
    }
}

/// A cap is enforced, not just configured: it is not expired before the cap, is expired at it and
/// after it, and a clock that steps back is refused. That a run past its cap stops, with
/// `Termination::WallClockCap`, is `tests/trainer_loop.rs::the_cap_stops_the_loop_between_groups_only`
/// (same injected-clock technique, through `qd_train::trainer::train`).
#[test]
fn a_cap_expires_at_the_cap_on_an_injected_clock_and_refuses_a_backwards_clock() {
    let cap = WallClockCap::resolve(Some(100.0), false).unwrap();
    assert!(!cap.expired(99.999));
    assert!(cap.expired(100.0));
    assert!(cap.expired(100.5));

    let clock = Manual(Cell::new(1_000.0));
    let mut run = RunClock::start(&clock, cap).unwrap();
    assert!(!run.expired().unwrap());
    clock.0.set(1_099.0);
    assert!(!run.expired().unwrap());
    clock.0.set(1_100.0);
    assert!(run.expired().unwrap());
    clock.0.set(1_050.0);
    assert!(matches!(
        run.expired(),
        Err(RunControlError::ClockBackwards { .. })
    ));
}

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
        WallClockCap::resolve(Some(32_400.0), false)
            .unwrap()
            .cap_s(),
        32_400.0
    );
    for bad in [0.0, -1.0, f64::NAN] {
        assert!(WallClockCap::resolve(Some(bad), false).is_err(), "{bad}");
    }
}
