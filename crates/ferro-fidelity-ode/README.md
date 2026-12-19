<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# ferro-fidelity-ode

Generic ODE solvers over the `Real` trait, in `f64` and double-double (layer L2 of
ferro-fidelity; [ADR-0012](../../docs/adr/0012-generic-ode-solvers.md)). Not published yet
(pre-0.1).

**Contents** (ROADMAP sub-step 10.3): DOPRI5 and DOP853 for `y′ = f(t, y)` with the scaled RMS
error norm and the step-size controller of ADR-0012 (in f64 for every backend), HNW I's starting
step, the last step landing on `t_end` exactly, a fixed-step mode, and the result, termination,
option, tolerance, observer and workspace types (API-009). The coefficients are the committed
table `crates/ferro-fidelity-ode/tables/ode_tableaus.csv` as double words. Dense output, events, the
variational augmentation and checkpoints follow in ROADMAP 10.4, the digest set in 10.5.

```rust
use ferro_fidelity_ode::{Method, NoObserver, Options, RhsStatus, Termination, Tolerance, from_fn, integrate, workspace_len};

let mut sys = from_fn(1, |_t: f64, y: &[f64], dy: &mut [f64]| { dy[0] = -y[0]; RhsStatus::Ok });
let mut y = [1.0];
let opts = Options::new(Method::Dopri5, Tolerance::scalar(1e-10, 1e-10));
let mut ws = vec![0.0; workspace_len(Method::Dopri5, 1)];
let r = integrate(&mut sys, 0.0, &mut y, 1.0, &opts, &mut ws, &mut NoObserver);
assert_eq!(r.termination, Termination::Reached);
```

`no_std` without `alloc`, features `std` (default) and `libm` as `ferro-fidelity-real`; builds for
wasm32 (DEP-015).
