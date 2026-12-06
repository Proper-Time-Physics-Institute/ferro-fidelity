// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Minimal reader of the vector files `tests/vectors/real-backends.toml`,
//! `tests/vectors/elementary-functions.toml` and `tests/vectors/reproducibility-digest.toml` for
//! this crate's tests.
//!
//! This L0 crate does not depend on a vector-harness crate. This reader applies the ADR-0003
//! rule — a measured value `x` passes when `|x − value| ≤ max(abs, rel·|value|)` — always to the
//! committed file (there is no directory override), and the full schema is still validated by
//! `tools/trace.py --check`.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    unreachable_pub,
    dead_code,
    reason = "test helper: a missing or malformed vector is a test failure; each test binary uses \
              a subset of the helpers"
)]

/// One vector's value, tolerance and unit.
pub struct Bound {
    pub id: String,
    pub value: f64,
    pub abs: f64,
    pub rel: f64,
    pub unit: String,
}

impl Bound {
    /// Look up `id` in the vector files [`FILES`].
    pub fn load(id: &str) -> Self {
        let v = vector(id);
        let num = |x: &toml::Value| {
            x.as_float().or_else(|| {
                x.as_integer()
                    .and_then(|i| i32::try_from(i).ok())
                    .map(f64::from)
            })
        };
        let tol = v["tolerance"].as_table().unwrap();
        Self {
            id: id.to_owned(),
            value: num(&v["value"]).unwrap(),
            abs: tol.get("abs").and_then(num).unwrap_or(0.0),
            rel: tol.get("rel").and_then(num).unwrap_or(0.0),
            unit: v["unit"].as_str().unwrap().to_owned(),
        }
    }

    /// The allowed absolute deviation, `max(abs, rel·|value|)`.
    pub fn allowed(&self) -> f64 {
        self.abs.max(self.rel * self.value.abs())
    }

    /// Assert that `measured` is within the tolerance.
    pub fn check(&self, measured: f64) {
        let ok = (measured - self.value).abs() <= self.allowed();
        assert!(
            ok,
            "{}: measured {measured} {}, expected {} within {}",
            self.id,
            self.unit,
            self.value,
            self.allowed()
        );
    }
}

/// The vector files this crate's tests read, relative to the workspace root.
const FILES: [&str; 3] = [
    "tests/vectors/real-backends.toml",
    "tests/vectors/elementary-functions.toml",
    "tests/vectors/reproducibility-digest.toml",
];

/// The table of vector `id`, from the first of [`FILES`] that has it.
pub fn vector(id: &str) -> toml::Table {
    for file in FILES {
        let path = format!("{}/../../{file}", env!("CARGO_MANIFEST_DIR"));
        let text = std::fs::read_to_string(&path).unwrap();
        let doc: toml::Table = toml::from_str(&text).unwrap();
        let found = doc["vector"]
            .as_array()
            .unwrap()
            .iter()
            .find(|v| v["id"].as_str() == Some(id))
            .and_then(toml::Value::as_table);
        if let Some(v) = found {
            return v.clone();
        }
    }
    panic!("no vector {id} in {FILES:?}");
}
