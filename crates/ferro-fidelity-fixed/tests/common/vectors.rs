// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! A minimal reader of the vector files `tests/vectors/*.toml` (ADR-0003; the schema itself is
//! validated by `tools/trace.py --check`), shared by the integration tests and, through `#[path]`,
//! the unit tests.

#![allow(
    dead_code,
    unreachable_pub,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::doc_markdown,
    clippy::needless_pass_by_value,
    clippy::indexing_slicing,
    clippy::too_many_lines,
    clippy::nonminimal_bool,
    clippy::manual_assert_eq,
    clippy::semicolon_if_nothing_returned,
    clippy::single_match_else,
    reason = "test helper: a missing or malformed vector is a test failure"
)]

#[allow(
    unused_extern_crates,
    reason = "needed where the file is a module of the no_std crate's unit tests"
)]
extern crate std;

use std::borrow::ToOwned;
use std::format;
use std::path::PathBuf;
use std::string::String;
use std::vec::Vec;

/// The workspace root.
pub fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The table of vector `id`, from whichever file of `tests/vectors/` has it.
pub fn vector(id: &str) -> toml::Table {
    let dir = root().join("tests/vectors");
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "toml"))
        .collect();
    files.sort();
    for path in files {
        let doc: toml::Table = toml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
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
    panic!("no vector {id} in tests/vectors");
}

fn number(x: &toml::Value) -> f64 {
    x.as_float()
        .or_else(|| {
            x.as_integer()
                .and_then(|i| i32::try_from(i).ok())
                .map(f64::from)
        })
        .unwrap_or_else(|| panic!("not a number: {x}"))
}

/// One vector's value and absolute tolerance.
#[derive(Debug)]
pub struct Bound {
    pub id: String,
    pub value: f64,
    pub abs: f64,
    pub unit: String,
}

impl Bound {
    /// Look up `id` in `tests/vectors/*.toml`.
    pub fn load(id: &str) -> Self {
        let v = vector(id);
        let tol = v["tolerance"].as_table().unwrap();
        Self {
            id: id.to_owned(),
            value: number(&v["value"]),
            abs: tol.get("abs").map_or(0.0, number),
            unit: v["unit"].as_str().unwrap().to_owned(),
        }
    }

    /// Assert that `measured` is within `value ± abs`.
    pub fn check(&self, measured: f64) {
        assert!(
            (measured - self.value).abs() <= self.abs,
            "{}: measured {measured} {}, expected {} within {}",
            self.id,
            self.unit,
            self.value,
            self.abs
        );
    }

    /// Assert that a count is the registered one (count rows: value 0, abs 0).
    pub fn check_count(&self, count: u64) {
        let ok = u32::try_from(count).is_ok_and(|c| (f64::from(c) - self.value).abs() <= self.abs);
        assert!(
            ok,
            "{}: {count} {}, expected {}",
            self.id, self.unit, self.value
        );
    }
}

/// `format!` re-export so that `#[path]` users without `std` in scope can build messages.
pub fn describe(id: &str, detail: &str) -> String {
    format!("{id}: {detail}")
}
