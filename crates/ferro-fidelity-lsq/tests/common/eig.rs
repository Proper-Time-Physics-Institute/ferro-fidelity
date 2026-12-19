// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The eigen problems of `tests/vectors/golden/lsq_eig.csv` (format `ferro-fidelity-golden-csv/1`;
//! quantities `A` (upper triangle, double words), `value` (i ascending), `vector` (i the
//! eigenvalue, j the component), `kappa_A0` and `norm2`, tools/vectors_gen/lsq_tables.py) and the
//! eigen runs shared by the behaviour and status tests (ROADMAP 7.6). Every problem of the table is
//! read, whatever its name, so that problems added to the table later are picked up.

use super::{input, root, vector};
use ferro_fidelity_lsq::{
    DoubleDouble, EigenOptions, EigenResult, EigenStatus, Real, symmetric_eigen,
};
use std::collections::BTreeMap;

/// An eigen problem of `lsq_eig.csv`.
pub struct EigProblem {
    /// The name with its precision suffix (`-F64`, `-DD` or `-BOTH`).
    pub name: String,
    pub precision: String,
    pub n: usize,
    /// Column-major `n × n`; the strict lower triangle is `None`.
    pub a: Vec<Option<(f64, f64)>>,
    /// The 45-digit reference eigenvalues, ascending.
    pub values: Vec<String>,
    /// The reference eigenvectors present in the table, by eigenvalue index (n components each).
    pub vectors: BTreeMap<usize, Vec<String>>,
    /// `kappa_A0`, `norm2`.
    pub scalars: BTreeMap<String, String>,
}

impl EigProblem {
    /// The name without its precision suffix.
    pub fn base(&self) -> String {
        self.name
            .strip_suffix(&format!("-{}", self.precision))
            .unwrap()
            .to_owned()
    }

    pub fn runs_in(&self, tag: &str) -> bool {
        self.precision == "BOTH" || self.precision == tag
    }

    /// `LSQ-<tag>-<base>`.
    pub fn run_id(&self, tag: &str) -> String {
        format!("LSQ-{tag}-{}", self.base())
    }

    /// The input matrix in backend `R`, its strict lower triangle NaN (neither read nor written).
    pub fn matrix<R: Real>(&self) -> Vec<R> {
        self.a
            .iter()
            .map(|v| v.map_or_else(|| R::from_f64(f64::NAN), input::<R>))
            .collect()
    }
}

/// Every problem of `lsq_eig.csv`, in table order.
pub fn eig_problems() -> Vec<EigProblem> {
    let path = root().join("tests/vectors/golden/lsq_eig.csv");
    let text = std::fs::read_to_string(&path).unwrap();
    let mut order: Vec<EigProblem> = Vec::new();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("# problem: ") {
            let parts: Vec<&str> = rest.split("; ").collect();
            let (n, n2) = parts[2].split_once(" x ").unwrap();
            assert_eq!(n, n2);
            let n: usize = n.parse().unwrap();
            order.push(EigProblem {
                name: parts[0].to_owned(),
                precision: parts[1].to_owned(),
                n,
                a: vec![None; n * n],
                values: vec![String::new(); n],
                vectors: BTreeMap::new(),
                scalars: BTreeMap::new(),
            });
        }
    }
    let mut lines = text.lines().filter(|l| !l.starts_with('#'));
    assert_eq!(
        lines.next().unwrap(),
        "problem,quantity,i,j,hi,lo,reference"
    );
    for line in lines {
        let f: Vec<&str> = line.split(',').collect();
        assert_eq!(f.len(), 7, "{line}");
        let p = order.iter_mut().find(|p| p.name == f[0]).unwrap();
        let n = p.n;
        match f[1] {
            "A" => {
                let (i, j): (usize, usize) = (f[2].parse().unwrap(), f[3].parse().unwrap());
                assert!(i <= j);
                p.a[i + j * n] = Some((super::parse_hex(f[4]), super::parse_hex(f[5])));
            }
            "value" => {
                let i: usize = f[2].parse().unwrap();
                f[6].clone_into(&mut p.values[i]);
            }
            "vector" => {
                let (i, j): (usize, usize) = (f[2].parse().unwrap(), f[3].parse().unwrap());
                let v = p.vectors.entry(i).or_insert_with(|| vec![String::new(); n]);
                f[6].clone_into(&mut v[j]);
            }
            q => {
                p.scalars.insert(q.to_owned(), f[6].to_owned());
            }
        }
    }
    for p in &order {
        for j in 0..p.n {
            for i in 0..=j {
                assert!(
                    p.a[i + j * p.n].is_some(),
                    "{}: A({i}, {j}) missing",
                    p.name
                );
            }
        }
        assert!(p.values.iter().all(|v| !v.is_empty()), "{}: values", p.name);
        for v in p.vectors.values() {
            assert!(v.iter().all(|c| !c.is_empty()), "{}: vector", p.name);
        }
        assert!(p.scalars.contains_key("norm2"), "{}: norm2", p.name);
    }
    order
}

/// The problem `name` (with its precision suffix).
pub fn eig_problem(name: &str) -> EigProblem {
    eig_problems()
        .into_iter()
        .find(|p| p.name == name)
        .unwrap_or_else(|| panic!("no eigen problem {name}"))
}

/// The status a `-STATUS` row requires ("the run must report status X").
pub fn expected_eigen_status(id: &str) -> EigenStatus {
    let q = vector(id)["quantity"].as_str().unwrap();
    let name = q
        .split("the run must report status ")
        .nth(1)
        .unwrap()
        .trim();
    match name {
        "Converged" => EigenStatus::Converged,
        "SweepLimit" => EigenStatus::SweepLimit,
        other => panic!("{id}: unexpected eigen status {other}"),
    }
}

/// One eigen run: the result, the values, the vectors and the matrix after the run.
pub struct EigRun<R> {
    pub res: EigenResult<R>,
    pub values: Vec<R>,
    pub vectors: Vec<R>,
    pub a: Vec<R>,
}

/// Run `symmetric_eigen` on a problem with eigenvectors requested and the default options (the
/// setting of every registered EIG row).
pub fn run<R: Real>(p: &EigProblem) -> EigRun<R> {
    let n = p.n;
    let mut a = p.matrix::<R>();
    let mut values = vec![R::ZERO; n];
    let mut vectors = vec![R::ZERO; n * n];
    let res = symmetric_eigen(
        &mut a,
        n,
        &mut values,
        Some(&mut vectors),
        &EigenOptions::default(),
    );
    EigRun {
        res,
        values,
        vectors,
        a,
    }
}

/// The status mismatches of every eigen run of the table (f64 and double-double), for
/// `LSQ-STATUS-MISMATCHES` (its EIG `-STATUS` rows).
pub fn eigen_status_mismatches() -> usize {
    let mut mismatches = 0;
    for p in eig_problems() {
        for tag in ["F64", "DD"] {
            if !p.runs_in(tag) {
                continue;
            }
            let expected = expected_eigen_status(&format!("{}-STATUS", p.run_id(tag)));
            let status = if tag == "F64" {
                run::<f64>(&p).res.status
            } else {
                run::<DoubleDouble>(&p).res.status
            };
            mismatches += usize::from(status != expected);
        }
    }
    mismatches
}

fn bits<R: Real>(x: R) -> (u64, u64) {
    let (h, l) = x.to_parts();
    (h.to_bits(), l.to_bits())
}

/// Bitwise equality of two slices (NaN payloads included).
pub fn same_bits<R: Real>(a: &[R], b: &[R]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(&x, &y)| bits(x) == bits(y))
}

/// The eigen mismatch of `LSQ-BEHAV-ZERO-DIMENSION-MISMATCHES` in backend `R`: `symmetric_eigen`
/// with `n = 0` reports `InvalidInput`.
pub fn zero_dimension_eig_mismatches<R: Real>() -> usize {
    let mut a: Vec<R> = Vec::new();
    let mut values: Vec<R> = Vec::new();
    let mut vectors: Vec<R> = Vec::new();
    let res = symmetric_eigen(
        &mut a,
        0,
        &mut values,
        Some(&mut vectors),
        &EigenOptions::default(),
    );
    usize::from(res.status != EigenStatus::InvalidInput)
}

/// The eigen mismatches of `LSQ-BEHAV-WRONG-LENGTH-MISMATCHES` in backend `R`, on EIG-N2:
/// `symmetric_eigen` with `a.len() = n² − 1` or `values.len() = n − 1` reports `InvalidInput`
/// (no panic) and leaves the slices untouched.
pub fn wrong_length_eig_mismatches<R: Real>() -> usize {
    let p = eig_problem("EIG-N2-BOTH");
    let n = p.n;
    let mut mismatches = 0;
    for short_a in [true, false] {
        let mut a = p.matrix::<R>();
        let mut values = vec![R::ZERO; n];
        if short_a {
            a.pop();
        } else {
            values.pop();
        }
        let mut vectors = vec![R::ZERO; n * n];
        let (a0, v0, w0) = (a.clone(), values.clone(), vectors.clone());
        let res = symmetric_eigen(
            &mut a,
            n,
            &mut values,
            Some(&mut vectors),
            &EigenOptions::default(),
        );
        mismatches += usize::from(
            res.status != EigenStatus::InvalidInput
                || !same_bits(&a, &a0)
                || !same_bits(&values, &v0)
                || !same_bits(&vectors, &w0),
        );
    }
    mismatches
}
