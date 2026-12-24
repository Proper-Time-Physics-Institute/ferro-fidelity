<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
# Statistical batteries for ferro-fidelity-rng (ROADMAP 9.3)

These batteries were run once on 2026-12-23. The results are **informational only**: they are not
a merge gate, and they are not part of the repository or CI (founder decision Q4, ADR-0016). No
battery code is vendored or committed. The batteries, the harness and the feeder were built in a
scratch directory outside the repository and deleted afterwards.

## What was run

| Run | Battery | Input | Key and counter | Statistics | Result |
|---|---|---|---|---|---|
| 1 | TestU01 BigCrush | raw stream words, each 64-bit word read as two 32-bit words, low half first (`unif01_CreateExternGenBits`) | `Key::new(0, 0)`, counter 0 | 160 | all passed |
| 2 | TestU01 BigCrush | `uniform::<f64>` on [0, 1), one stream word per value (`unif01_CreateExternGen01`) | `Key::from_seed(20261223, 0)`, counter 0 | 160 | all passed |
| — | PractRand | — | — | — | **not run**; replaced by an in-house battery (founder decision, below) |

TestU01 reports a test as failed when its p-value falls outside [0.001, 0.999]. Every p-value was
inside that range:

* Run 1: smallest 1.1·10⁻³ (`smultin_MultinomialOver`), then 2.8·10⁻³
  (`sknuth_CouponCollector`); largest 0.9985 (`sknuth_MaxOft`).
* Run 2: smallest 0.02 (`smarsa_MatrixRank`, `snpair_ClosePairs`); largest 0.9960
  (`snpair_ClosePairs`).

Over 160 statistics, values this close to the thresholds are expected. Wall time was 2 h 00 min for
run 1 and 2 h 36 min for run 2, the two running in parallel. TestU01 reports CPU time of 1 h 38 min
and 1 h 40 min.

## Software and build

* **TestU01 1.2.3** (P. L'Ecuyer and R. Simard): `TestU01.zip` from
  `http://simul.iro.umontreal.ca/testu01/TestU01.zip`, retrieved 2026-12-23, SHA-256
  `bc1d1dd2aea7ed3b3d28eaad2c8ee55913f11ce67aec8fe4f643c1c0d2ed1cac`. Its licence was checked
  again on 2026-12-23. The copyright page says TestU01 is under the Apache License 2.0 since
  2020-11-09, and that this notice replaces the file headers. Built with `./configure && make`
  (GCC 13.3.0, x86_64, Intel Core i9-13900).
* **Harness** `tu_stdin.c`: a 20-line C program that reads the stream from stdin and calls
  `bbattery_BigCrush`, SHA-256 `6f0a0822064f0f2be88f9ba394c7e2ad927e6ef9759feb3794660b063fff6176`.
  Its full text is in the appendix. Built with
  `gcc -O2 -I tu-inst/include tu_stdin.c -o tu_stdin -L tu-inst/lib -ltestu01 -lprobdist -lmylib -lm`.
* **Feeder** `rnggen`: a scratch binary crate (`main.rs`, SHA-256
  `2af16eaa810069cb8d6a0558edd21d0201afad594f761cc6c73c6c8b9543149e`, text in the appendix),
  built with `cargo build --release` (Rust 1.99.0, `opt-level = 3`) and depending on this crate
  by path. It was built from the 9.3 working tree before commit `5bedaef` was made. The crate's
  `src/` at build time is identical to `src/` at `5bedaef`: between the build and `5bedaef` the
  only changes were to `Cargo.toml` (the `f128` feature removed) and the removal of `build.rs`.
  The generator, keys, streams and `uniform::<f64>` it used are also unchanged at `13d8838`, the
  head merged as PR #104, whose fixes touched tests, docs and `Stream` equality only. The
  feeder writes little-endian 64-bit words: either `Stream::next_u64` or the bits of
  `uniform::<f64>`. Before the runs, its first block under key (0, 0) and counter 0 matched the
  Random123 known answer (row RNG-PHILOX4X64-R10-KAT-L41).
* **Commands** (in the scratch directory; `key 0 0` is `Key::new(0x0, 0x0)`, `seed s t` is
  `Key::from_seed(s, t)`, the counter is 0):
  * `rnggen raw64 key 0 0 | ./tu_stdin bits big philox4x64-10-raw32-key-0-0`
  * `rnggen f64 seed 20261223 0 | ./tu_stdin u01 big philox4x64-10-f64-from_seed-20261223-0`

## PractRand: not run

PractRand (C. Doty-Humphrey; public domain by its `license.txt`, rechecked 2026-12-23) was not
run.

* The official SourceForge download of 0.95 failed: the mirrors returned 403 and 404 errors.
* A build of a GitHub mirror (`tylov-fork/PractRand` at commit `8ffe325`) was not run either,
  because the session's permission policy refused it.

**Founder decision (2026-12-23):** PractRand will not be run. A statistical battery written
in-house replaces it, as a separate work item that starts with its own ADR. It is not part of
ROADMAP 9.3.

**The 9.3 result is therefore TestU01 BigCrush, 160 of 160 statistics passed on both streams.**

## Scope of the evidence

These batteries are empirical and single-seed. They check the stream and the f64 conversion
against known kinds of statistical defect. They prove nothing about the generator, and they do
not test double-double uniforms, integers or normals. The registered rows of
`tests/vectors/rng.toml` are the specification. The crate is **not cryptographic**.

## Appendix: harness and feeder sources

`tu_stdin.c` (SHA-256 `6f0a0822…6176`; written for this run, not part of the repository):

```c
/* Scratch TestU01 harness for the one-off battery runs (ROADMAP 9.3); not part of the repository. */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "unif01.h"
#include "bbattery.h"
static uint32_t buf32[1 << 16]; static size_t n32 = 0, i32 = 0;
static double bufd[1 << 15]; static size_t nd = 0, id = 0;
static unsigned int bits(void) { if (i32 == n32) { n32 = fread(buf32, 4, 1 << 16, stdin); i32 = 0; if (!n32) { fprintf(stderr, "eof\n"); _exit(3); } } return buf32[i32++]; }
static double u01(void) { if (id == nd) { nd = fread(bufd, 8, 1 << 15, stdin); id = 0; if (!nd) { fprintf(stderr, "eof\n"); _exit(3); } } return bufd[id++]; }
int main(int argc, char **argv) {
  unif01_Gen *g = strcmp(argv[1], "bits") == 0 ? unif01_CreateExternGenBits(argv[3], bits) : unif01_CreateExternGen01(argv[3], u01);
  if (strcmp(argv[2], "small") == 0) bbattery_SmallCrush(g);
  else if (strcmp(argv[2], "crush") == 0) bbattery_Crush(g);
  else bbattery_BigCrush(g);
  return 0;
}
```

The feeder's `main.rs` (SHA-256 `2af16eaa…149e`). Its `Cargo.toml` names the package `rnggen`,
uses edition 2024, depends on `ferro-fidelity-rng` by path, has an empty `[workspace]` and
`opt-level = 3`:

```rust
// Scratch generator for the one-off battery runs (ROADMAP 9.3); not part of the repository.
use ferro_fidelity_rng::{Key, Stream, uniform};
use std::io::Write;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mode = a[1].as_str(); // raw64 | f64
    let key = match a[2].as_str() {
        "seed" => Key::from_seed(a[3].parse().unwrap(), a[4].parse().unwrap()),
        _ => Key::new(u64::from_str_radix(&a[3], 16).unwrap(), u64::from_str_radix(&a[4], 16).unwrap()),
    };
    let mut s = Stream::new(key, [0; 4]);
    let out = std::io::stdout();
    let mut out = std::io::BufWriter::with_capacity(1 << 20, out.lock());
    let mut buf = vec![0u8; 1 << 16];
    loop {
        for c in buf.chunks_exact_mut(8) {
            let w = if mode == "f64" { uniform::<f64>(&mut s).to_bits() } else { s.next_u64() };
            let b = if mode == "f64" { f64::from_bits(w).to_le_bytes() } else { w.to_le_bytes() };
            c.copy_from_slice(&b);
        }
        if out.write_all(&buf).is_err() { return; }
    }
}
```
