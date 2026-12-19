<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# ferro-fidelity-oracle

The high-precision oracle (layer L3 tooling of ferro-fidelity;
[ADR-0014](../../docs/adr/0014-high-precision-oracle.md)). Not published yet (pre-0.1).

It measures a computed result against an exact value: binary64 results in ulps (`ulps_binade`,
the default, over the exact value's binade with an unbounded exponent; `ulps_spacing`, over the
IEEE spacing), double-double results in u² = 2⁻¹⁰⁶ (`rel_u2`), and fixed-point results in LSBs
of their format (`lsb_error`, exact; `lsb_error_f64`, rounded toward +∞). Every measure and every
edge case is defined in ADR-0014 and NUM-037. Sweeps return reports and assert nothing.

The reference arithmetic is astro-float (MIT, pinned `=0.9.6`), cross-checked against exact
rational arithmetic on 320-bit integers (NUM-038); that integer reference is a deliberate copy of
ferro-fidelity-fixed's test reference (ADR-0014, D1).
