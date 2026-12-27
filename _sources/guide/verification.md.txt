# Verification report

This page compares OTAF with reference values it did not produce: published
results for the same mechanism (literature), the results of the thesis the library
was written for, and stored results of earlier versions of the code. Every number
in the tables below comes from `scripts/verification/run_verification.py`. The
script uses the scipy solver only (no surrogate, no GPU) and takes about ten
minutes on a laptop. The raw results are in `docs/guide/verification_results.json`.

## How to read the tables

- **Pf** is the probability of failure of assembly, estimated by Monte Carlo as
  the fraction of samples whose optimal slack is negative (`s < 0`). The 95 %
  interval of OTAF's estimate is the Wilson score interval.
- **z** is the difference to the reference in standard errors: the binomial
  error of an estimate of the reference value with OTAF's sample size, plus the
  published Monte Carlo error of the reference when there is one (Dumas). As a
  rule of thumb, |z| < 2 is agreement and |z| > 3 is a discrepancy.
- **Settings** are given for every case: random seed, sample size, number of
  sides of the polygon that replaces each circular clearance
  (`circle_resolution`, Nd in Dumas' notation) and linearization strategy
  (inscribed, mean or circumscribed polygon, see {doc}`theory`).
- The 2D models (model1, model2) have plane contacts only and no linearization.

## 1. Literature: Dumas (2014)

`model3` re-implements the mechanism of Appendix C of Dumas' PhD thesis
(*appui plan et deux goupilles*: a cover on a base, located by two pins), with
his parametrization by measured points and his three parameter sets (table C.2:
diameter standard deviations 0.06, 0.03 and 0.02 mm). Dumas estimated the
assembly failure probability by Monte Carlo for each set, number of sides Nd
and linearization strategy (tables C.3, 3.3 and C.4). OTAF is run on the same
model with its own samples.

What agrees:

- **Parameter set 1** (Pf ≈ 6 %): with 20 000 samples OTAF gives 5.95 %
  [5.6 %, 6.3 %] against 6.11 % (Dumas, 30 000 samples, ±0.54 %); z = −0.5.
- **Effect of the polygon.** All set-1 rows with 4000 samples use the same sample,
  so their ratio to the Nd = 60 row cancels most of the sampling noise and
  isolates the effect of the linearization. OTAF reproduces Dumas' ratios to
  within 3 % (for example 1.356 against 1.368 for the inscribed square, 0.887
  against 0.885 for the circumscribed one). It also reproduces the ordering
  inscribed > mean > circumscribed and the convergence at large Nd.
- The ordering holds sample by sample, not only on average. When the hole is
  larger than the pin, a larger polygon can only enlarge the feasible set; when
  the pin is larger, every polygon fails. So the inscribed polygon is
  conservative for assembly, as Dumas observed
  (`test_model3_polygon_strategies_give_nested_failures`).

What does not agree, or is not checked:

- **Parameter set 2** (Dumas: Pf = 7.96 × 10⁻⁴): the 20 000 samples of the table
  give only 6 failures. A separate run with 10⁶ samples (November 2026,
  `scripts/reference_checks/dumas_model3_pf.py`) gives
  5.50 × 10⁻⁴ ± 0.46 × 10⁻⁴, about 30 % below the published value. The
  difference is larger than the Monte Carlo error and is not explained. It shows
  in the tail, so a detail of the model (for example a lever arm in the
  measured-point mapping) is a more likely cause than the solver.
- **Parameter set 3** (Dumas: Pf ≈ 4 × 10⁻⁵): the same separate run gives
  2.1 × 10⁻⁵ ± 0.9 × 10⁻⁵, also lower.

## 2. Thesis results

The thesis bounds the probability of failure over a credal set of standard
deviations (`scripts/Summary_*.md`). Those values were computed with a neural
surrogate of the slack and a generalized lambda distribution (GLD) fitted to
its output (`scripts/imprecise_bounds_analysis.py`, `scripts/analyze_results.py`).
Here the variance allocation of each bound is recovered from the optimization
results (`OptimizationResults_*.csv`), with the same filtering as
`analyze_results.py`; the recovered allocation reproduces the summary value to
four digits. The true model is then solved at that allocation with the scipy
solver and seed 0. A difference therefore combines the error of the surrogate,
the error of the GLD tail fit and OTAF's Monte Carlo error. Bounds below
Pf = 10⁻³ cannot be checked with a few thousand samples and are listed as not
rerun.

The thesis values are those of the final surrogates (November 2026). The larger
direct runs quoted below were made at that time with `scripts/reference_checks/`;
they are not repeated by `run_verification.py`.

- **Example 1 (model1, 4 DOF)**: both bounds agree. The slack has a closed form,
  equal to OTAF's on every sample
  (`test_model1_slack_is_half_the_analytical_clearance`), so 10⁶ samples are
  cheap: 3.16 × 10⁻³ against 3.20 × 10⁻³ and 6.41 × 10⁻³ against 6.44 × 10⁻³
  (|z| < 1).
- **Example 2 (model2, 16 DOF)**: the upper bound agrees at its allocation
  (9.5 × 10⁻⁴ against 1.09 × 10⁻³, z = −0.6). **The lower bound does not**: the
  search by direct computation (`ex2_exact_bounds.py`, 2 × 10⁶ independent
  samples) gives bounds of 3.1 × 10⁻⁴ and 1.28 × 10⁻³, against 1.6 × 10⁻⁴ and
  1.09 × 10⁻³ with the surrogate and the GLD fit.
- **Example 3 (model3, 26 of 30 DOF)**: all four bounds agree (full and reduced
  runs, |z| < 1).
- **Example 4 (model4, 50 DOF)**: the upper bound, 1.14 × 10⁻², agrees to 6 %
  with 5 × 10⁶ direct samples at the same allocation (1.20 × 10⁻²,
  `ex4_bound_points_direct.py`); the 4000 samples of the table are too few to
  settle it (z = −2.0). **The upper bound of the reduced run is too low**:
  2.2 × 10⁻⁴, against 5.0 × 10⁻⁴ with 5 × 10⁶ direct samples. The lower bounds
  are 0 in the summaries; direct sampling finds 1 failure (full) and none
  (reduced) in 5 × 10⁶ samples.

The remaining differences are at probabilities near or below 10⁻³, where the
surrogate and the tail of the GLD fit are least accurate. They concern that
estimate, not the constraint model or the solver.

## 3. Regression baselines

`scripts/baselines/` stores the slack of every sample of 15 reference cases
(models 1–4 and `model4_auto`, with their thesis dispersion multipliers and
several face heights of model2), computed by earlier versions of the code. The
current code is compared with the latest stored baseline sample by sample.
Every case is reproduced exactly: no sample changes class and the slack does not
move beyond rounding (max |Δs| < 10⁻¹⁶). The numerical changes between versions are listed in
`CHANGELOG.md` and in the notes of each baseline.

## Tables

```{include} _verification_tables.md
```

## Tests behind this report

`tests/test_verification.py` keeps this page honest without rerunning the full
study:

- the tables above are regenerated from the saved results and must match the
  page;
- the reference values in the results are those of Dumas' tables and of
  `scripts/Summary_*.md`;
- every baseline case is reported as reproduced exactly, and the model1
  closed-form counts follow from the saved allocations;
- cheap reruns (marked `slow`): model3 against Dumas' set 1 with 2000 samples,
  the nesting of the three polygons, the upper thesis bounds of model3 and
  model4 with 1000 samples, and the first 200 samples of four baseline cases.

Rerun everything, for example after a change of the numerics:

```bash
python scripts/verification/run_verification.py              # all groups
python scripts/verification/run_verification.py --only dumas # one group
python scripts/verification/run_verification.py --render-only
```
