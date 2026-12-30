# Distributed GP Drone Racing

Can independent local Gaussian process (GP) flow fields generate one 3D lap when
each expert sees only a quarter of the circuit? This simulation trains ten local
experts on one computer and compares a generalized product of experts (gPoE)
with the same fusion followed by PTZ-CBF guidance.

## Reproduce

Run from the repository root with Python 3.11+ in a virtual environment.
These commands work in PowerShell and Bash. Matplotlib uses its headless Agg backend.

```sh
python -m pip install -r requirements.txt
python main.py
python main.py --all
python -m unittest -v
python main.py --plot-only
```

The first experiment runs seed 0. The second fits once for seeds 0, 1 and 2.
Each experiment replaces the training archive and metrics for that invocation.
Use only seed files listed in the latest metrics. The tests check the default
configuration and saved arrays. Plot-only reads the saved settings and arrays
without fitting or integrating.

- [Training trajectories and paired paths](figures/01_racing_trajectories.png)
- [Guided latent variance](figures/02_expert_variances.png)
- [Guided fusion weights](figures/03_expert_weights.png)

## What to edit

Change [config.py](config.py), then rerun the experiment.

| Experiment choice | Settings | Meaning |
|---|---|---|
| Sector assignments | `SECTORS`, `PREFERENCES` | Use each letter once. Preferred lateral and vertical offsets are in alphabetical order, in metres. |
| Training trajectories | `TRAJECTORIES`, `KNOTS`, `WAVE`, `SHARED_SD`, `KNOT_SD` | Count per expert, spline resolution and variation in metres. `PLOT_COUNT` affects only the display. |
| Course and obstacles | `RADII`, `ENDS`, `LIMITS`, `OBSTACLES`, `GATES`, `BAR`, `DEPTH` | Each solid uses phase, two offsets and three half-sizes. Keep gates in order with the start gate first at zero. |
| GP parameters | `ARD`, `SIGNAL`, `NOISE`, `JITTER`, `STATIONARY`, `STRENGTH` | Five kernel scales, signal and noise variances, numerical stabilization and kernel mode. |
| Random streams | `TRAIN_SEED`, `PLOT_SEED`, `SEEDS` | Demonstrations and FM pairs use separate child streams. Plot selection and inference are independent. Seed 0 is always included. |
| Safety margins | `BUFFER`, `GAMMA`, `DECAY` | Buffer in metres, barrier feedback and envelope decay. `TOL` is the residual failure threshold. |
| Resolution | `M`, `STEPS`, `GUIDANCE`, `VALIDATION` | Choose a control count divisible by the number of sectors. Keep the validation grid denser than guidance. |

## How to read the experiment

1. **Generate demonstrations.** In [flow.py](flow.py), every local trajectory
   has seven noisy knots and a shared 2D offset. Its own Hermite spline produces
   both 101 XYZ display points and five ordered midpoint targets. Obstacles play
   no part in training. Each expert contributes 100 trajectories, hence 500 rows.
   ABC, DE, FGH and IJ contribute 1,500, 1,000, 1,500 and 1,000 rows respectively.
   The 120 plotted curves come from actual trajectory IDs sampled without replacement.
2. **Fit local velocities.** Standardize the two offset coordinates in metres
   using only the pooled training targets. Each row moves a Gaussian source
   toward one standardized target. The five inputs are the two interpolated
   coordinates, sine and cosine of circuit phase, and generation time. The GP
   predicts a two-coordinate velocity at one phase and a shared scalar latent
   variance. It models individual local rows, with no joint five-waypoint output.
   ARD scales control kernel similarity after standardization. The Cholesky
   factor serves both output coordinates. Observation noise is excluded from
   latent variance, which is not calibrated flight error.
3. **Fuse at every RK4 evaluation.** In [main.py](main.py), both methods start
   with the same 20 × 2 standard Gaussian draw for a seed. Phase modulo one
   determines support. Only supported experts see a query. Within each control,
   normalize positive information gains, use equal coefficients if all gains
   vanish, then normalize coefficient divided by floored variance. These final
   weights sum to one. Missing predictions stay NaN and have zero precision.
   Guidance acts only after fusion and can change later queries and weights.
   The trapezoidal averages over 101 accepted states describe that evolving
   process. They cannot generally reconstruct the lap from separate expert paths.
4. **Reconstruct the curve.** [course.py](course.py) maps lateral and vertical
   offsets to a bank-free local frame on the closed reference. The physical lap
   goes from (10.4, 0, 3.2) to (9.6, 0, 2.9) m with zero endpoint offset slopes.
   Both points are fixed in the same gate. Pinning the finish is a project
   simplification. UniConFlow V-A4 Eq. 75 fixes the current initial state and
   Appendix C-B Eq. 150c penalizes terminal error. The 20 midpoint controls
   determine one C1 Hermite curve. Sector boundaries can have weight jumps.
   Neighboring controls still interact through interpolation and guidance even
   when a particular expert has zero direct influence on one velocity.
5. **Guide in physical coordinates.** [guidance.py](guidance.py) maps offsets
   through the Hermite basis and track frame. Velocities use the scale alone
   because the mean is constant. For each of 401 stations it checks all 14
   solids and four corridor faces, plus four opening faces at each crossing.
   The 0.15 m buffer expands solid semiaxes and shrinks corridor and opening
   half-sizes. For conditioning, guidance uses a smooth sixth root of
   `sum((q/H)^6) + 1e-12` minus the same root at the surface. The gradient
   and initial envelope use this same barrier.
6. **Project and check.** The fixed initial deficit decays as
   `r = r0 exp(-2t/(1-t))`, with zero value and derivative at one. At every
   substage, require `J v + 8(h+r) + r_dot >= 0`. SLSQP minimizes squared
   velocity change over a growing subset and rechecks every inequality.
   If projection fails, a bounded L-BFGS-B fallback penalizes all squared
   violations at 100 times the change cost, with another factor of 100 on
   opening violations. This lets a source beyond a bar move back toward the
   opening. The fallback caps each correction component at 25 m per unit FM
   time. Any residual above 1e-6 still fails guidance. A failed optimizer or
   an unusable violated gradient also fails the check.

## Observed results

Tested with Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0 and Matplotlib 3.10.8.
Both experiment modes and plot-only ran locally. All 15 unittest checks passed, including
re-evaluation of every saved target, analytic Jacobians against central
differences, a frame bypass and a collision between safe samples.

| Seed | Baseline geometry / min h | Guided geometry / min h | Guided clearance bound (m) | Guidance / unresolved of 400 | Worst residual | Mean / max correction | Max path change (m) |
|---|---|---|---:|---|---:|---|---:|
| 0 | Fail / −0.9881 | Pass / 1.8771 | 0.0616 | Pass / 0 | 1.50e−15 | 1.024 / 5.885 | 1.614 |
| 1 | Fail / −0.9534 | Pass / 1.6845 | 0.0573 | **Fail / 171** | 6.5541 | 2.734 / 11.166 | 0.789 |
| 2 | Fail / −0.5042 | Pass / 1.9129 | 0.0624 | **Fail / 35** | 0.8344 | 0.910 / 9.877 | 0.334 |

Correction is the Euclidean norm across 40 velocity components in metres per
unit FM time. Path change uses matching display phases. The three baselines
penetrated obstacles at phases 0.55, 0.715 and 0.25 respectively, with 162,
96 and 48 penetrating validation samples. All guided paths had zero detected
penetrations. All six paths were finite, crossed all openings forward, stayed
in the physical corridor and had zero measured endpoint errors. Offset slope
jumps were below 4e−14 m per phase. Within half a control interval of sector
edges, maximum adjacent-segment turn was below 0.40° and curvature below
1.58 per metre. No edge-region peak exceeded its lap's 99th percentile.

**Why guidance failed.** At t=0 an independent linear program minimized the
common nonnegative slack over unrestricted velocities. The optimum was zero
for seed 0, 0.47824 for seed 1 and 0.59762 for seed 2. Thus even unbounded
velocity corrections cannot satisfy all initial inequalities for seeds 1 and
2. Seed 1 starts above the upper bar at phase 0.85, where the bar and aperture
demand opposing motions. Seed 2 has conflicting constraints near the second
obstacle, mainly at phases 0.2525 and 0.255 with additional corridor bounds.
Failures persisted through FM times 0.425 and 0.085 respectively. The initial
LP diagnoses the first call only. The final geometry cannot certify those
intermediate projections.

Guided weights averaged over time and then equally over the five controls per
sector are shown in letter order. The maximum sum error across both methods
and all seeds was 2.23e−16 or less. All unsupported weights were exactly zero.

| Seed | A / B / C | D / E | F / G / H | I / J |
|---|---|---|---|---|
| 0 | .375 / .229 / .396 | .581 / .419 | .450 / .271 / .279 | .636 / .364 |
| 1 | .383 / .287 / .331 | .601 / .399 | .449 / .435 / .116 | .363 / .637 |
| 2 | .269 / .274 / .457 | .548 / .452 | .246 / .460 / .294 | .447 / .553 |

[checks.py](checks.py) validates 10,001 stations including gates, knots and
sector edges. The physical barrier `h = sum((q/H)^6) - 1` is dimensionless.
For `rho = norm(q/H, 6)`, the sampled lower bound on distance is
`max(0, (rho-1) min(H))` metres. The buffer does not guarantee 0.15 m
Euclidean clearance. Sampling cannot prove continuous safety. This is synthetic
point geometry. Neither circuit phase s nor flow time t measures physical time.
Thrust, acceleration, lap time, online updates and local recovery are outside scope.

## Evidence and migration

- [metrics.json](results/metrics.json) contains settings, paired checks,
  per-sector averages, initial LP diagnostics and failure times. Repeated FM
  times correspond to separate RK4 evaluations.
- `results/training.npz` contains normalization, trajectory and plotted IDs,
  knot phases, values, slopes, phase ranges, controls and XYZ curves.
- `results/seed_*.npz` contains the common source and method-prefixed states,
  physical paths, masks, posterior means, weights and variances, including
  (101, 20, 10) weight and variance histories. Guided solver arrays contain
  times, statuses, correction norms, residuals, worst rows and gradient flags.
  Solid indices start at zero in config order, followed by gate bars.
- Inspected [Weighted_GP_Flow_Matching, branch stage7/five-teacher-crossing](https://github.com/tony646/Weighted_GP_Flow_Matching/tree/3e03082944adf962f4695427004c68379334d1fb)
  at commit `3e03082944adf962f4695427004c68379334d1fb`. Adapted
  `gp_flow.py` kernel, Cholesky posterior and RK4 formulas, `dataset.py`
  normalization guard, `main.py` FM pairs, information gain and moving
  envelope, and `stage6.py` paired simulation logic. Rewrote the data
  generation, support-aware fusion, physical projection and route checks
  for this course after inspecting `generate_data.py` and `five_teachers.py`.
  No runtime dependency on Stage 7 remains.
