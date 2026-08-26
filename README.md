# Collective motion with learned interactions

This is a small, research-oriented reproduction of the ring, clumps, and mill
examples in Kim, Lee, and Kim, *Commanding emergent behavior with neural
networks* (2025). It uses a physics-informed neural network (PINN) to learn a
seven-number radial interaction law, then tests that learned law in a fresh,
independent NumPy/RK4 particle simulation.

The important separation is deliberate:

- Training uses a neural network as a differentiable temporary trajectory.
- The learned physical result is only the four force coefficients and three
  force powers in a saved checkpoint.
- Simulation requires that selected checkpoint. It never substitutes
  manuscript values, configuration defaults, or a hidden "reference force."

The project supports rings, clumps, double mills, and single mills. It does
not implement flocking or a velocity-alignment force.

Paper DOI: <https://doi.org/10.1016/j.xcrp.2025.102857>. The authors' reference
implementation is at <https://github.com/dongjokim03/Collective_motions_training>.

## Start here

Create an environment with Python 3.10+ and install NumPy, PyTorch, and
Matplotlib. On a fresh Conda installation, this is a minimal starting point;
use the current platform-specific PyTorch installer instructions if it chooses
a different command for your accelerator.

```bash
conda create -n collective-motion python=3.12 numpy matplotlib
conda activate collective-motion
python -m pip install torch
python -c "import numpy, torch, matplotlib; print(torch.__version__)"
python -c "import torch; print({'mps_built': torch.backends.mps.is_built(), 'mps_available': torch.backends.mps.is_available()})"
python -m unittest discover -s tests -v
```

For a complete, intentionally tiny CPU pipeline run:

```bash
python train.py ring \
  --agents 3 --duration 0.2 --dt 0.1 \
  --adam-epochs 1 --lbfgs-epochs 0 --retries 1 \
  --device cpu --output-dir results/smoke

python simulation.py --weights results/smoke/ring/ring_n3_r4.npz \
  --agents 5 --duration 1 --dt 0.01 --sample-every 5 --noise 0 \
  --output-dir results/smoke
```

The first command creates learned weights. The second starts new agents from a
seeded random state, solves the ODE with those exact weights, and writes a PNG,
compressed trajectory, metrics JSON, and an MP4 (or GIF fallback). A smoke run
only checks wiring; it is not evidence that a collective pattern converged.

Default artifact names encode the physical setup, including when values are
their defaults: `ring_n40_r4`, `mill_single_n40_r4`, and
`clump_n40_r4_e2`. Here `n` is agent count, `r` target radius, and `e` clump
radial width. This naming applies to both training outputs and independent
simulation outputs; only seeds and timestamps stay in checkpoint metadata.

## What flows through the project

```text
fixed target configuration              random seed + training settings
configs/{ring,clumps,mill}.py                         |
             |                                        v
             +--> train.py --> TrajectoryPINN + PolynomialInteraction
                                      |       autograd time derivatives
                                      v
                    pattern + ODE + target losses (model/loss.py)
                                      |
                                      v
                    learned [a1..a4], [n1..n3] + run metadata
                                      |
                                      v
                              RUN.npz  <---- selected explicitly
                                      |
                                      v
simulation.py --> NumPy force + RK4 --> PNG / trajectory.npz / JSON / MP4|GIF
```

There are two different trajectories in this diagram:

1. **PINN trajectory**: `TrajectoryPINN(t)` is a PyTorch function used only
   while training. PyTorch differentiates it twice with respect to time so the
   loss can penalize violation of the equation of motion. It is saved in the
   optional `.pt` analysis checkpoint, but it is not used to make the final
   physical animation.
2. **Learned force**: `PolynomialInteraction` holds the seven optimized
   numbers `a1..a4, n1..n3`. These are the scientific output used by a new
   simulation.
3. **Independent simulation**: `simulation.py` loads the seven numbers from
   the `--weights` file, samples new initial positions and velocities, and
   integrates the ODE in NumPy. This is the meaningful generalization check.

## Repository map and dependency direction

```text
configs/
  base.py            Immutable fixed targets, loss weights, and fixed physics
  ring.py             Ring target
  clumps.py           Clump target
  mill.py             Single- and double-mill targets
  __init__.py         Pattern lookup; rotation is accepted only for mill
model/
  network.py          Temporary time -> agent-position PINN and autograd derivatives
  interaction.py      Learnable polynomial f(r), vectorized pair forces
  loss.py             ODE residual and pattern-ground-truth losses
  dynamics.py         Independent NumPy RHS, RK4, seeded initial state, metrics
  checkpoints.py      Validated portable weights and optional full checkpoints
  runtime.py          Device/dtype probe, seeding, MPS/CPU/CUDA selection
  visualization.py    Terminal-safe static plot and MP4/GIF animation export
train.py              Training CLI; writes .npz, optional .pt, and report JSON
simulation.py         Checkpoint-required independent-simulation CLI
simulate.py           Compatibility wrapper forwarding to simulation.py
tests/test_core.py    Physics, reproducibility, checkpoint, and CLI regression tests
```

Dependency direction is `configs -> model -> train.py/simulation.py`. The
configuration package has no learned force coefficients. `simulation.py`
depends on a selected checkpoint and the NumPy dynamics module; it does not
depend on the PINN.

### File-by-file execution architecture

| File | Reads/depends on | Provides to | Main responsibility |
| --- | --- | --- | --- |
| `configs/base.py` | Python dataclasses | all configs, loss, train, simulation | Immutable target/physics definitions and safe target overrides. |
| `configs/ring.py`, `clumps.py`, `mill.py` | `configs.base` | `configs.__init__` | The supported pattern-specific target constants and loss weights. |
| `configs/__init__.py` | the three pattern modules | `train.py`, `simulation.py` | Validates a pattern name and returns its immutable configuration. |
| `model/network.py` | PyTorch | `model/loss.py`, `train.py` | The temporary time-to-position neural network and first/second time derivatives. |
| `model/interaction.py` | NumPy, PyTorch | loss, dynamics, checkpoints | The seven learned force values and vectorized `f(r)` evaluation. |
| `model/loss.py` | config, network, interaction, dynamics | `train.py` | ODE residual plus collective-target losses as differentiable tensors. |
| `model/dynamics.py` | NumPy, interaction | `simulation.py`, tests | Fresh random state, NumPy RHS, RK4, and output metrics. |
| `model/runtime.py` | Python/NumPy/PyTorch | `train.py` | RNG seeding, dtype mapping, device capability probe, synchronization. |
| `model/checkpoints.py` | config, interaction, NumPy/PyTorch | train, simulation, tests | Validate/read/write simulation-ready `.npz` and optional `.pt`. |
| `model/visualization.py` | Matplotlib, trajectory | `simulation.py` | Headless summary PNG and MP4/GIF animation. |
| `train.py` | config and all training model modules | `.npz`, `.pt`, report JSON | Orchestrates optimization and exports one explicit learned run. |
| `simulation.py` | selected checkpoint, config labels, NumPy dynamics, visualization | plots/data/metrics/video | Independently integrates exactly the selected force law. |
| `simulate.py` | `simulation.py` | older shell scripts | Compatibility forwarding only; it cannot restore a force fallback. |
| `tests/test_core.py` | public APIs and subprocess CLIs | developers/CI | Fast regression proof for force, checkpoints, reproducibility, and output. |

`train.py`, in order: (1) parses and validates arguments, (2) probes
device/dtype, (3) builds the time grid, PINN, and interaction parameters,
(4) runs Adam, (5) optionally moves the three training tensors once and runs
L-BFGS, (6) selects the best seeded retry, and (7) writes checkpoints/reports.
The L-BFGS closure is separate because PyTorch may call it multiple times while
testing candidate quasi-Newton steps.

`simulation.py`, in order: (1) parses/validates its checkpoint-required CLI,
(2) validates and loads the selected file, (3) derives only checkpoint-backed
physics and target context, (4) initializes a seeded fresh state, (5) solves
with RK4, (6) computes metrics, and (7) saves static/data/JSON/video artifacts.
It never creates `TrajectoryPINN`.

## Physics and notation

For agent position `x_i(t) in R^2` and velocity `v_i(t)`, the independent
solver implements

```text
dx_i/dt = v_i
dv_i/dt = [v_i/tau0] * [v0/||v_i|| - 1]
          + sum(j != i) f(r_ij) * (x_i - x_j)/r_ij
          + eta_i.
```

Here `r_ij = ||x_i - x_j||`, `v0` is the preferred speed, and `tau0` is the
speed-relaxation time. The first acceleration term points along an agent's
current velocity: agents slower than `v0` speed up and faster ones slow down.
The simulator clamps a zero speed to `1e-6` only to avoid division by zero.

The trained radial magnitude is

```text
f(r) = a1*r**n1 + a2*r**n2 + a3*r**n3 + a4.
```

`a1..a4` and `n1..n3` are `torch.nn.Parameter` tensors during training. Calling
`loss.backward()` computes their gradients; Adam and L-BFGS update them. After
training, they are ordinary floating-point arrays in the selected checkpoint.
The force direction `(x_i - x_j)/r_ij` makes a positive `f(r)` repulsive and a
negative `f(r)` attractive. `model/interaction.py` computes all `N x N` pairs
with broadcasting instead of Python nested loops, masks the diagonal, and
sums the forces for each receiver.

The paper's more general model also contains a velocity-alignment term often
written `g(r) e_v`. This repository implements `f(r)` only and treats
`g(r) = 0` for its supported ring, clumps, and mill scope. Flocking and an
independently learned alignment law are **not implemented**. Likewise, this
implementation has no physical long-range force cutoff: learned `f(r)` is
evaluated for every non-self pair. The `1e-6` distance clamp is numerical
protection near a collision, not a physical cutoff or a new paper parameter.

`eta_i` is an additive Gaussian acceleration sample. For reproducible fixed-
step RK4, one draw is held constant across the four RK4 sub-stages of each
step. This is the released-code approximation, not a claim to be a general
stochastic-calculus integrator. Use `--noise 0` for a deterministic ODE given
the same learned file, integration settings, and seed.

Relevant code pointers:

- self-propulsion: `model/dynamics.py:self_propulsion_numpy` and
  `self_propulsion_torch`;
- learned `f(r)` and safe pairwise geometry: `model/interaction.py`;
- RK4 stages and noise convention: `model/dynamics.py:simulate_rk4`;
- the ODE residual and target losses: `model/loss.py:compute_pattern_loss`.

For a saved frame, the code centers positions on the swarm center of mass and
computes the following diagnostics in `model/dynamics.py:collective_metrics`:

```text
polarization = ||sum_i v_i|| / sum_i ||v_i||
signed angular momentum = sum_i ((x_i-x_cm) cross v_i) / sum_i ||x_i-x_cm|| ||v_i||
absolute angular momentum = sum_i |(x_i-x_cm) cross v_i| / sum_i ||x_i-x_cm|| ||v_i||.
```

The first is the usual velocity-alignment/order parameter; it is reported but
is not a training target in this focused repository. The signed and absolute
forms distinguish single and double mills. A flock would normally combine high
polarization with a nonzero `g(r) e_v` alignment interaction, but flock target
losses, `g` coefficients/exponents, and `g` cutoffs are intentionally absent.
The PINN ground-truth *initial-condition* term is the squared error between
initial predicted speed and `v0`; it prevents an otherwise unconstrained
trajectory from beginning at an arbitrary speed.

### PyTorch concepts used here

A `torch.Tensor` is a multidimensional numerical array that can live on CPU,
CUDA, or Apple MPS. During training, `time` is a `(Nt, 1)` tensor with
`requires_grad=True`; operations that turn it into predicted positions form a
computational graph. `torch.autograd.grad` differentiates through that graph
to get velocity and acceleration, and `total_loss.backward()` differentiates
the final scalar loss with respect to every registered `nn.Parameter`.

Adam and L-BFGS are optimizers: `zero_grad()` clears gradients accumulated from
the prior backward pass, then `step()` updates parameters. L-BFGS needs a
*closure* because its line search evaluates several candidate parameter values;
the closure must zero gradients, rebuild the loss, call `backward()`, and return
the graph-connected scalar each time. `detach()` stops gradient tracking,
`cpu()` copies a possible accelerator tensor to host memory, `numpy()` converts
a CPU tensor to a NumPy array, and `item()` turns a one-value tensor into a
Python number for logging. The code uses `state_dict()` to collect named model
parameters for the optional full checkpoint. See `model/network.py`,
`model/interaction.py`, and `train.py` docstrings beside the actual calls.

## Training objective and supported patterns

At collocation times, the PINN predicts positions with shape `(Nt, N, 2)`:
`Nt` times, `N` agents, two coordinates. `trajectory_derivatives` calls
PyTorch `autograd.grad` to produce velocity and acceleration of the same
shape. `create_graph=True` is crucial: it leaves the first derivative in the
autograd graph so the second derivative and gradients of the eventual loss can
be computed.

The common ODE loss is the mean squared residual of the equation above. The
ground-truth losses then impose the intended collective pattern. Their exact
weights live in `configs/*.py`, are combined in `model/loss.py`, and are not
measurements loaded from a data file.

| Pattern | Ground-truth conditions beyond ODE residual | Rotation target |
| --- | --- | --- |
| Ring | initial preferred speed; mean radius `R`; absolute normalized angular momentum | `1` |
| Clumps | initial speed; center near origin; mean radius; radial RMS spread `epsilon/sqrt(12)` | absolute normalized angular momentum `1` |
| Double mill | initial speed; center; radius; mean pair distance `1.45 R` | absolute normalized angular momentum `1` |
| Single mill | same mill geometry | signed normalized angular momentum `1` |

For a double mill, clockwise and counter-clockwise agents can cancel signed
angular momentum while the absolute value remains high. A single mill asks for
one sign. The package supplies Figure/Table-inspired target defaults such as
`R=4`; `--radius` and `--clump-width` change geometric targets for a training
run. Fixed target values, simulation physics values (`v0`, `tau0`, noise), and
learned force values are intentionally distinct categories:

- **Configuration**: target geometry, loss weights, default fixed physics;
- **Checkpoint**: the learned force plus the exact fixed values and context
  used for that run;
- **Paper/reference material**: cited explanatory provenance only, never an
  implicit source of simulated learned coefficients.

## Train an interaction

The normal invocation is:

```bash
python train.py ring
python train.py clumps --clump-width 2
python train.py mill --rotation double
python train.py mill --rotation single
```

`--rotation` is mill-only. Ring and clump use `PatternConfig`, which has no
`rotation` field; only `MillPatternConfig` exposes the `single`/`double` mode.

The default is `--device auto --dtype float32`. It probes CUDA, then Apple MPS,
then CPU using the higher-order-autograd and L-BFGS operations this PINN needs;
it does not select an accelerator merely because it exists. The paper-scale
defaults are 40 agents, 101 collocation times over `T=5`, 200 Adam epochs,
then up to 1,000 outer L-BFGS epochs and 100 retry initializations. They may
take hours. Inspect `Converged: ...` and the loss terms; no command guarantees
scientific convergence.

### `train.py` arguments

Every option is also available through `python train.py --help`; there are no
short flags. In this table, `N` and `K` mean integer, `R`, `EPSILON`, `T`,
`DT`, `LR`, and `X` mean float, `S` means integer seed, `PATH` means filesystem
path, and `NAME` means a safe string. Each row states its allowed range or
enumeration where one exists.

| Argument | Default | Meaning |
| --- | --- | --- |
| `pattern` | required | `ring`, `clump`/`clumps`, or `mill`. |
| `--rotation {double,single}` | mill default: `double` | Mill angular target; rejected for ring/clumps. |
| `--agents N` | `40` | Agents represented by the temporary PINN. Must be at least 2. |
| `--radius R` | pattern target | Positive target mean radius. |
| `--clump-width EPSILON` | pattern target | Positive clump radial interval; only applied to clumps. |
| `--duration T` | `5.0` | PINN time interval; must be an integral multiple of `--dt`. |
| `--dt DT` | `0.05` | Collocation spacing, producing `T/DT + 1` time rows. |
| `--adam-epochs K` | `200` | Maximum first-order Adam epochs per retry; `0` skips Adam. |
| `--lbfgs-epochs K` | `1000` | Maximum outer L-BFGS calls per retry; `0` skips it. |
| `--lbfgs-max-iter K` | `20` | Line-search evaluations allowed inside each L-BFGS call. |
| `--learning-rate LR` | `0.001` | Positive Adam learning rate. |
| `--retries K` | `100` | Seeded random initializations to try. The lowest final loss is saved. |
| `--patience K` | `21` | Stable-loss history window; at least 2. |
| `--tolerance X` | `0.0001` | Stable-loss stopping threshold. |
| `--seed S` | `7` | Base seed; retry `i` uses `S+i`. |
| `--device {auto,cpu,mps,cuda}` | `auto` | Adam backend. `auto` capability-probes CUDA, MPS, then CPU. |
| `--lbfgs-device {same,auto,cpu,mps,cuda}` | `same` | L-BFGS backend. `same` avoids a transfer; `cpu` is useful for comparison. |
| `--dtype {float32,float64}` | `float32` | Tensor precision. MPS rejects float64; CPU/CUDA can use it. |
| `--log-every K` | `25` | Print every K epochs; `0` silences epoch lines. |
| `--output-dir PATH` | `results` | Output root; artifacts go in `ring`, `clump`, or `mill` subfolder. |
| `--run-name NAME` | pattern/geometry stem | Optional custom safe stem; defaults encode pattern, mode, N, radius, and clump width without seed/timestamp. |
| `--save-full-checkpoint` / `--no-save-full-checkpoint` | save | Write or omit optional `.pt` PINN state alongside required portable `.npz`. |
| `--benchmark` | off | Time one genuine Adam and one L-BFGS step per usable device, then exit. |
| `--benchmark-agents N` | `8` | Small agent count used only by `--benchmark`. |
| `--benchmark-repeats K` | `2` | Timing repeats per usable backend. |

## Simulate learned weights

`--weights` is required. This is intentional and a missing, malformed, or
incomplete file stops with an actionable error. Use the `.npz` printed by
training whenever possible:

```bash
python simulation.py --weights results/ring/ring_n40_r4.npz
```

The default terminal-safe path writes a static summary, compressed trajectory,
metrics JSON, and a video. It tries MP4 with FFmpeg. If FFmpeg is absent but
Pillow is installed, it writes the same basename as a GIF and prints why. Use
`--no-animation` for quick numerical checks only. Both the final PNG and every
animation frame color counter-clockwise agents orange and clockwise agents blue;
colors are recalculated from instantaneous signed angular momentum. The summary
PNG is a 2-by-2 panel: initial state, final state, collective metrics, and the
selected checkpoint's learned radial force curve `f(r)`.

```bash
python simulation.py --weights results/mill/mill_double_n40_r4.npz \
  --agents 80 --duration 200 --dt 0.01 --sample-every 10 \
  --fps 20 --animation-stride 4 --trail-length 30 --show-velocity \
  --output-dir results
```

`--pattern` and `--rotation` are optional validation labels. They must match
the checkpoint; they cannot overwrite its saved training context. A simulator
run with a different `--agents`, duration, random seed, or noise is valid as a
generalization experiment, but is not a bitwise reproduction of training.

### `simulation.py` arguments

Run `python simulation.py --help` for the current parser help; there are no
short flags. `N`, `K`, `FPS`, and `DPI` are integers; `T`, `DT`, `SIGMA`, `IN`
are floats; `S` is an integer seed; `PATH` is a filesystem path; and `NAME` is
a safe string. Each row gives its allowed range where applicable.

| Argument | Default | Meaning |
| --- | --- | --- |
| `--weights PATH` | required | Selected learned `.npz` (recommended), current `.pt`, or explicitly selected legacy `.json`. No fallback exists. |
| `--pattern NAME` | checkpoint | Optional matching pattern validation label. |
| `--rotation {double,single}` | mill checkpoint | Optional matching mill-rotation validation label; rejected for ring/clumps. |
| `--agents N` | saved training N | New RK4 population size; at least 2. |
| `--duration T` | `200` | Positive independent integration end time. |
| `--dt DT` | `0.01` | Positive fixed RK4 step; `T/DT` must be integral. |
| `--sample-every K` | `10` | Save every K integration steps; affects output storage, not the solution. |
| `--noise SIGMA` | checkpoint value | Nonnegative acceleration-noise override; use `0` for deterministic ODE. |
| `--seed S` | `101` | NumPy seed for the initial state and per-step noise. |
| `--output-dir PATH` | `results` | Output root; artifacts go in `ring`, `clump`, or `mill` subfolder. |
| `--run-name NAME` | pattern/geometry stem | Optional custom safe basename; default records pattern, mill mode, N, radius, and clump width but no seed/timestamp. |
| `--figure-path PATH` | derived PNG | Optional static summary PNG path. |
| `--video-path PATH` | derived `.mp4` | Optional `.mp4` or `.gif`; default MP4 may fall back to GIF. |
| `--animation` / `--no-animation` | animation | Export or skip video; static plot/data/metrics remain. |
| `--fps K` | `20` | Positive output video frames per second. |
| `--animation-stride K` | `4` | Use every K saved frames in video; does not alter integration. |
| `--trail-length K` | `30` | Number of displayed prior animation frames; `0` hides trails. |
| `--show-velocity` / `--no-show-velocity` | show | Draw or omit velocity vectors in the video. |
| `--figure-width IN` | `7` | Plot/video width in inches. |
| `--figure-height IN` | `7` | Plot/video height in inches. |
| `--dpi DPI` | `144` | Positive raster rendering resolution. |
| `--show` | off | Open the static summary after saving it; omit on a remote terminal. |

Default artifacts use `ring_n<N>_r<R>`, `mill_<mode>_n<N>_r<R>`, or
`clump_n<N>_r<R>_e<E>` as their shared stem. For example, training writes
`results/ring/ring_n40_r4.npz` and simulation writes
`results/ring/ring_n40_r4.mp4` plus `_summary.png`, `_trajectory.npz`, and
`_metrics.json`. `<N>` is the actual training or simulation agent count;
changing `--agents`, `--radius`, or clump width produces distinct default
files.

## Checkpoint design

`train.py` always writes a portable `.npz` weight file. It optionally writes a
larger `.pt` file containing the temporary PINN `state_dict` for analysis or
continued work. Simulation can read either, but `.npz` is preferred because it
uses NumPy arrays and JSON metadata with `allow_pickle=False`.

The `.npz` format currently has `format_version = 2` and all of these required
keys:

| Required key | Shape / stored dtype | Meaning and units |
| --- | --- | --- |
| `format_version` | scalar `int64` | Schema version; required to select compatible loader rules. |
| `coefficients` | `(4,) float64` | Learned `[a1, a2, a3, a4]`; force/acceleration units depend on their paired powers. |
| `powers` | `(3,) float64` | Learned dimensionless `[n1, n2, n3]` exponents. |
| `pattern` | scalar Unicode | Supported collective target identity. |
| `rotation` | scalar Unicode, mill only | Mill mode (`single`/`double`); absent for ring/clump. Version 1 files with non-mill `double` are read compatibly and normalized away. |
| `target_radius`, `radial_width` | scalar `float64` | Model length units; geometric training/simulation context. |
| `reference_speed` | scalar `float64` | Model length/time units (`v0`). |
| `relaxation_time` | scalar `float64` | Model time units (`tau0`). |
| `noise_std` | scalar `float64` | Model acceleration units of RK4's Gaussian noise. |
| `training_agent_count` | scalar `int64` | PINN agent count; simulation default when `--agents` is omitted. |
| `dtype` | scalar Unicode | Training tensor dtype label: `float32` or `float64`. |
| `seed` | scalar `int64` | Training base RNG seed. |
| `created_at_utc`, `run_id` | scalar Unicode | Run time and human-safe identity. |
| `metadata_json` | scalar Unicode JSON | Hyperparameters, final losses, convergence, and versions. |

The loader validates vector shapes, finite values, valid pattern/rotation,
positive physical values, and every required key before simulation allocates a
trajectory. Missing learned coefficients or powers are hard errors; no paper
parameter is substituted. Legacy project JSON is read only when explicitly
selected and emits a warning because it lacks full context. A `.pt` checkpoint
should be treated as trusted local input; the portable `.npz` is safer for
sharing.

To inspect a portable run without executing it:

```bash
python - <<'PY'
import numpy as np
with np.load("results/ring/ring_n40_r4.npz", allow_pickle=False) as run:
    print(run.files)
    print(run["coefficients"], run["powers"])
PY
```

## Reproducibility

Training `--seed` seeds Python's `random`, NumPy, PyTorch CPU, CUDA if present,
and MPS if present. Each retry uses the base seed plus its retry index.
Simulation `--seed` uses an independent NumPy generator for both fresh initial
conditions and the per-step noise sequence.

For a useful repeatable experiment, record all of the following:

```text
checkpoint bytes/hash, train and simulation commands, seeds,
PyTorch/NumPy/Matplotlib versions, device, dtype, macOS/GPU driver version.
```

CPU and NumPy runs with the same environment are expected to repeat exactly.
MPS may have backend-level nondeterminism across PyTorch or macOS releases, so
the same seed is best-effort rather than a universal bitwise guarantee. Noise
also changes the physical trajectory by design; use `--noise 0` when comparing
integrator/device behavior.

## Apple M3 Pro, devices, dtype, and performance

On an Apple M3 Pro, start with:

```bash
python train.py ring --benchmark --dtype float32
python train.py ring --device auto --dtype float32
```

`auto` is the sensible default: it tests the actual higher-order autograd and
L-BFGS closure, then selects CUDA, MPS, or CPU in that order. If the small MPS
probe passes but a full run later fails, `--device auto` retries that run on CPU
and prints the reason. Requesting `--device mps` explicitly does not silently
fall back: it reports a configuration/runtime error so an experiment cannot
quietly change backend.

`float32` is default because Apple MPS does not support float64 tensors. Use
`--dtype float64 --device cpu` (or CUDA where available) if numerical studies
need it; the runtime rejects MPS float64 with a clear message. `--lbfgs-device
same` avoids a model transfer. For a measured MPS-Adam/CPU-L-BFGS comparison,
choose `--lbfgs-device cpu` and use `--benchmark` on the actual machine.

The hot training path is already vectorized: pairwise geometry is built once
as `(Nt, N, N, 2)`, both force and distance loss reuse it, and no tensors move
to CPU inside Adam/L-BFGS closures. The derivative implementation intentionally
loops over the `2N` scalar output components. For this scalar-time PINN, local
benchmarks showed batched-Jacobian alternatives used more memory and were
slower on CPU; change it only after rebenchmarking the target device. The
independent simulator uses vectorized `(N, N, 2)` NumPy pair forces at each RK4
stage. More agents or a smaller `dt` increase compute roughly quadratically in
agent count.

## Tests and verification

```bash
python -m unittest discover -s tests -v
python train.py --help
python simulation.py --help
```

The tests cover NumPy/PyTorch force agreement, reciprocal-force sum,
reproducible initialization and short integration, differentiable PINN loss,
portable checkpoint round-trip, missing-field failure without fallback,
required `--weights`, and a small CLI output run. The smoke workflow at the
top exercises train -> `.npz` -> independent simulation. A full video run is
the same command without `--no-animation`.

## Troubleshooting

| Symptom | Meaning and next action |
| --- | --- |
| `--weights is required` | Select the `.npz` printed by training; simulation intentionally has no default force. |
| Missing checkpoint field / malformed vector | The file cannot safely define a learned interaction. Re-run training or choose a complete `.npz`. |
| `duration must be an integer multiple of dt` | Pick compatible decimal values, for example `1` and `0.01`. |
| `MPS does not support float64 tensors` | Use `--dtype float32` on MPS or `--device cpu --dtype float64`. |
| MPS probe/runtime failure | Run `--benchmark`; use CPU explicitly for the scientific run and record that choice. |
| No MP4 writer | Install FFmpeg. Pillow fallback writes a GIF when available; `--no-animation` skips only video. |
| Simulation becomes non-finite | Inspect learned coefficients, reduce `--dt`, try `--noise 0`, and confirm the training loss/convergence. |
| Pattern did not emerge | A successful process exit is not validation. Increase training budget/retries, examine loss terms and independent metrics, and compare multiple seeds. |

## Scientific limits

This code is a focused educational research scaffold, not a complete swarm
modeling framework. It does not implement flocking/alignment `g(r)`, a physical
interaction cutoff, model selection across force families, uncertainty
estimation, adaptive or stochastic SDE integration, or a proof that the PINN
found a global optimum. Results should be reported with checkpoint identity,
training/simulation settings, device/dtype, seeds, loss terms, and independent
trajectory diagnostics.
