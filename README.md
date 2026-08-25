# Collective motion with learned interactions

This project implements the ring, clumps, and mill examples from Kim, Lee, and Kim, *Commanding emergent behavior with neural networks* (2025). It follows the paper's self-propelled-particle equation, four-layer trajectory PINN, seven-parameter polynomial distancing force, and pattern-specific losses from supplemental Tables S1 and S3.

## Run released interactions

The default simulator uses the authors' released, trained interactions for a target radius of 4, 40 agents, Gaussian acceleration noise with standard deviation 1, and RK4 integration with a maximum step of 0.01.

```bash
conda run -n collective-motion python simulate.py ring
conda run -n collective-motion python simulate.py clumps
conda run -n collective-motion python simulate.py mill
```

Each command writes a final-state figure, compressed trajectory, and metrics JSON under `results/`. A single mill is also available:

```bash
conda run -n collective-motion python simulate.py mill --rotation single
```

Use a trained coefficient file instead of the released interaction:

```bash
conda run -n collective-motion python simulate.py ring \
  --coefficients results/ring_coefficients.json
```

## Train an interaction

Paper-scale defaults are 40 agents, 101 collocation times over `T=5`, 200 Adam epochs, then up to 1,000 L-BFGS epochs and 100 random retries. The paper reports 3-8 hours per pattern on a GPU.

```bash
conda run -n collective-motion python train.py ring
conda run -n collective-motion python train.py clumps --clump-width 2
conda run -n collective-motion python train.py mill --rotation double
```

For a fast pipeline check without expecting convergence:

```bash
conda run -n collective-motion python train.py ring \
  --agents 3 --duration 0.2 --dt 0.1 \
  --adam-epochs 1 --lbfgs-epochs 0 --retries 1
```

Training writes a PyTorch checkpoint and a portable coefficient JSON. `converged` uses the stopping conditions from the authors' notebooks: angular loss below 0.1 and ODE residual below 0.1 (0.4 for mill).

## Model

For agent `i`, the implementation integrates

```text
dv_i/dt = v_i/tau * (v0/|v_i| - 1) + sum_{j != i} F_ij + eta_i
```

with reciprocal distancing force

```text
F_ij = f(r_ij) e_rij
f(r) = a1*r^n1 + a2*r^n2 + a3*r^n3 + a4
```

Ring and clumps target normalized absolute angular momentum. A double mill uses absolute angular momentum; a single mill uses signed angular momentum. Clumps additionally target radial spread, while mills target mean pair distance.

## Checks

```bash
conda run -n collective-motion python -m unittest discover -s tests -v
```

Reference code: <https://github.com/dongjokim03/Collective_motions_training>

Paper DOI: <https://doi.org/10.1016/j.xcrp.2025.102857>
