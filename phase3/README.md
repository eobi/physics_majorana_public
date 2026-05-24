# Phase 3 — Strain-tuned topological gap in PbTe-Pb Majorana wires

Reproducibility code for the preprint
**"Strain-tuned topological gap in PbTe-Pb hybrid Majorana nanowires:
a piezoelectric recipe map for the next generation of devices"**
(`preprint/preprint.pdf`).

## Scripts

| Script | Produces | Runtime |
|--------|----------|---------|
| [`strain_model.py`](strain_model.py) | strain-dependent PbTe constants (printed) | <1 s |
| [`strain_topo_gap.py`](strain_topo_gap.py) | `strain_topo_gap.png` — E_topo vs strain (central curve) | ~10 s |
| [`topo_gap_map.py`](topo_gap_map.py) | `topo_gap_map.png` — 2D recipe map E_topo(epsilon, mu) at fixed B | ~10 s |
| [`disorder_at_optimum.py`](disorder_at_optimum.py) | `disorder_at_optimum.png` — gap robustness vs disorder, optimum vs baseline | ~1 min |

## Key results

At fixed mu = 0 (Majorana sweet spot), Delta = 0.3 meV,
gamma_alpha = 50 meV·Å per percent strain:

| epsilon (%) | alpha (meV·Å) | E_topo (meV) | E_topo / Delta |
|------:|----------:|-------------:|-----------:|
| -1.0  |        50 |        0.068 |        23% |
|  0.0  |       100 |        0.127 |        42% |
| +1.0  |       150 |        0.181 |        60% |

The topological gap **nearly triples** across the ±1% strain window
and remains well below the Delta = 0.3 meV proximity-gap saturation
ceiling.

At fixed B_op = 0.7 meV, the gap-maximizing operating point is not
the textbook sweet spot mu = 0 but rather **epsilon = +0.95%,
mu = +0.40 meV** (E_topo = 0.200 meV, 1.66× the baseline value).
This recipe is the principal predictive contribution of the paper.

## Dependencies

```
numpy, scipy, matplotlib, kwant
```

## Reference

Builds on the Phase 2 baseline [`../phase2/`](../phase2/) and on:

- Bercioux & Lucignano, "Quantum transport in Rashba spin-orbit
  materials," *Rep. Prog. Phys.* **78**, 106001 (2015).
- Cao et al., *Phys. Rev. B* **105**, 085424 (2022).
- Wang et al., [arXiv:2502.07477](https://arxiv.org/abs/2502.07477) (2025).
