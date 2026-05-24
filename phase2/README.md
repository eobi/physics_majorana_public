# Phase 2 — Tunnel-spectroscopy ZBP and non-local conductance in 2D PbTe-Pb wires

Reproducibility code for the preprint
**"Tunnel-spectroscopy zero-bias peaks and non-local conductance in
two-dimensional PbTe-Pb hybrid nanowires"** (`preprint/preprint.pdf`).

## Scripts

| Script | Produces | Runtime |
|--------|----------|---------|
| [`pbte_params.py`](pbte_params.py) | PbTe single-L-valley constants (printed) | <1 s |
| [`pbte_2d_wire.py`](pbte_2d_wire.py) | `pbte_2d_wire.png` — 2D device spectrum vs. B + Majorana density | ~30 s |
| [`nonlocal_conductance.py`](nonlocal_conductance.py) | `nonlocal_conductance.png` — G_LL and G_LR vs. (V, B) | ~1 min |
| [`wang2025_reproduction.py`](wang2025_reproduction.py) | `wang2025_reproduction.png` — tunnel-barrier ZBP G(V, B) 2D map | ~70 s |

## DFT inputs

[`qe/`](qe/) contains the Quantum ESPRESSO inputs that produce the
bulk-PbTe band structure (Fig. 4 of the preprint), along with the
fully-relativistic pseudopotentials used.

## Dependencies

```
numpy, scipy, matplotlib, kwant
```

For the QE bulk-band calculation: Quantum ESPRESSO (>= 6.5).

## Reference

- Cao et al., "Numerical study of PbTe-Pb hybrid nanowires for
  engineering Majorana zero modes," *Phys. Rev. B* **105**, 085424 (2022).
- Microsoft Quantum, "InAs-Al hybrid devices passing the topological
  gap protocol," *Phys. Rev. B* **107**, 245423 (2023).
- Wang et al., "Robust zero modes in PbTe-Pb hybrid nanowires,"
  [arXiv:2502.07477](https://arxiv.org/abs/2502.07477) (2025).
