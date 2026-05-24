# physics_majorana_public

Public reproducibility repository for two preprints on PbTe-Pb hybrid
Majorana nanowires by Obi Ebuka David (University of Dayton).

| Preprint | Folder | Topic |
|---|---|---|
| Paper 1 | [`phase2/`](phase2/) | Tunnel-spectroscopy zero-bias peaks and non-local conductance in two-dimensional PbTe-Pb hybrid nanowires |
| Paper 2 | [`phase3/`](phase3/) | Strain-tuned topological gap in PbTe-Pb hybrid Majorana nanowires: a piezoelectric recipe map for the next generation of devices |

Each folder contains the Python source for every numerical result and
figure in the corresponding preprint, plus the LaTeX source and a
compiled PDF.

## Quick start

```sh
# Set up an environment (Python 3.10+)
python -m venv majorana
source majorana/bin/activate
pip install numpy scipy matplotlib kwant
```

Then reproduce a single figure:

```sh
cd phase2
python nonlocal_conductance.py   # reproduces Fig. 2 of the Phase 2 preprint
```

Each script is self-contained, takes ~1 min on a laptop unless noted in
its docstring, and writes its output figure to the same folder.

## Repository structure

```
phase2/
  pbte_params.py              PbTe single-L-valley constants
  pbte_2d_wire.py             2D Kwant device, Majorana density maps
  nonlocal_conductance.py     G_LL, G_LR, the TGP observable
  wang2025_reproduction.py    Tunnel-barrier ZBP G(V, B) map
  qe/                         Quantum ESPRESSO bulk PbTe DFT inputs
  preprint/                   LaTeX source + compiled PDF

phase3/
  strain_model.py             Strain-dependent PbTe constants
  strain_topo_gap.py          E_topo vs strain (central result)
  topo_gap_map.py             2D recipe map E_topo(eps, mu)
  disorder_at_optimum.py      Disorder robustness of the optimum
  preprint/                   LaTeX source + compiled PDF
```

## Citing

If you use this code or build on the results, please cite the
corresponding preprint. BibTeX entries will be added once the papers
are formally archived.

## License

MIT — see [`LICENSE`](LICENSE). Use freely; an acknowledgement or
citation is appreciated.

## Contact

Obi Ebuka David — davidobi023@gmail.com
