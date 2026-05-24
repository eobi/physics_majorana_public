# DFT bulk band structure of PbTe

Quantum ESPRESSO calculation of the PbTe rocksalt band structure with
fully-relativistic pseudopotentials (spin-orbit coupling on), aimed at
confirming the L-valley structure that makes PbTe a clean Majorana
host. The conduction- and valence-band extrema both sit at the L point
of the FCC Brillouin zone, with strongly anisotropic effective mass
(longitudinal m_L ~ 0.31 m_e, transverse m_T ~ 0.024 m_e). The small
transverse mass is exactly what enables the large topological gap seen
in [`../pbte_2d_wire.py`](../pbte_2d_wire.py) under modest magnetic
fields.

## Files

| File | What it does |
|------|--------------|
| `pseudo/Pb.rel-pbe-dn-kjpaw_psl.1.0.0.UPF` | Pb fully-relativistic PAW PBE pseudopotential (5d¹⁰ 6s² 6p² in valence). |
| `pseudo/Te.rel-pbe-n-rrkjus_psl.1.0.0.UPF` | Te fully-relativistic ultrasoft PBE pseudopotential (5s² 5p⁴ in valence). |
| [`scf.in`](scf.in) | SCF: `ibrav=2` (FCC), `a = 6.46 Å`, 12×12×12 k-mesh, `ecutwfc=50`, `ecutrho=400`, SOC on. |
| [`bands.in`](bands.in) | Band-structure: L → Γ → X → W → L, 40 points/segment, `nbnd=32`. |
| [`bands_post.in`](bands_post.in) | `bands.x` input — parses `pw.x` eigenvalues into `PbTe.bands.gnu`. |
| [`plot_bands.py`](plot_bands.py) | Reads `PbTe.bands.gnu`, identifies the L-point gap, plots `PbTe_bands.png`. |
| `PbTe_bands.png` | Final band-structure figure (Fig. 4 of the preprint). |

QE scratch directory (`out/`), run logs (`scf.out`, `bands.out`,
`bands_post.out`), and intermediate band-data files (`PbTe.bands*`) are
not tracked — re-generate them by running the workflow below.

## Running

The DFT calculation requires Quantum ESPRESSO (>= 6.5). Plotting needs
only `numpy` + `matplotlib`.

```sh
pw.x    -in scf.in        > scf.out         # ~5-15 min (SOC + PAW)
pw.x    -in bands.in      > bands.out       # ~10-30 min (along the path)
bands.x -in bands_post.in > bands_post.out  # < 1 min

python plot_bands.py                         # writes PbTe_bands.png
```

## Pseudopotentials

Fully-relativistic PSlibrary pseudopotentials from the official
Quantum ESPRESSO source. To re-fetch:

```sh
mkdir -p pseudo && cd pseudo
curl -LO https://pseudopotentials.quantum-espresso.org/upf_files/Pb.rel-pbe-dn-kjpaw_psl.1.0.0.UPF
curl -LO https://pseudopotentials.quantum-espresso.org/upf_files/Te.rel-pbe-n-rrkjus_psl.1.0.0.UPF
```

PSlibrary is reliable for SOC-enabled DFT of heavy elements like Pb;
the official cutoffs (50/400 Ry) give converged band-structure energies
to ~10 meV. Pseudo Dojo ONCV-FR pseudopotentials are an alternative
(more transferable, faster) but require different cutoffs.

## Notes on PbTe physics

- **Bandgap underestimate.** DFT-PBE typically underestimates the PbTe
  bandgap (experimental ~0.19 eV at 4 K); reported values around
  ~0.05-0.10 eV are normal. Hybrid functionals (HSE) or GW corrections
  recover the experimental value but are far more expensive.
- **Band inversion.** Without SOC, PbTe-PBE has a *negative* gap at L
  (the bands are inverted). SOC restores the positive gap and the
  correct orbital character. This is why `lspinorb=.true.` is
  non-negotiable here.
- **Four inequivalent L valleys.** The FCC BZ has 8 L points; inversion
  symmetry pairs them, leaving 4 inequivalent valleys. Each contributes
  to the low-energy conduction-band physics; for a (111)-oriented thin
  film, the valley aligned with confinement is split from the other
  three. The single-valley effective-mass model used in
  [`../pbte_params.py`](../pbte_params.py) is the in-plane projection
  of this aligned valley.
