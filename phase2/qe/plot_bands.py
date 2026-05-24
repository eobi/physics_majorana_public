#!/usr/bin/env python3
"""Plot the PbTe DFT band structure produced by bands.x.

Reads PbTe.bands.gnu (bands.x output, one (k, E) pair per line, blocks
separated by blank lines -- one block per band).  Tags the high-symmetry
points (L, Gamma, X, W, L), shifts energies so the valence-band maximum
sits at zero, and reports the L-point gap and bandgap location.

PbTe's conduction- and valence-band extrema both lie at the L point of
the FCC Brillouin zone: it is a direct-gap semiconductor at L with
g ~ 0.19 eV at low temperature.  The L-valley dispersion is strongly
anisotropic (longitudinal m_L ~ 0.31 m_e, transverse m_T ~ 0.024 m_e),
and the small in-plane mass is exactly what makes PbTe a clean Majorana
host: Rashba SOC at the proximitized surface yields a large topological
gap with only modest magnetic fields.

Run inside the 'majorana' (or any) conda env: python plot_bands.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# High-symmetry path used in bands.in
PATH_LABELS = ["L", r"$\Gamma$", "X", "W", "L"]
SEGMENTS = 4
POINTS_PER_SEG = 40


def read_bands_gnu(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Parse a bands.x .gnu file into (k_axis, bands_matrix).

    The file has one (k, E) per line, blocks separated by blank lines
    -- each block is a single band running over all k points.
    """
    k_per_band: list[list[float]] = []
    e_per_band: list[list[float]] = []
    k_curr: list[float] = []
    e_curr: list[float] = []
    with path.open() as f:
        for line in f:
            s = line.strip()
            if not s:
                if k_curr:
                    k_per_band.append(k_curr)
                    e_per_band.append(e_curr)
                    k_curr, e_curr = [], []
                continue
            k_str, e_str = s.split()
            k_curr.append(float(k_str))
            e_curr.append(float(e_str))
        if k_curr:
            k_per_band.append(k_curr)
            e_per_band.append(e_curr)
    k_axis = np.array(k_per_band[0])
    bands = np.array([np.array(b) for b in e_per_band])
    return k_axis, bands


def read_fermi_from_scf(path: Path) -> float | None:
    """Return the Fermi energy (eV) parsed from a pw.x scf output, or None."""
    if not path.exists():
        return None
    with path.open() as f:
        for line in f:
            if "the Fermi energy is" in line or "Fermi energy is" in line:
                toks = line.split()
                for k, t in enumerate(toks):
                    if t.startswith("Fermi") and k + 4 <= len(toks):
                        # format: "the Fermi energy is X.XXXX ev"
                        try:
                            return float(toks[toks.index("is") + 1])
                        except (ValueError, IndexError):
                            continue
            if "highest occupied" in line:
                # format: "highest occupied level (ev): X.XXXX"
                toks = line.split()
                try:
                    return float(toks[-1])
                except ValueError:
                    continue
    return None


def find_hsp_positions(k_axis: np.ndarray, segments: int,
                       pts_per_seg: int) -> list[float]:
    """k-axis values at each high-symmetry point.

    bands.x uses a uniform 1-based interior indexing -- segment k uses
    indices [k*pts_per_seg, (k+1)*pts_per_seg], shared endpoints.
    """
    positions = [k_axis[0]]
    for s in range(segments):
        idx = min((s + 1) * pts_per_seg, len(k_axis) - 1)
        positions.append(k_axis[idx])
    return positions


def main() -> None:
    here = Path(__file__).resolve().parent
    gnu = here / "PbTe.bands.gnu"
    if not gnu.exists():
        sys.exit(f"Expected {gnu} not found.  Did you run bands.x?")

    k_axis, bands = read_bands_gnu(gnu)
    n_bands = bands.shape[0]
    print(f"Loaded {n_bands} bands on {len(k_axis)} k-points")

    # Valence-band edge: with PbTe (20 valence electrons under SOC),
    # 20 bands are occupied.  The valence top sits at the L point.
    n_occ = 20
    e_vbm = bands[:n_occ, :].max()
    e_cbm = bands[n_occ:, :].min()
    bands -= e_vbm                                    # set VBM = 0
    e_cbm -= e_vbm
    print(f"Band gap (CBM - VBM) = {e_cbm:.4f} eV  "
          "(DFT-PBE underestimates the experimental ~0.19 eV)")

    # Locate gap extrema in k-space
    k_vbm_idx = np.unravel_index(bands[:n_occ].argmax(), bands[:n_occ].shape)[1]
    k_cbm_idx = np.unravel_index((bands[n_occ:] - e_cbm).argmin(),
                                  bands[n_occ:].shape)[1]
    hsp_pos = find_hsp_positions(k_axis, SEGMENTS, POINTS_PER_SEG)

    def nearest_label(k_pos: float) -> str:
        dists = [abs(k_pos - p) for p in hsp_pos]
        return PATH_LABELS[int(np.argmin(dists))]

    print(f"  VBM at k = {k_axis[k_vbm_idx]:.4f}  (nearest HSP: "
          f"{nearest_label(k_axis[k_vbm_idx])})")
    print(f"  CBM at k = {k_axis[k_cbm_idx]:.4f}  (nearest HSP: "
          f"{nearest_label(k_axis[k_cbm_idx])})")

    # -------------------- plot ---------------------------------------
    fig, ax = plt.subplots(figsize=(8.0, 5.5))

    for b in range(n_bands):
        ax.plot(k_axis, bands[b], color="#13325c", lw=0.9)

    # gap edges
    ax.axhline(0.0, color="#8c2323", lw=0.7, ls="--",
               label="valence-band max")
    ax.axhline(e_cbm, color="#1c5187", lw=0.7, ls="--",
               label=f"conduction-band min (gap = {e_cbm:.3f} eV)")

    # high-symmetry-point vertical lines + labels
    for p in hsp_pos[1:-1]:
        ax.axvline(p, color="0.6", lw=0.5)
    ax.set_xticks(hsp_pos)
    ax.set_xticklabels(PATH_LABELS)
    ax.set_xlim(k_axis[0], k_axis[-1])

    ax.set_ylim(-6.0, 5.0)
    ax.set_ylabel(r"$E - E_{\rm VBM}$  [eV]")
    ax.set_title("PbTe bulk band structure  (DFT-PBE + SOC, "
                 r"ONCV+PAW, $E_{\rm cut}=50$ Ry)")
    ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out = here / "PbTe_bands.png"
    fig.savefig(out, dpi=140)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
