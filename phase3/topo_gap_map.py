#!/usr/bin/env python3
"""The Phase 3 deliverable: a 2D recipe map of E_topo in the (strain, gate) plane.

This is the experimentalist-facing output of the strain-tuning programme.
An experimentalist on a PbTe-Pb device has two knobs:

  - the piezo voltage on the PMN-PT substrate, which sets the in-plane
    strain epsilon (and through it the Rashba alpha at the
    proximitized interface);
  - the back-gate voltage on the PbTe nanowire, which sets the
    chemical potential mu.

Both knobs are continuous and independent.  This script maps the
topological bulk gap E_topo(eps, mu) at a fixed operating Zeeman field
B = B_op, and identifies the (eps, mu) coordinates at which E_topo is
maximised.  The result is a colour map with the trivial-topological
boundary (B_c contour) overlaid -- a piezo / gate-voltage recipe sheet.

Method: at each grid point (eps, mu), build the 1D Lutchyn-Oreg BdG
Hamiltonian (4x4, four-component Nambu+spin) on a momentum grid and
return the smallest positive |E_n(k)|.  Inside the topological phase
(B > B_c = sqrt(mu^2 + Delta^2)) this is the topological gap; outside
it is the trivial gap.  The contour B = B_c separates the two.

Run inside the 'majorana' conda env:  python topo_gap_map.py
"""
from __future__ import annotations
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Phase 2 reference params + Phase 3 strain functions
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase2"))
import pbte_params as p           # noqa: E402
import strain_model as sm         # noqa: E402

# Reuse the k-space bulk-gap solver from task 1.
from strain_topo_gap import bulk_gap_1d


def main() -> None:
    # ---- grid ----------------------------------------------------
    n_eps = 41
    n_mu = 41
    eps_grid = np.linspace(sm.STRAIN_RANGE[0], sm.STRAIN_RANGE[1], n_eps)
    mu_grid = np.linspace(-0.5, 0.5, n_mu)              # meV

    # ---- operating field ----------------------------------------
    # B_op must exceed B_c = sqrt(mu^2 + Delta^2) over the (mu) range.
    # Worst case at mu = +/- 0.5: B_c = sqrt(0.25 + 0.09) = 0.583 meV.
    # Pick B_op = 0.7 meV so we are at least ~1.2 B_c everywhere.
    b_op = 0.7                                          # meV

    print("Phase 3 task 2 -- E_topo(eps, mu) recipe map")
    print(f"  grid              : {n_eps} x {n_mu}  "
          f"(eps in {sm.STRAIN_RANGE[0]*100:.1f}..{sm.STRAIN_RANGE[1]*100:.1f}%, "
          f"mu in {mu_grid[0]:.2f}..{mu_grid[-1]:.2f} meV)")
    print(f"  operating field   : B_op = {b_op} meV")
    print(f"  reference (eps=0): alpha_0 = {p.ALPHA_RASHBA_MEVA} meV*A, "
          f"Delta = {p.DELTA_PROXIMITY_MEV} meV")

    # ---- compute the map ----------------------------------------
    t0 = time.time()
    e_topo_map = np.empty((n_mu, n_eps))                # row = mu, col = eps
    b_c_map = np.empty((n_mu, n_eps))
    alpha_map = np.empty(n_eps)
    delta_map = np.empty(n_eps)

    for i, eps in enumerate(eps_grid):
        alpha = sm.alpha_strain(eps)
        delta = sm.delta_strain(eps)
        m_eff = sm.m_eff_strain(eps)
        alpha_map[i] = alpha
        delta_map[i] = delta
        for j, mu in enumerate(mu_grid):
            e_topo_map[j, i] = bulk_gap_1d(mu, alpha, delta, b_op, m_eff)
            b_c_map[j, i] = np.sqrt(mu ** 2 + delta ** 2)
        if (i + 1) % 10 == 0:
            print(f"  eps {i+1:>3d}/{n_eps}  ({time.time()-t0:.1f}s elapsed)")

    print(f"  map done in {time.time()-t0:.1f}s "
          f"({n_eps*n_mu} k-space diagonalisations)")

    # ---- best operating point inside the topological region ----
    topological = b_c_map < b_op                       # boolean mask
    e_topo_masked = np.where(topological, e_topo_map, 0.0)
    j_best, i_best = np.unravel_index(np.argmax(e_topo_masked), e_topo_masked.shape)
    e_topo_best = e_topo_map[j_best, i_best]
    eps_best, mu_best = eps_grid[i_best], mu_grid[j_best]

    print(f"\n  Maximum E_topo in the topological region:")
    print(f"    eps = {eps_best*100:+.2f} %")
    print(f"    mu  = {mu_best:+.2f} meV")
    print(f"    alpha(eps) = {sm.alpha_strain(eps_best):.1f} meV*A")
    print(f"    B_c at this (mu,eps) = "
          f"{np.sqrt(mu_best**2 + sm.delta_strain(eps_best)**2):.3f} meV")
    print(f"    E_topo at B_op = {e_topo_best:.4f} meV  "
          f"({e_topo_best/sm.delta_strain(eps_best):.1%} of Delta)")

    # for reference: E_topo at the (eps=0, mu=0) baseline
    i0 = n_eps // 2
    j0 = n_mu // 2
    e_topo_ref = e_topo_map[j0, i0]
    print(f"\n  Baseline at (eps=0, mu=0): E_topo = {e_topo_ref:.4f} meV  "
          f"(strain gives {e_topo_best/e_topo_ref:.2f}x enhancement)")

    # ---- plot ---------------------------------------------------
    fig, ax = plt.subplots(figsize=(9.5, 6.6))

    # main colour map (mask the trivial region so it is not misread)
    e_plot = np.where(topological, e_topo_map, np.nan)
    im = ax.pcolormesh(eps_grid * 100, mu_grid, e_plot,
                       cmap="viridis", shading="auto",
                       vmin=0.0, vmax=p.DELTA_PROXIMITY_MEV)
    cbar = fig.colorbar(im, ax=ax, shrink=0.85,
                        label=r"$E_{\rm topo}$  [meV]")

    # trivial-topological boundary B_c = B_op
    cs = ax.contour(eps_grid * 100, mu_grid, b_c_map,
                    levels=[b_op], colors="white", linewidths=1.2,
                    linestyles="--")
    ax.clabel(cs, fmt={b_op: fr"$B_c = B_{{\rm op}} = {b_op}$ meV"},
              fontsize=8, inline=True)

    # contours of constant E_topo for readability
    cs2 = ax.contour(eps_grid * 100, mu_grid, e_plot,
                     levels=[0.10, 0.15, 0.20, 0.25],
                     colors="white", linewidths=0.4, alpha=0.6)
    ax.clabel(cs2, fmt="%.2f", fontsize=7, inline=True)

    # mark the optimal point
    ax.plot(eps_best * 100, mu_best, marker="*", color="red", markersize=18,
            markeredgecolor="white", markeredgewidth=1.2,
            label=fr"optimum: $\varepsilon={eps_best*100:+.2f}\%$, "
                  fr"$\mu={mu_best:+.2f}$ meV, $E_{{\rm topo}}={e_topo_best:.3f}$ meV")

    # baseline reference point
    ax.plot(0, 0, marker="o", color="white", markersize=7,
            markeredgecolor="black", markeredgewidth=0.8,
            label=fr"baseline: $\varepsilon=0$, $\mu=0$, "
                  fr"$E_{{\rm topo}}={e_topo_ref:.3f}$ meV")

    ax.axvline(0, color="0.7", lw=0.4)
    ax.axhline(0, color="0.7", lw=0.4)
    ax.set_xlabel(r"in-plane strain  $\varepsilon$  [%]")
    ax.set_ylabel(r"chemical potential  $\mu$  [meV]")
    ax.set_title(
        r"Recipe map: $E_{\rm topo}(\varepsilon, \mu)$ at fixed operating "
        fr"field $B_{{\rm op}}={b_op}$ meV  "
        r"(PbTe-Pb single-subband Lutchyn-Oreg)")
    ax.legend(loc="lower left", fontsize=8, framealpha=0.92)

    fig.tight_layout()
    out = "topo_gap_map.png"
    fig.savefig(out, dpi=140)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
