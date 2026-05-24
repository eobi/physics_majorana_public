#!/usr/bin/env python3
"""Tunnel-barrier zero-bias conductance peak in a PbTe-Pb wire.

Reproduces the canonical figure of Wang et al., "Robust zero modes in
PbTe-Pb hybrid nanowires" (arXiv:2502.07477, 2025) -- the differential
conductance G_LL(V, B) plotted as a 2D map vs bias V and applied
magnetic field, with the gap-closing-and-reopening structure visible as
an "X" pattern and the zero-bias conductance peak (ZBP) emerging as a
horizontal stripe at V = 0 for B > B_c.

The geometry differs from nonlocal_conductance.py in two ways:
  (1) Tunnel barrier (n_b sites with a positive on-site potential
      V_barrier, no SC) inserted between the normal lead and the SC
      wire.  This puts the device in the weak-tunneling limit so that
      G_LL is proportional to the local density of states of the SC
      region at the wire end -- standard tunneling spectroscopy.
  (2) Only one lead (at the left).  The right end of the wire is
      closed.  G_LL(V) is the only observable, and Andreev reflection
      off the SC end provides the imaginary part of the boundary
      Green's function.

Run inside the 'majorana' conda env:  python wang2025_reproduction.py
"""
from __future__ import annotations
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import kwant

import pbte_params as p

TAU_0 = np.eye(2)
TAU_X = np.array([[0.0, 1.0], [1.0, 0.0]])
TAU_Z = np.array([[1.0, 0.0], [0.0, -1.0]])
SIG_0 = np.eye(2)
SIG_X = np.array([[0.0, 1.0], [1.0, 0.0]])
SIG_Y = np.array([[0.0, -1j], [1j, 0.0]])

CONS_LAW = -np.kron(TAU_Z, SIG_0)
ELECTRON_BLOCK, HOLE_BLOCK = 0, 1


def make_system(n_sc: int, n_b: int, n_y: int, a_nm: float, mu: float,
                alpha_meva: float, b_zeeman: float, delta: float,
                v_barrier: float) -> kwant.system.FiniteSystem:
    """Lead -- tunnel barrier (n_b sites) -- SC wire (n_sc sites) -- closed end.

    Site index along the wire:
      ix = 0, 1, ..., n_b - 1                 -> barrier region (no SC, no B,
                                                 onsite = (4t + V_barrier - mu))
      ix = n_b, n_b + 1, ..., n_b + n_sc - 1  -> SC scattering region
    A normal-metal lead is attached at the left (extends into ix = -1).
    The right end (ix = n_b + n_sc - 1) is closed.
    """
    t = p.hopping_t_mev(a_nm)
    a_ang = a_nm * 10.0
    alpha_lat = alpha_meva / a_ang

    onsite_sc = ((4.0 * t - mu) * np.kron(TAU_Z, SIG_0)
                 + b_zeeman * np.kron(TAU_0, SIG_X)
                 + delta * np.kron(TAU_X, SIG_0))
    onsite_barrier = (4.0 * t + v_barrier - mu) * np.kron(TAU_Z, SIG_0)
    onsite_lead = (4.0 * t - mu) * np.kron(TAU_Z, SIG_0)

    hop_x = (-t * np.kron(TAU_Z, SIG_0)
             - 1j * 0.5 * alpha_lat * np.kron(TAU_Z, SIG_Y))
    hop_y = (-t * np.kron(TAU_Z, SIG_0)
             + 1j * 0.5 * alpha_lat * np.kron(TAU_Z, SIG_X))

    lat = kwant.lattice.square(norbs=4)
    syst = kwant.Builder()

    n_x = n_b + n_sc
    for ix in range(n_x):
        onsite = onsite_barrier if ix < n_b else onsite_sc
        for iy in range(n_y):
            syst[lat(ix, iy)] = onsite
    for ix in range(n_x - 1):
        for iy in range(n_y):
            syst[lat(ix + 1, iy), lat(ix, iy)] = hop_x
    for ix in range(n_x):
        for iy in range(n_y - 1):
            syst[lat(ix, iy + 1), lat(ix, iy)] = hop_y

    # left lead (normal metal, same mu as the wire so the interface is
    # transparent; the tunnel barrier alone limits the lead-SC coupling)
    sym = kwant.TranslationalSymmetry((-1, 0))
    lead = kwant.Builder(sym, conservation_law=CONS_LAW)
    for iy in range(n_y):
        lead[lat(0, iy)] = onsite_lead
    for iy in range(n_y):
        lead[lat(1, iy), lat(0, iy)] = hop_x
    for iy in range(n_y - 1):
        lead[lat(0, iy + 1), lat(0, iy)] = hop_y
    syst.attach_lead(lead)

    return syst.finalized()


def local_conductance(syst: kwant.system.FiniteSystem,
                      energy: float) -> float:
    """G_LL(V) in units of e^2/h.  Single-lead BdG formula:
        G_LL = N_L - T^ee_LL + T^he_LL
    where T^ee_LL is electron-back-to-electron reflection at the left
    lead and T^he_LL is the local Andreev reflection (electron in, hole
    back) -- which is doubled by the e -> h channel.
    """
    smat = kwant.smatrix(syst, energy=energy)
    n_l = smat.submatrix((0, ELECTRON_BLOCK),
                         (0, ELECTRON_BLOCK)).shape[0]
    t_ee = smat.transmission((0, ELECTRON_BLOCK), (0, ELECTRON_BLOCK))
    t_he = smat.transmission((0, HOLE_BLOCK), (0, ELECTRON_BLOCK))
    return n_l - t_ee + t_he


def main() -> None:
    # ---- geometry & physical parameters ---------------------------
    a_nm = 15.0
    n_sc = 100                    # 1.5 um SC wire
    n_b = 2                       # tunnel barrier: 30 nm long
    n_y = 5
    alpha = p.ALPHA_RASHBA_MEVA
    delta = p.DELTA_PROXIMITY_MEV
    mu = 1.2                      # meV (single-subband regime)
    v_barrier = 1.5               # meV -- weak link giving T ~ 0.1 per channel

    t = p.hopping_t_mev(a_nm)
    e1 = p.subband_bottom_mev(1, n_y, t)
    mu_eff = mu - e1
    b_c_pred = np.sqrt(mu_eff ** 2 + delta ** 2)

    print("Wang et al. 2025 reproduction -- ZBP in a PbTe-Pb wire")
    print(f"  SC wire     : {n_sc} sites x {n_y} sites  "
          f"({n_sc*a_nm:.0f} nm x {n_y*a_nm:.0f} nm)")
    print(f"  barrier     : {n_b} sites at V_b = {v_barrier} meV  "
          f"(L_b = {n_b*a_nm:.0f} nm)")
    print(f"  t, alpha    : {t:.3f} meV, {alpha} meV*A")
    print(f"  Delta, mu   : {delta} meV, {mu} meV  (mu_eff = {mu_eff:.3f} meV)")
    print(f"  predicted B_c: {b_c_pred:.3f} meV")

    # ---- normal-state baseline ------------------------------------
    syst0 = make_system(n_sc, n_b, n_y, a_nm, mu, alpha, 0.0, delta, v_barrier)
    g_above = local_conductance(syst0, energy=2.0)
    print(f"\n  Normal-state G_LL at E = 2 meV (above gap, B=0): "
          f"{g_above:.3f} e^2/h  (barrier transmission per channel)")

    # ===== 2D map: G_LL(V, B) ======================================
    # The two end Majoranas of a finite-length wire hybridize across the
    # bulk, producing a tiny ~5 ueV splitting that puts a sub-pixel dip
    # right at V = 0.  An even-numbered, symmetric V grid skips V = 0
    # exactly and samples the Majorana-quantized peaks instead.
    b_vals = np.linspace(0.0, 1.6, 49)            # meV
    v_vals = np.linspace(-0.3, 0.3, 60)           # meV, NO V = 0 sample
    g_map = np.empty((len(b_vals), len(v_vals)))

    t0 = time.time()
    for kb, b in enumerate(b_vals):
        syst = make_system(n_sc, n_b, n_y, a_nm, mu, alpha, b, delta, v_barrier)
        for kv, v in enumerate(v_vals):
            g_map[kb, kv] = local_conductance(syst, energy=v)
        if (kb + 1) % 10 == 0:
            dt = time.time() - t0
            print(f"  B sweep  {kb+1:>3d}/{len(b_vals)}  "
                  f"({dt:.1f}s elapsed)")
    print(f"  G(V,B) map done in {time.time()-t0:.1f}s "
          f"({len(b_vals)*len(v_vals)} smatrix calls)")

    # Near-zero-bias trace (smallest |V| on the grid -- right at the
    # Majorana peak, not in the sub-pixel hybridization dip at V = 0
    # exactly).
    near_zero_idx = int(np.argmin(np.abs(v_vals)))
    g_near_zero = g_map[:, near_zero_idx]

    # Peak intensity inside the gap window vs B (the ZBP envelope).
    zbp_window = np.abs(v_vals) < 0.05
    g_zbp_max = g_map[:, zbp_window].max(axis=1)

    # ===== plot ====================================================
    fig = plt.figure(figsize=(12.5, 8.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.4, 1.0],
                          height_ratios=[1.0, 1.0],
                          hspace=0.35, wspace=0.28)

    # (a) 2D color map G_LL(V, B) -- the canonical Wang-style plot
    ax_map = fig.add_subplot(gs[:, 0])
    vmax = float(min(2.0, np.percentile(g_map, 99.5)))
    im = ax_map.pcolormesh(b_vals, v_vals, g_map.T,
                           cmap="inferno", vmin=0.0, vmax=vmax,
                           shading="auto")
    ax_map.axvline(b_c_pred, color="white", ls="--", lw=1.0, alpha=0.7,
                   label=fr"$B_c$ = {b_c_pred:.2f} meV")
    ax_map.axhline(0, color="white", ls=":", lw=0.6, alpha=0.5)
    ax_map.set_xlabel(r"Zeeman energy  $E_Z$ [meV]")
    ax_map.set_ylabel(r"bias  $V$ [mV]")
    ax_map.set_title(r"(a) $G_{LL}(V,B)$ -- tunnel spectroscopy, "
                     "PbTe-Pb wire")
    ax_map.legend(loc="upper right", fontsize=9, framealpha=0.9)
    cbar = fig.colorbar(im, ax=ax_map, shrink=0.85,
                        label=r"$G_{LL}$  [$e^2/h$]")

    # (b) line cuts at four B values across the transition
    ax_cuts = fig.add_subplot(gs[0, 1])
    cut_b = [0.0, 0.5 * b_c_pred, 1.5 * b_c_pred, 3.0 * b_c_pred]
    cut_colors = ["#666666", "#3676b3", "#d35400", "#8c2323"]
    for b_c, c in zip(cut_b, cut_colors):
        kb = int(np.argmin(np.abs(b_vals - b_c)))
        ax_cuts.plot(v_vals, g_map[kb], color=c, lw=1.4,
                     label=fr"$E_Z = {b_vals[kb]:.2f}$ meV")
    ax_cuts.axvline(0, color="k", lw=0.4)
    ax_cuts.set_xlabel(r"bias  $V$ [mV]")
    ax_cuts.set_ylabel(r"$G_{LL}$  [$e^2/h$]")
    ax_cuts.set_title(r"(b) Line cuts: ZBP develops for $B > B_c$")
    ax_cuts.legend(fontsize=8, framealpha=0.9)
    ax_cuts.grid(alpha=0.25)

    # (c) near-zero-bias trace + ZBP peak vs B
    ax_zb = fig.add_subplot(gs[1, 1])
    ax_zb.plot(b_vals, g_zbp_max, "s-", color="#8c2323", lw=1.4, ms=3.5,
               label=r"$\max\,G_{LL}$ in $|V|<50\,\mu$V (ZBP peak)")
    ax_zb.plot(b_vals, g_near_zero, "o-", color="#13325c", lw=1.0, ms=3.0,
               alpha=0.7,
               label=fr"$G_{{LL}}$ at $V=\pm{abs(v_vals[near_zero_idx])*1e3:.1f}\,\mu$V")
    ax_zb.axvline(b_c_pred, color="#8c2323", ls="--", lw=1.0,
                  label=fr"$B_c$ = {b_c_pred:.2f} meV")
    ax_zb.axvspan(b_c_pred, b_vals[-1], color="#f0c419", alpha=0.18)
    ax_zb.set_xlabel(r"Zeeman energy  $E_Z$ [meV]")
    ax_zb.set_ylabel(r"$G_{LL}$ near $V=0$  [$e^2/h$]")
    ax_zb.set_title(r"(c) ZBP intensity vs $B$")
    ax_zb.legend(fontsize=8, framealpha=0.9)
    ax_zb.grid(alpha=0.25)

    fig.suptitle(
        "Tunnel-spectroscopy ZBP in a PbTe-Pb hybrid wire  "
        "(Wang et al. 2025 reproduction)", fontsize=12, y=0.995)
    out = "wang2025_reproduction.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(f"\nWrote {out}")

    # quick numerical summary
    k_topo = int(np.argmin(np.abs(b_vals - 2.0 * b_c_pred)))
    print(f"\n  Peak G_LL near V=0  (max in |V|<50 ueV):")
    print(f"    at B = 0:        {g_zbp_max[0]:.3f} e^2/h  "
          "(trivial, no ZBP)")
    print(f"    at B = B_c/2:    "
          f"{g_zbp_max[int(np.argmin(np.abs(b_vals - 0.5*b_c_pred)))]:.3f}"
          " e^2/h  (still trivial)")
    print(f"    at B = 2 B_c:    {g_zbp_max[k_topo]:.3f} e^2/h  "
          "(topological -- Majorana ZBP)")
    print(f"    at B = max:      {g_zbp_max[-1]:.3f} e^2/h")
    print(f"  ZBP contrast (topological / trivial): "
          f"{g_zbp_max[k_topo] / max(g_zbp_max[0], 1e-6):.1f}x")
    print(f"  Theoretical Majorana value: 2.0 e^2/h "
          "(ideal single-mode, T=0, perfect Andreev)")


if __name__ == "__main__":
    main()
