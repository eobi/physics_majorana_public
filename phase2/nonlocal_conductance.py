#!/usr/bin/env python3
"""Non-local conductance -- the Topological Gap Protocol observable.

The single most damaging false positive in the Majorana literature is a
zero-bias conductance peak in the local conductance G_LL that looks like
a Majorana mode but is actually a trivial Andreev bound state. The
Microsoft Topological Gap Protocol (Pikulin et al., PRB 107, 245423
(2023)) was designed specifically to eliminate this ambiguity:

  - Local conductances G_LL, G_RR can show zero-bias peaks (ZBPs) for
    BOTH topological Majoranas and trivial low-energy states.
  - Non-local conductance G_LR(V) vs bias measures the BULK gap edge
    directly: it vanishes inside the gap, turns on sharply above the
    gap with characteristic positive (above) / negative (below) signs.
  - The bulk gap inferred from G_LR is the central TGP quantity and is
    impossible to fake from trivial subgap states localized at one end.

This script attaches two normal-metal leads to the 2D PbTe-Pb device of
pbte_2d_wire.py, computes the BdG scattering matrix at energy E = eV
using kwant.smatrix, and reports the local + non-local conductance
matrix as a function of bias V (at three Zeeman fields) and at V = 0 as
a function of Zeeman field (the topological transition).

Conductance formula (zero temperature, BdG):
  G_alpha,alpha = (e^2/h) [ N_alpha - T^ee_aa + T^he_aa ]
  G_alpha,beta  = (e^2/h) [        - T^ee_ab + T^he_ab ]   (alpha != beta)
where T^ee is electron-->electron transmission and T^he is the
electron-->hole (Andreev) transmission between leads.

Run inside the 'majorana' conda env:  python nonlocal_conductance.py
"""
from __future__ import annotations
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import kwant

import pbte_params as p

# Pauli matrices, same convention as pbte_2d_wire.py
TAU_0 = np.eye(2)
TAU_X = np.array([[0.0, 1.0], [1.0, 0.0]])
TAU_Z = np.array([[1.0, 0.0], [0.0, -1.0]])
SIG_0 = np.eye(2)
SIG_X = np.array([[0.0, 1.0], [1.0, 0.0]])
SIG_Y = np.array([[0.0, -1j], [1j, 0.0]])

# Conservation law for the leads: -tau_z * sigma_0.
# Eigenvalues are -1 on the original electron subspace and +1 on the
# hole subspace, so Kwant's sorted block index 0 corresponds to
# electrons and block 1 corresponds to holes.
CONS_LAW = -np.kron(TAU_Z, SIG_0)
ELECTRON_BLOCK, HOLE_BLOCK = 0, 1


def make_system(n_x: int, n_y: int, a_nm: float, mu: float,
                alpha_meva: float, b_zeeman: float, delta: float,
                mu_lead: float) -> kwant.system.FiniteSystem:
    """Scattering region (BdG) with two normal-metal leads attached.

    The scattering region carries the full PbTe-Pb model: kinetic
    hopping, Rashba SOC, Zeeman field, proximity gap Delta.
    The leads are normal metals at higher chemical potential mu_lead
    (no superconductivity, no Zeeman) so that they support several
    propagating modes; Rashba SOC is kept in the leads so the
    interface is gauge-smooth.
    """
    t = p.hopping_t_mev(a_nm)
    a_ang = a_nm * 10.0
    alpha_lat = alpha_meva / a_ang

    onsite_sc = ((4.0 * t - mu) * np.kron(TAU_Z, SIG_0)
                 + b_zeeman * np.kron(TAU_0, SIG_X)
                 + delta * np.kron(TAU_X, SIG_0))
    onsite_lead = (4.0 * t - mu_lead) * np.kron(TAU_Z, SIG_0)

    hop_x = (-t * np.kron(TAU_Z, SIG_0)
             - 1j * 0.5 * alpha_lat * np.kron(TAU_Z, SIG_Y))
    hop_y = (-t * np.kron(TAU_Z, SIG_0)
             + 1j * 0.5 * alpha_lat * np.kron(TAU_Z, SIG_X))

    lat = kwant.lattice.square(norbs=4)

    # ---- scattering region ----
    syst = kwant.Builder()
    for ix in range(n_x):
        for iy in range(n_y):
            syst[lat(ix, iy)] = onsite_sc
    for ix in range(n_x - 1):
        for iy in range(n_y):
            syst[lat(ix + 1, iy), lat(ix, iy)] = hop_x
    for ix in range(n_x):
        for iy in range(n_y - 1):
            syst[lat(ix, iy + 1), lat(ix, iy)] = hop_y

    # ---- left lead: extends in -x direction ----
    sym = kwant.TranslationalSymmetry((-1, 0))
    lead = kwant.Builder(sym, conservation_law=CONS_LAW)
    for iy in range(n_y):
        lead[lat(0, iy)] = onsite_lead
    for iy in range(n_y):
        lead[lat(1, iy), lat(0, iy)] = hop_x
    for iy in range(n_y - 1):
        lead[lat(0, iy + 1), lat(0, iy)] = hop_y

    syst.attach_lead(lead)
    syst.attach_lead(lead.reversed())

    return syst.finalized()


def conductance_matrix(syst: kwant.system.FiniteSystem,
                       energy: float) -> np.ndarray:
    """2x2 BdG conductance matrix at the given bias energy, in units of e^2/h.

    Returns G[alpha, beta] = dI_alpha / dV_beta.
    Index 0 = left lead, 1 = right lead.
    """
    smat = kwant.smatrix(syst, energy=energy)
    g = np.zeros((2, 2))
    for a in range(2):
        n_a = smat.submatrix((a, ELECTRON_BLOCK),
                             (a, ELECTRON_BLOCK)).shape[0]
        for b in range(2):
            t_ee = smat.transmission((a, ELECTRON_BLOCK),
                                     (b, ELECTRON_BLOCK))
            t_he = smat.transmission((a, HOLE_BLOCK),
                                     (b, ELECTRON_BLOCK))
            if a == b:
                g[a, b] = n_a - t_ee + t_he
            else:
                g[a, b] = -t_ee + t_he
    return g


def main() -> None:
    # ---- geometry & physical parameters (match pbte_2d_wire.py) ----
    a_nm = 15.0
    n_x = 120                     # 1.8 um -- shorter than task 1 for smatrix speed
    n_y = 5                       # 75 nm wide
    alpha = p.ALPHA_RASHBA_MEVA
    delta = p.DELTA_PROXIMITY_MEV
    mu = 1.2                      # meV, single-subband regime
    mu_lead = mu                  # match the wire -- no potential step at the lead interface

    t = p.hopping_t_mev(a_nm)
    e1 = p.subband_bottom_mev(1, n_y, t)
    mu_eff = mu - e1
    b_c_pred = np.sqrt(mu_eff ** 2 + delta ** 2)

    print("Non-local conductance on a 2D PbTe-Pb wire")
    print(f"  geometry      : {n_x} x {n_y} sites at a = {a_nm} nm "
          f"({n_x*a_nm:.0f} nm x {n_y*a_nm:.0f} nm)")
    print(f"  hopping t     : {t:.3f} meV   (lead mu = {mu_lead} meV)")
    print(f"  alpha, Delta  : {alpha} meV*A, {delta} meV")
    print(f"  mu_eff (1D)   : {mu_eff:.3f} meV")
    print(f"  predicted B_c : {b_c_pred:.3f} meV")

    # ---- sanity check at large energy & B = 0: SC gap is invisible, so
    # the wire is essentially a clean N-N junction. Transmission should be
    # high, Andreev (T_he) negligible, and G_LR close to -N (perfect
    # electron co-tunneling with no crossed-Andreev contribution).
    syst0 = make_system(n_x, n_y, a_nm, mu, alpha, 0.0, delta, mu_lead)
    g_high = conductance_matrix(syst0, energy=5.0)        # far above gap
    print(f"\n  Sanity check (B=0, E=5 meV >> Delta):")
    print(f"    G_LL = {g_high[0,0]:.3f},  G_RR = {g_high[1,1]:.3f}")
    print(f"    G_LR = {g_high[0,1]:.3f}  (should be negative, ~ -N for clean transmission)")

    # ===== part 1: bias sweep at three B values =====================
    bias = np.linspace(-0.6, 0.6, 121)        # meV
    b_demo = [0.0, 0.5 * b_c_pred, 2.0 * b_c_pred]
    b_labels = ["$B=0$ (trivial)",
                fr"$B={0.5*b_c_pred:.2f}$ meV  ($B_c/2$, trivial)",
                fr"$B={2.0*b_c_pred:.2f}$ meV  ($2B_c$, topological)"]
    colors_b = ["#666666", "#3676b3", "#8c2323"]

    t0 = time.time()
    g_bias = np.empty((len(b_demo), len(bias), 2, 2))
    for kb, b in enumerate(b_demo):
        syst = make_system(n_x, n_y, a_nm, mu, alpha, b, delta, mu_lead)
        for ke, e in enumerate(bias):
            g_bias[kb, ke] = conductance_matrix(syst, energy=e)
        dt = time.time() - t0
        print(f"  bias sweep at B = {b:5.3f} meV  done  "
              f"(cumulative {dt:.1f}s)")

    # ===== part 2: zero-bias conductance vs Zeeman field ==========
    b_sweep = np.linspace(0.0, 1.5, 31)
    g_zero = np.empty((len(b_sweep), 2, 2))
    for kb, b in enumerate(b_sweep):
        syst = make_system(n_x, n_y, a_nm, mu, alpha, b, delta, mu_lead)
        g_zero[kb] = conductance_matrix(syst, energy=0.0)
    dt = time.time() - t0
    print(f"  zero-bias B sweep done  (total {dt:.1f}s)")

    # ===== plot ====================================================
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.4))

    # (a) Local conductance G_LL vs bias
    ax = axes[0, 0]
    for kb in range(len(b_demo)):
        ax.plot(bias, g_bias[kb, :, 0, 0], color=colors_b[kb],
                lw=1.4, label=b_labels[kb])
    ax.set_xlabel(r"bias  $V$ [mV]")
    ax.set_ylabel(r"$G_{LL}$  [$e^2/h$]")
    ax.set_title("(a) Local conductance at the left end")
    ax.axvline(0, color="k", lw=0.4)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, framealpha=0.92)

    # (b) Non-local conductance G_LR vs bias (the TGP gap-edge signal)
    ax = axes[0, 1]
    for kb in range(len(b_demo)):
        ax.plot(bias, g_bias[kb, :, 0, 1], color=colors_b[kb],
                lw=1.4, label=b_labels[kb])
    ax.set_xlabel(r"bias  $V$ [mV]")
    ax.set_ylabel(r"$G_{LR}$  [$e^2/h$]")
    ax.set_title("(b) Non-local conductance: TGP gap-edge signature")
    ax.axvline(0, color="k", lw=0.4)
    ax.axhline(0, color="k", lw=0.4)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, framealpha=0.92)

    # (c) Zero-bias local conductance vs B (ZBP intensity)
    ax = axes[1, 0]
    ax.plot(b_sweep, g_zero[:, 0, 0], "o-", color="#13325c", lw=1.4,
            label=r"$G_{LL}(V=0)$")
    ax.plot(b_sweep, g_zero[:, 1, 1], "s-", color="#3676b3", lw=1.0,
            label=r"$G_{RR}(V=0)$", alpha=0.7)
    ax.axvline(b_c_pred, color="#8c2323", ls="--", lw=1.0,
               label=fr"$B_c={b_c_pred:.2f}$ meV")
    ax.axvspan(b_c_pred, b_sweep[-1], color="#f0c419", alpha=0.18)
    ax.set_xlabel(r"Zeeman energy  $E_Z$ [meV]")
    ax.set_ylabel(r"$G_{\alpha\alpha}(V=0)$  [$e^2/h$]")
    ax.set_title("(c) Zero-bias local conductance vs $B$  (the ZBP)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, framealpha=0.92)

    # (d) Zero-bias non-local conductance vs B (the TGP transition signal)
    ax = axes[1, 1]
    ax.plot(b_sweep, g_zero[:, 0, 1], "o-", color="#8c2323", lw=1.4,
            label=r"$G_{LR}(V=0)$")
    ax.axvline(b_c_pred, color="#8c2323", ls="--", lw=1.0,
               label=fr"$B_c={b_c_pred:.2f}$ meV")
    ax.axvspan(b_c_pred, b_sweep[-1], color="#f0c419", alpha=0.18,
               label="topological")
    ax.axhline(0, color="k", lw=0.4)
    ax.set_xlabel(r"Zeeman energy  $E_Z$ [meV]")
    ax.set_ylabel(r"$G_{LR}(V=0)$  [$e^2/h$]")
    ax.set_title("(d) Zero-bias non-local conductance vs $B$")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, framealpha=0.92)

    fig.suptitle(
        "Topological Gap Protocol observables on a 2D PbTe-Pb hybrid wire",
        fontsize=12, y=1.00)
    fig.tight_layout()
    out = "nonlocal_conductance.png"
    fig.savefig(out, dpi=140)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
