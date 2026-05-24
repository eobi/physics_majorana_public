#!/usr/bin/env python3
"""Phase 3 task 3 -- disorder robustness at the strain-tuning optimum.

Question: does the gap enhancement found in topo_gap_map.py
(eps = +0.95%, mu = +0.40 meV, E_topo = 0.20 meV at B_op = 0.7 meV --
1.66x the unstrained baseline) actually survive realistic charged-
impurity disorder?

PbTe's defining advantage as a Majorana host is its very large static
dielectric constant epsilon_st ~ 400, which screens charged impurity
disorder roughly an order of magnitude better than InAs (epsilon ~ 15)
or InSb (epsilon ~ 17).  Estimates from Cao et al. (PRB 105, 085424
(2022)) put the realistic disorder window for current PbTe-Pb at
W ~ 0.5-2 meV.

Method.  Finite-length 1D Lutchyn-Oreg wire (N = 300 sites at
a = 15 nm, so L = 4.5 um -- long enough to suppress finite-size
Majorana hybridisation below the bulk gap scale).  On-site
disorder potential drawn uniformly from [-W/2, +W/2] for each
realisation.  The bulk topological gap is the third-smallest |E_n| of
the BdG spectrum: the lowest two are the Majorana pair (~ zero in the
topological phase) and the third is the in-gap state setting the
bulk gap.  Average over N_real = 60 disorder realisations per W.

Compare two operating points:
  - baseline : eps = 0,      mu = 0,      alpha = 100 meV*A
  - optimum  : eps = +0.95%, mu = +0.40,  alpha = 147.5 meV*A
both at B_op = 0.7 meV (matching topo_gap_map.py).

Run inside the 'majorana' conda env:  python disorder_at_optimum.py
"""
from __future__ import annotations
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scipy.sparse.linalg as sla
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase2"))
import pbte_params as p           # noqa: E402
import strain_model as sm         # noqa: E402


# 2x2 Pauli matrices in particle-hole (tau) and spin (sigma) spaces
TAU_0 = np.eye(2)
TAU_X = np.array([[0.0, 1.0], [1.0, 0.0]])
TAU_Z = np.array([[1.0, 0.0], [0.0, -1.0]])
SIG_0 = np.eye(2)
SIG_X = np.array([[0.0, 1.0], [1.0, 0.0]])
SIG_Y = np.array([[0.0, -1j], [1j, 0.0]])

KIN = np.kron(TAU_Z, SIG_0)
SOC = np.kron(TAU_Z, SIG_Y)
ZEE = np.kron(TAU_0, SIG_X)
SCP = np.kron(TAU_X, SIG_0)


def lo_bdg_sparse(n_sites: int, mu: float, alpha_meva: float, delta: float,
                  b_zeeman: float, a_nm: float, m_eff: float,
                  disorder: np.ndarray | None = None) -> sp.csr_matrix:
    """Sparse BdG matrix for an open finite Lutchyn-Oreg wire (4N x 4N)."""
    t = p.hopping_t_mev(a_nm, m_eff=m_eff)
    a_ang = a_nm * 10.0
    alpha_lat = alpha_meva / a_ang

    onsite_base = ((2.0 * t - mu) * KIN
                   + b_zeeman * ZEE
                   + delta * SCP)
    hop = (-t * KIN - 1j * 0.5 * alpha_lat * SOC)

    # Build the 4N x 4N matrix in dense form per 4x4 block; this is small
    # enough (N ~ 300 -> 1200 x 1200) that dense + sparse conversion is fine.
    h = np.zeros((4 * n_sites, 4 * n_sites), dtype=complex)
    for i in range(n_sites):
        on = onsite_base.copy()
        if disorder is not None:
            on = on + disorder[i] * KIN
        h[4*i:4*(i+1), 4*i:4*(i+1)] = on
    for i in range(n_sites - 1):
        h[4*(i+1):4*(i+2), 4*i:4*(i+1)] = hop
        h[4*i:4*(i+1), 4*(i+1):4*(i+2)] = hop.conj().T
    return sp.csr_matrix(h)


def bulk_gap_with_disorder(n_sites: int, mu: float, alpha_meva: float,
                           delta: float, b_zeeman: float, a_nm: float,
                           m_eff: float, w_disorder: float,
                           rng: np.random.Generator) -> tuple[float, float]:
    """Return (Majorana splitting |E_0|, bulk topological gap |E_2|) for one
    realisation of box-distributed on-site disorder of half-width W/2."""
    pot = rng.uniform(-w_disorder / 2.0, w_disorder / 2.0, size=n_sites)
    h = lo_bdg_sparse(n_sites, mu, alpha_meva, delta, b_zeeman, a_nm,
                      m_eff, disorder=pot)
    evals = sla.eigsh(h, k=4, sigma=0.0, return_eigenvectors=False)
    ordered = np.sort(np.abs(evals))
    return float(ordered[0]), float(ordered[2])


def main() -> None:
    # ---- geometry & operating point ------------------------------
    a_nm = 15.0
    n_sites = 300                  # 4.5 um wire, plenty of bulk
    b_op = 0.7                     # operating Zeeman, matches topo_gap_map.py

    eps_opt = +0.0095              # +0.95 % (task 2 optimum)
    mu_opt = +0.40                 # meV
    alpha_opt = sm.alpha_strain(eps_opt)
    delta_opt = sm.delta_strain(eps_opt)
    m_opt = sm.m_eff_strain(eps_opt)

    eps_base = 0.0
    mu_base = 0.0
    alpha_base = sm.alpha_strain(eps_base)
    delta_base = sm.delta_strain(eps_base)
    m_base = sm.m_eff_strain(eps_base)

    print("Phase 3 task 3 -- disorder robustness at the strain optimum")
    print(f"  wire        : {n_sites} sites at a = {a_nm} nm "
          f"(L = {n_sites*a_nm/1000:.1f} um)")
    print(f"  B_op        : {b_op} meV")
    print(f"  baseline    : eps = 0,         mu = 0,      alpha = "
          f"{alpha_base:5.1f} meV*A")
    print(f"  optimum     : eps = {eps_opt*100:+.2f} %, mu = {mu_opt:+.2f}, "
          f"alpha = {alpha_opt:5.1f} meV*A")

    # ---- clean (W = 0) reference for both points -----------------
    w0 = 0.0
    rng = np.random.default_rng(seed=2026)
    _, gap_base_clean = bulk_gap_with_disorder(
        n_sites, mu_base, alpha_base, delta_base, b_op, a_nm, m_base, w0, rng)
    _, gap_opt_clean = bulk_gap_with_disorder(
        n_sites, mu_opt, alpha_opt, delta_opt, b_op, a_nm, m_opt, w0, rng)
    print(f"\n  Clean (W = 0): baseline gap = {gap_base_clean:.4f} meV,  "
          f"optimum gap = {gap_opt_clean:.4f} meV")
    print(f"                 enhancement: {gap_opt_clean/gap_base_clean:.2f}x")

    # ---- disorder sweep ------------------------------------------
    w_values = np.linspace(0.0, 5.0, 21)        # meV (covers PbTe regime)
    n_real = 50

    splitting_base = np.empty((len(w_values), n_real))
    gap_base = np.empty((len(w_values), n_real))
    splitting_opt = np.empty((len(w_values), n_real))
    gap_opt = np.empty((len(w_values), n_real))

    t0 = time.time()
    rng_b = np.random.default_rng(seed=2026)
    rng_o = np.random.default_rng(seed=4242)
    for k, w in enumerate(w_values):
        for r in range(n_real):
            splitting_base[k, r], gap_base[k, r] = bulk_gap_with_disorder(
                n_sites, mu_base, alpha_base, delta_base, b_op, a_nm,
                m_base, w, rng_b)
            splitting_opt[k, r], gap_opt[k, r] = bulk_gap_with_disorder(
                n_sites, mu_opt, alpha_opt, delta_opt, b_op, a_nm,
                m_opt, w, rng_o)
        dt = time.time() - t0
        print(f"  W = {w:.2f} meV done ({k+1}/{len(w_values)}, "
              f"cumulative {dt:.1f}s)")

    # statistics
    g_base_mean = gap_base.mean(axis=1)
    g_base_std = gap_base.std(axis=1)
    g_opt_mean = gap_opt.mean(axis=1)
    g_opt_std = gap_opt.std(axis=1)
    s_base_mean = splitting_base.mean(axis=1)
    s_opt_mean = splitting_opt.mean(axis=1)

    # crude estimate of the gap-killing disorder for each operating point
    def crossover(w_vals, g_mean, g_clean):
        idx = np.where(g_mean < 0.1 * g_clean)[0]
        return float(w_vals[idx[0]]) if len(idx) else float("inf")

    w_kill_base = crossover(w_values, g_base_mean, gap_base_clean)
    w_kill_opt = crossover(w_values, g_opt_mean, gap_opt_clean)
    print(f"\n  Disorder strength at which the bulk gap drops below 10% "
          "of the clean value:")
    print(f"    baseline: W ~ {w_kill_base:.2f} meV")
    print(f"    optimum : W ~ {w_kill_opt:.2f} meV")
    print(f"  PbTe realistic disorder window (Cao 2022): W ~ 0.5 - 2 meV")

    # ---- plot ----------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))

    # (a) bulk topological gap vs disorder
    ax = axes[0]
    ax.fill_between(w_values, g_base_mean - g_base_std, g_base_mean + g_base_std,
                    color="#13325c", alpha=0.18)
    ax.plot(w_values, g_base_mean, "o-", color="#13325c", lw=1.6,
            label=fr"baseline ($\varepsilon=0$, $\mu=0$)")
    ax.fill_between(w_values, g_opt_mean - g_opt_std, g_opt_mean + g_opt_std,
                    color="#8c2323", alpha=0.18)
    ax.plot(w_values, g_opt_mean, "s-", color="#8c2323", lw=1.6,
            label=fr"optimum ($\varepsilon=+0.95\%$, $\mu=+0.40$ meV)")
    ax.axhline(gap_base_clean, ls=":", color="#13325c", lw=0.7,
               label=f"clean baseline = {gap_base_clean:.3f} meV")
    ax.axhline(gap_opt_clean, ls=":", color="#8c2323", lw=0.7,
               label=f"clean optimum = {gap_opt_clean:.3f} meV")
    ax.axvspan(0.5, 2.0, color="#f0c419", alpha=0.15,
               label="PbTe realistic W (Cao 2022)")
    ax.set_xlabel(r"disorder strength  $W$  [meV]")
    ax.set_ylabel(r"bulk topological gap  $E_{\rm topo}$  [meV]")
    ax.set_title(fr"(a) $E_{{\rm topo}}$ vs disorder, mean $\pm$ 1$\sigma$ over"
                 fr" {n_real} realisations")
    ax.legend(fontsize=8, framealpha=0.92, loc="upper right")
    ax.grid(alpha=0.3)
    ax.set_ylim(bottom=0)

    # (b) Majorana splitting vs disorder (semilog)
    ax = axes[1]
    ax.semilogy(w_values, np.maximum(s_base_mean, 1e-6), "o-",
                color="#13325c", lw=1.6,
                label=fr"baseline ($\varepsilon=0$, $\mu=0$)")
    ax.semilogy(w_values, np.maximum(s_opt_mean, 1e-6), "s-",
                color="#8c2323", lw=1.6,
                label=fr"optimum ($\varepsilon=+0.95\%$, $\mu=+0.40$)")
    ax.axvspan(0.5, 2.0, color="#f0c419", alpha=0.15)
    ax.set_xlabel(r"disorder strength  $W$  [meV]")
    ax.set_ylabel(r"Majorana splitting  $\langle|E_0|\rangle$  [meV]")
    ax.set_title(r"(b) Majorana splitting vs disorder")
    ax.legend(fontsize=8, framealpha=0.92, loc="lower right")
    ax.grid(alpha=0.3, which="both")

    fig.suptitle(
        "Disorder robustness of the strain-enhanced topological gap  "
        fr"(N = {n_sites}, L = {n_sites*a_nm/1000:.1f} $\mu$m, "
        f"{n_real} realisations / W)",
        fontsize=11, y=1.02)
    fig.tight_layout()
    out = "disorder_at_optimum.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
