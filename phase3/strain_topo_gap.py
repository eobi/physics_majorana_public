#!/usr/bin/env python3
"""Topological bulk gap of a PbTe-Pb wire as a function of in-plane strain.

The central Phase 3 calculation:

  - At each strain epsilon in [-1%, +1%], use the strain-dependent
    Rashba alpha(eps) and effective mass m*(eps) from strain_model.py.
  - Compute the bulk gap of the infinite 1D Lutchyn-Oreg wire in k-space:
    the BdG Hamiltonian is a 4x4 matrix at each k, the bulk gap is
    min_k(min positive |E_n(k)|).
  - For each strain, sweep the Zeeman field B and identify:
      * B_c(eps) = the field where the bulk gap first closes
                   (analytically sqrt(mu_eff^2 + Delta^2), independent of alpha;
                   we confirm this numerically),
      * E_topo(eps) = the bulk gap at B = 2 * B_c, deep inside the
                      topological phase.

The result is the curve E_topo(eps): the recipe sheet an
experimentalist needs to pick the piezo voltage that maximises the
topological gap on a given PbTe-Pb device.

Run inside the 'majorana' conda env:  python strain_topo_gap.py
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Phase 2 reference parameters + Phase 3 strain coupling
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase2"))
import pbte_params as p           # noqa: E402
import strain_model as sm         # noqa: E402  (same folder)

# 2x2 Pauli matrices in particle-hole (tau) and spin (sigma) spaces
TAU_0 = np.eye(2)
TAU_X = np.array([[0.0, 1.0], [1.0, 0.0]])
TAU_Z = np.array([[1.0, 0.0], [0.0, -1.0]])
SIG_0 = np.eye(2)
SIG_X = np.array([[0.0, 1.0], [1.0, 0.0]])
SIG_Y = np.array([[0.0, -1j], [1j, 0.0]])

# Pre-computed Kronecker products
KIN = np.kron(TAU_Z, SIG_0)        # tau_z (x) sigma_0 (multiplies kinetic)
SOC = np.kron(TAU_Z, SIG_Y)        # tau_z (x) sigma_y (multiplies alpha k)
ZEE = np.kron(TAU_0, SIG_X)        # tau_0 (x) sigma_x (multiplies B)
SCP = np.kron(TAU_X, SIG_0)        # tau_x (x) sigma_0 (multiplies Delta)


def bulk_gap_1d(mu_mev: float, alpha_mev_a: float, delta_mev: float,
                b_zeeman_mev: float, m_eff: float,
                k_max_inv_a: float = 0.4, n_k: int = 4001) -> float:
    """Bulk gap of the 1D Lutchyn-Oreg wire at given parameters, in meV.

    The infinite 1D BdG Hamiltonian in the 4-component Nambu+spin basis is

        H(k) = (hbar^2 k^2 / 2 m* - mu) tau_z sigma_0
             + alpha k                tau_z sigma_y
             + B                      tau_0 sigma_x
             + Delta                  tau_x sigma_0.

    The bulk gap is the smallest positive BdG eigenvalue, minimised over
    k in [-k_max, k_max].  Inside the topological phase the minimum is
    at a finite k (the spin-orbit-shifted Fermi point); near and below
    B_c it is at k = 0.

    All energies in meV; k in inverse Angstrom.
    """
    # hbar^2 / (2 m* m_e) in meV * Angstrom^2
    hbar2_2m = (p.HBAR_JS ** 2
                / (2.0 * m_eff * p.ME_KG)
                / p.MEV_J / (1.0e-10) ** 2)

    k = np.linspace(-k_max_inv_a, k_max_inv_a, n_k)
    kin = hbar2_2m * k ** 2 - mu_mev

    # Vectorised: build (n_k, 4, 4) Hamiltonian and diagonalise in one shot.
    h = (kin[:, None, None] * KIN[None, :, :]
         + (alpha_mev_a * k)[:, None, None] * SOC[None, :, :]
         + b_zeeman_mev * ZEE[None, :, :]
         + delta_mev * SCP[None, :, :])
    evals = np.linalg.eigvalsh(h)            # shape (n_k, 4)
    return float(np.min(np.abs(evals)))


def find_bc(mu_mev: float, alpha_mev_a: float, delta_mev: float,
            m_eff: float, n_b: int = 81) -> float:
    """Find the critical Zeeman field B_c where the bulk gap first closes."""
    # Analytic prediction (independent of alpha, m*): sqrt(mu^2 + Delta^2).
    # We bracket numerically as a self-check.
    b_grid = np.linspace(0.0, 2.0 * np.sqrt(mu_mev ** 2 + delta_mev ** 2), n_b)
    gaps = np.array([bulk_gap_1d(mu_mev, alpha_mev_a, delta_mev, b, m_eff)
                     for b in b_grid])
    idx = int(np.argmin(gaps))
    return float(b_grid[idx])


def main() -> None:
    # ---- physical parameters (single-subband Lutchyn-Oreg cut) ----
    mu = 0.0                       # mu_eff = 0 -> Majorana sweet spot
    n_strain = 41
    strains = np.linspace(sm.STRAIN_RANGE[0], sm.STRAIN_RANGE[1], n_strain)

    # ---- sweep strain ---------------------------------------------
    alpha_vs_eps = np.empty(n_strain)
    delta_vs_eps = np.empty(n_strain)
    m_vs_eps = np.empty(n_strain)
    bc_vs_eps = np.empty(n_strain)
    e_topo_vs_eps = np.empty(n_strain)

    for k, eps in enumerate(strains):
        alpha = sm.alpha_strain(eps)
        delta = sm.delta_strain(eps)
        m_eff = sm.m_eff_strain(eps)
        alpha_vs_eps[k] = alpha
        delta_vs_eps[k] = delta
        m_vs_eps[k] = m_eff

        bc = find_bc(mu, alpha, delta, m_eff)
        bc_vs_eps[k] = bc
        # Topological gap deep in the topological phase
        e_topo_vs_eps[k] = bulk_gap_1d(mu, alpha, delta, 2.0 * bc, m_eff)

    # Reference values at eps = 0 for cross-comparison
    k0 = n_strain // 2
    print(f"Reference (eps = 0): alpha = {alpha_vs_eps[k0]:.2f} meV*A, "
          f"Delta = {delta_vs_eps[k0]:.3f} meV, "
          f"B_c = {bc_vs_eps[k0]:.4f} meV, "
          f"E_topo = {e_topo_vs_eps[k0]:.4f} meV  "
          f"(E_topo / Delta = {e_topo_vs_eps[k0]/delta_vs_eps[k0]:.2%})")
    k_lo, k_hi = 0, n_strain - 1
    print(f"At eps = {strains[k_lo]*100:+.1f}%: "
          f"alpha = {alpha_vs_eps[k_lo]:.1f}, "
          f"E_topo = {e_topo_vs_eps[k_lo]:.4f} meV  "
          f"(E_topo / Delta = {e_topo_vs_eps[k_lo]/delta_vs_eps[k_lo]:.2%})")
    print(f"At eps = {strains[k_hi]*100:+.1f}%: "
          f"alpha = {alpha_vs_eps[k_hi]:.1f}, "
          f"E_topo = {e_topo_vs_eps[k_hi]:.4f} meV  "
          f"(E_topo / Delta = {e_topo_vs_eps[k_hi]/delta_vs_eps[k_hi]:.2%})")

    # Coherence-length proxy: xi_M ~ hbar * v_F / E_topo where
    # v_F ~ alpha / hbar (spin-orbit Fermi velocity in the topological branch)
    # => xi_M ~ alpha / E_topo  (in Angstrom when alpha in meV*A and E_topo in meV)
    xi_m = alpha_vs_eps / np.maximum(e_topo_vs_eps, 1e-6)   # Angstrom

    # ---- plot -----------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))

    # (a) E_topo vs strain
    ax = axes[0]
    ax.plot(strains * 100, e_topo_vs_eps, "o-", color="#13325c", lw=1.6,
            label=r"$E_{\rm topo}(\varepsilon)$ at $B = 2 B_c$")
    ax.axhline(p.DELTA_PROXIMITY_MEV, color="#8c2323", ls="--", lw=1.0,
               label=fr"$\Delta = {p.DELTA_PROXIMITY_MEV}$ meV (saturation)")
    ax.axvline(0, color="0.6", lw=0.5)
    ax.set_xlabel(r"in-plane strain  $\varepsilon$  [%]")
    ax.set_ylabel(r"$E_{\rm topo}$ [meV]")
    ax.set_title(r"(a) Topological gap vs strain  "
                 r"($\alpha(\varepsilon) = \alpha_0 + \gamma_\alpha \varepsilon$)")
    ax.legend(fontsize=9, framealpha=0.92)
    ax.grid(alpha=0.3)

    # (b) Majorana coherence-length proxy vs strain
    ax = axes[1]
    ax.plot(strains * 100, xi_m * 0.1, "o-", color="#8c2323", lw=1.6)
    ax.axvline(0, color="0.6", lw=0.5)
    ax.set_xlabel(r"in-plane strain  $\varepsilon$  [%]")
    ax.set_ylabel(r"Majorana length  $\xi_M \sim \alpha / E_{\rm topo}$  [nm]")
    ax.set_title(r"(b) Required minimum wire length  "
                 r"($L \gg \xi_M$ for clean Majoranas)")
    ax.grid(alpha=0.3)

    fig.suptitle(
        "Strain-tuned topological gap in a PbTe-Pb wire  "
        r"(single-subband Lutchyn-Oreg, $\mu=0$, "
        fr"$\gamma_\alpha={sm.GAMMA_ALPHA/100:.0f}$ meV$\cdot$Å/%)",
        fontsize=11, y=1.00)
    fig.tight_layout()
    out = "strain_topo_gap.png"
    fig.savefig(out, dpi=140)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
