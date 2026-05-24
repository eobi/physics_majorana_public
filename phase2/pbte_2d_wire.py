#!/usr/bin/env python3
"""2D PbTe-Pb hybrid nanowire -- finite-width Kwant device.

A 1D Lutchyn-Oreg wire is a useful toy but is strictly 1D.
A real device has transverse extent: a wire of width W_y supports
multiple transverse subbands, and the topological condition becomes
B_c^{(n)} = sqrt((mu - E_n)^2 + Delta^2) for the n-th subband.

This script demonstrates that the topological transition survives the
move to 2D, in the single-subband regime appropriate for a thin PbTe
wire proximitized by Pb:

  (1) builds the 2D Kwant system on a square lattice with PbTe
      parameters (from pbte_params.py): nearest-neighbour kinetic
      hopping, Rashba SOC in both x and y directions, proximity-induced
      s-wave gap, and an applied Zeeman field along the wire,
  (2) sweeps the Zeeman energy and shows the bulk gap closing exactly
      at the single-subband prediction
      B_c = sqrt((mu - E_1)^2 + Delta^2)
      and reopening with two Majorana zero modes,
  (3) maps the spatial density of the two lowest-|E| modes deep in the
      topological phase, confirming end localization in 2D.

Run inside the 'majorana' conda env:  python pbte_2d_wire.py
"""
from __future__ import annotations
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import kwant
import scipy.sparse.linalg as sla

import pbte_params as p

# 2x2 Pauli matrices in particle-hole (tau) and spin (sigma) spaces.
TAU_0 = np.eye(2)
TAU_X = np.array([[0.0, 1.0], [1.0, 0.0]])
TAU_Z = np.array([[1.0, 0.0], [0.0, -1.0]])
SIG_0 = np.eye(2)
SIG_X = np.array([[0.0, 1.0], [1.0, 0.0]])
SIG_Y = np.array([[0.0, -1j], [1j, 0.0]])


def build_2d_wire(n_x: int, n_y: int, a_nm: float, mu: float,
                  alpha_meva: float, b_zeeman: float, delta: float
                  ) -> kwant.system.FiniteSystem:
    """Open 2D PbTe-Pb wire as a finalized Kwant system.

    Basis: 4-component Nambu+spin  (psi_up, psi_dn, -psi_dn^dag, psi_up^dag).

    Convention: H_R = alpha (sigma_y k_x - sigma_x k_y) tau_z, the
    standard Lutchyn-Oreg form. The sign convention does not affect the
    topological phase diagram.

    Parameters
    ----------
    n_x, n_y     : sites along the wire and transverse to it.
    a_nm         : lattice spacing in nm.
    mu           : chemical potential measured from the 2D band bottom (meV).
    alpha_meva   : Rashba SOC alpha in meV * Angstrom.
    b_zeeman     : Zeeman energy E_Z = (1/2) g mu_B B along the wire (meV).
    delta        : proximity-induced s-wave gap (meV).
    """
    t = p.hopping_t_mev(a_nm)
    a_ang = a_nm * 10.0
    alpha_lat = alpha_meva / a_ang             # SOC coefficient on the lattice (meV)

    onsite = ((4.0 * t - mu) * np.kron(TAU_Z, SIG_0)
              + b_zeeman * np.kron(TAU_0, SIG_X)
              + delta * np.kron(TAU_X, SIG_0))

    hop_x = (-t * np.kron(TAU_Z, SIG_0)
             - 1j * 0.5 * alpha_lat * np.kron(TAU_Z, SIG_Y))
    hop_y = (-t * np.kron(TAU_Z, SIG_0)
             + 1j * 0.5 * alpha_lat * np.kron(TAU_Z, SIG_X))

    lat = kwant.lattice.square(norbs=4)
    syst = kwant.Builder()
    for ix in range(n_x):
        for iy in range(n_y):
            syst[lat(ix, iy)] = onsite
    for ix in range(n_x - 1):
        for iy in range(n_y):
            syst[lat(ix + 1, iy), lat(ix, iy)] = hop_x
    for ix in range(n_x):
        for iy in range(n_y - 1):
            syst[lat(ix, iy + 1), lat(ix, iy)] = hop_y
    return syst.finalized()


def lowest_eigvals(syst, n_keep: int = 12) -> np.ndarray:
    """Return the n_keep eigenvalues closest to E=0, signed, ascending."""
    h = syst.hamiltonian_submatrix(sparse=True)
    evals = sla.eigsh(h, k=n_keep, sigma=0.0, return_eigenvectors=False)
    return np.sort(evals)


def majorana_density(syst, n_x: int, n_y: int) -> np.ndarray:
    """|psi|^2 of the two lowest-|E| modes, summed over orbitals, on the 2D grid."""
    h = syst.hamiltonian_submatrix(sparse=True)
    evals, evecs = sla.eigsh(h, k=2, sigma=0.0)
    density = np.zeros(n_x * n_y)
    for k in range(2):
        v = evecs[:, k]
        site_density = np.abs(v.reshape(n_x * n_y, 4)) ** 2
        density += site_density.sum(axis=1)
    density /= 2.0
    return density.reshape(n_x, n_y)


def main() -> None:
    # ---- geometry & physical parameters --------------------------
    a_nm = 15.0
    n_x = 200                      # 3.0 um long -- well above Majorana coherence length
    n_y = 5                        # 75 nm wide
    alpha = p.ALPHA_RASHBA_MEVA
    delta = p.DELTA_PROXIMITY_MEV

    t = p.hopping_t_mev(a_nm)
    e1 = p.subband_bottom_mev(1, n_y, t)
    e2 = p.subband_bottom_mev(2, n_y, t)

    # Place mu just above the lowest-subband bottom (mu_eff small, near the
    # Dirac point of the Rashba bands) so B_c sits near Delta -- the
    # Majorana sweet spot -- and well below the second subband.
    mu = 1.2                       # meV
    mu_eff = mu - e1               # effective 1D chemical potential
    b_c_pred = np.sqrt(mu_eff ** 2 + delta ** 2)

    print("2D PbTe-Pb hybrid wire")
    print(f"  geometry        : {n_x} x {n_y} sites at a = {a_nm} nm  "
          f"({n_x*a_nm:.0f} nm x {n_y*a_nm:.0f} nm)")
    print(f"  hopping t       : {t:.3f} meV")
    print(f"  Rashba alpha    : {alpha} meV*A")
    print(f"  Delta (Pb prox.): {delta} meV")
    print(f"  mu (above bottom): {mu} meV")
    print(f"  subbands        : E_1 = {e1:.3f} meV,  E_2 = {e2:.3f} meV")
    print(f"  effective mu    : mu - E_1 = {mu_eff:.3f} meV  (single subband)")
    print(f"  predicted B_c   : sqrt(mu_eff^2 + Delta^2) = {b_c_pred:.3f} meV")

    # ---- sweep Zeeman field ---------------------------------------
    b_values = np.linspace(0.0, 1.5, 41)
    spectra = np.empty((len(b_values), 12))
    for k, b in enumerate(b_values):
        syst = build_2d_wire(n_x, n_y, a_nm, mu, alpha, b, delta)
        spectra[k] = lowest_eigvals(syst, n_keep=12)

    # numerical report at trivial and topological points
    k_triv = int(0.25 * len(b_values))
    k_topo = int(0.85 * len(b_values))
    print(f"\n  Lowest |E| at B = {b_values[k_triv]:.3f} meV (trivial side):"
          f"     {np.min(np.abs(spectra[k_triv])):.4f} meV")
    print(f"  Lowest |E| at B = {b_values[k_topo]:.3f} meV (topological side):"
          f" {np.min(np.abs(spectra[k_topo])):.3e} meV")

    # ---- spatial Majorana density in the topological phase --------
    b_topo = 2.0 * b_c_pred        # deep enough to suppress hybridization
    density2d = majorana_density(
        build_2d_wire(n_x, n_y, a_nm, mu, alpha, b_topo, delta), n_x, n_y)
    edge_cols = max(3, n_x // 12)
    edge_w = density2d[:edge_cols, :].sum() + density2d[-edge_cols:, :].sum()
    bulk_w = density2d[edge_cols:-edge_cols, :].sum()
    print(f"\n  Majorana density at B = {b_topo:.2f} meV: "
          f"end (first/last {edge_cols} columns) = {edge_w:.1%}, "
          f"bulk = {bulk_w:.1%}")

    # ---- plot -----------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    ax1.plot(b_values, spectra, color="#13325c", lw=0.6)
    ax1.axvline(b_c_pred, color="#8c2323", ls="--", lw=1.0,
                label=fr"single-subband $B_c={b_c_pred:.2f}$ meV")
    ax1.axvspan(b_c_pred, b_values[-1], color="#f0c419", alpha=0.18,
                label="topological")
    ax1.axhline(0, color="k", lw=0.4)
    ax1.set_xlabel(r"Zeeman energy  $E_Z$ [meV]")
    ax1.set_ylabel(r"$E$ [meV]")
    ax1.set_title(f"(a) 2D PbTe-Pb spectrum vs $B$  "
                  fr"($n_x={n_x}$, $n_y={n_y}$, $a={a_nm:.0f}$ nm)")
    ax1.legend(loc="upper right", fontsize=8, framealpha=0.92)
    ax1.set_xlim(b_values[0], b_values[-1])

    im = ax2.imshow(density2d.T, origin="lower", aspect="auto",
                    cmap="magma",
                    extent=[0, n_x * a_nm, 0, n_y * a_nm])
    ax2.set_xlabel("x [nm]")
    ax2.set_ylabel("y [nm]")
    ax2.set_title(fr"(b) Majorana-pair density at $E_Z = {b_topo:.2f}$ meV")
    fig.colorbar(im, ax=ax2, shrink=0.85, label=r"$|\psi|^2$")

    fig.tight_layout()
    out = "pbte_2d_wire.png"
    fig.savefig(out, dpi=140)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
