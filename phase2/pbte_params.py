"""Physical parameters for PbTe used throughout Phase 2.

Values from:
  - Cao et al., "Numerical study of PbTe-Pb hybrid nanowires for
    engineering Majorana zero modes," Phys. Rev. B 105, 085424 (2022).
  - Wang et al., "Robust zero modes in PbTe-Pb hybrid nanowires,"
    arXiv:2502.07477 (2025).
  - Madelung, "Semiconductors: Data Handbook" (3rd ed., 2004) -- PbTe
    L-valley effective masses and dielectric constants.

PbTe is a IV-VI rocksalt semiconductor with conduction-band minima at
the four L points of the Brillouin zone. Each L-valley has an
anisotropic effective-mass tensor (longitudinal m_L ~ 0.31 m_e along
the [111] direction, transverse m_T ~ 0.024 m_e perpendicular).

For a thin film / nanowire grown on (111) PbTe, transverse-to-the-wire
transport is governed by the *transverse* L-valley mass; the value used
here as a single representative in-plane effective mass is a slightly
heavier averaged value typical of confined samples reported in the
literature.
"""
from __future__ import annotations

# ---------- fundamental constants (SI) -----------------------------
HBAR_JS = 1.054571817e-34         # hbar in J*s
ME_KG = 9.1093837015e-31          # bare electron mass in kg
MEV_J = 1.602176634e-22           # 1 meV in J

# ---------- PbTe band parameters -----------------------------------
M_EFF = 0.05                      # m* / m_e, in-plane (transverse L-valley, averaged)
G_FACTOR = 50.0                   # effective Lande g (very large in PbTe)
BANDGAP_MEV = 190.0               # E_g ~ 0.19 eV at T = 4 K
EPS_INF = 33.0                    # high-frequency dielectric constant
EPS_STATIC = 400.0                # static dielectric constant (large -> good screening)
LATTICE_A0_ANG = 6.46             # rocksalt lattice parameter, Angstrom

# ---------- proximity / SOC scales (representative) ----------------
ALPHA_RASHBA_MEVA = 100.0         # Rashba alpha in meV * Angstrom
DELTA_PROXIMITY_MEV = 0.3         # Pb-induced s-wave gap on PbTe

# ---------- Zeeman conversion --------------------------------------
BOHR_MAGNETON_MEV_PER_T = 5.7883818012e-2   # mu_B in meV / T


def hopping_t_mev(a_nm: float, m_eff: float = M_EFF) -> float:
    """Nearest-neighbour hopping  t = hbar^2 / (2 m* a^2)  in meV.

    The continuum kinetic operator p^2 / (2 m*) maps onto a square
    lattice with on-site +4t and off-site -t in each direction.

    Parameters
    ----------
    a_nm : tight-binding lattice spacing in nm.
    m_eff: effective mass in units of the bare electron mass.
    """
    a_m = a_nm * 1.0e-9
    t_j = HBAR_JS ** 2 / (2.0 * m_eff * ME_KG * a_m ** 2)
    return t_j / MEV_J


def zeeman_from_field_t(b_tesla: float, g: float = G_FACTOR) -> float:
    """E_Z = (1/2) g mu_B B  in meV."""
    return 0.5 * g * BOHR_MAGNETON_MEV_PER_T * b_tesla


def subband_bottom_mev(n: int, n_y: int, t_mev: float) -> float:
    """n-th transverse-subband bottom for a hard-wall wire of n_y sites.

    Hard walls at iy = -1 and iy = n_y, so allowed wavevectors are
    k_y a = n pi / (n_y + 1) for n = 1, 2, ...  The dispersion is
    E_n = 2 t (1 - cos(k_y a))  measured from the 2D band bottom.
    """
    import math
    return 2.0 * t_mev * (1.0 - math.cos(n * math.pi / (n_y + 1)))


if __name__ == "__main__":
    print("PbTe single-L-valley effective-mass parameters")
    print(f"  m*/m_e            = {M_EFF}")
    print(f"  g factor          = {G_FACTOR}")
    print(f"  bandgap           = {BANDGAP_MEV} meV")
    print(f"  eps_static        = {EPS_STATIC}  (eps_inf = {EPS_INF})")
    print(f"  Rashba alpha      = {ALPHA_RASHBA_MEVA} meV*Angstrom")
    print(f"  Delta (Pb prox.)  = {DELTA_PROXIMITY_MEV} meV")
    print()
    print("Derived lattice scales:")
    for a in (5.0, 10.0, 15.0, 20.0):
        t = hopping_t_mev(a)
        print(f"  a = {a:5.1f} nm  ->  t = {t:7.3f} meV")
    print()
    print("Zeeman from real magnetic field:")
    for b in (0.05, 0.1, 0.2, 0.5, 1.0):
        print(f"  B = {b:5.2f} T   ->  E_Z = {zeeman_from_field_t(b):.3f} meV")
    print()
    print("Lowest transverse subbands for n_y = 5 at a = 15 nm:")
    t = hopping_t_mev(15.0)
    for n in (1, 2, 3):
        print(f"  E_{n} = {subband_bottom_mev(n, 5, t):.3f} meV "
              "(above 2D band bottom)")
