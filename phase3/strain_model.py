"""Strain-dependent PbTe parameters for piezoelectric tuning.

Bulk PbTe is centrosymmetric (rocksalt structure), so the equilibrium
Rashba spin-orbit coupling at the proximitized interface is small and
hard to tune.  An in-plane biaxial strain ε from a piezoelectric
substrate (e.g. PMN-PT) breaks the inversion symmetry in the bulk of
the PbTe layer and generates an additional Rashba term that is linear
in ε for small strain:

    alpha(eps) = alpha_0 + gamma_alpha * eps

The same strain mildly modulates the effective mass (deformation
potential) and shifts the chemical potential reference (changes the
band edge through the hydrostatic deformation potential a_g).  The
proximity-induced gap Delta is approximately strain-independent in
first approximation because it is set by the bulk Pb gap and the
interface transparency.

Reference (zero-strain) values are pulled from phase2/pbte_params.py so
the Phase 3 model degenerates to the Phase 2 model when eps = 0.
"""
from __future__ import annotations
import sys
from pathlib import Path

# Reach the Phase 2 reference parameters
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase2"))
import pbte_params as p  # noqa: E402

# ---------- strain-coupling constants ------------------------------
# Order-of-magnitude estimates for piezo-substrate strain on (111) PbTe.
# These are the parameters to refine against DFT once the framework is in
# place; the qualitative behaviour (linear-in-eps Rashba enhancement) is
# generic.
GAMMA_ALPHA = 5000.0   # meV * Angstrom per unit strain
                       # ( = 50 meV*A per percent strain -- conservative )
BETA_MASS = -0.5       # dimensionless: m*(eps) = m*_ref * (1 + beta_mass * eps)
GAMMA_DELTA = 0.0      # proximity gap independent of eps in first approximation

# Achievable in-plane strain from a PMN-PT substrate:
STRAIN_RANGE = (-0.01, 0.01)   # +/- 1 %, dimensionless


# ---------- strain-dependent parameter functions -------------------
def alpha_strain(epsilon: float) -> float:
    """Rashba SOC alpha(eps) in meV*Angstrom under strain eps.

    Parameters
    ----------
    epsilon : in-plane biaxial strain (dimensionless; e.g. 0.005 = 0.5 %).
    """
    return p.ALPHA_RASHBA_MEVA + GAMMA_ALPHA * epsilon


def m_eff_strain(epsilon: float) -> float:
    """Effective mass m*/m_e under strain eps."""
    return p.M_EFF * (1.0 + BETA_MASS * epsilon)


def delta_strain(epsilon: float) -> float:
    """Proximity gap Delta(eps) in meV (constant in lowest-order model)."""
    return p.DELTA_PROXIMITY_MEV + GAMMA_DELTA * epsilon


def hopping_t_mev_strain(epsilon: float, a_nm: float) -> float:
    """Lattice hopping t(eps) in meV at spacing a_nm, with eps-dependent mass."""
    return p.hopping_t_mev(a_nm, m_eff=m_eff_strain(epsilon))


if __name__ == "__main__":
    print("Strain-dependent PbTe parameters")
    print(f"  reference alpha_0 = {p.ALPHA_RASHBA_MEVA} meV*A")
    print(f"  reference m*/m_e  = {p.M_EFF}")
    print(f"  reference Delta   = {p.DELTA_PROXIMITY_MEV} meV")
    print(f"  gamma_alpha       = {GAMMA_ALPHA} meV*A per unit strain")
    print(f"                    ( = {GAMMA_ALPHA/100:.1f} meV*A per % strain)")
    print(f"  beta_mass         = {BETA_MASS}")
    print()
    print("  eps [%]      alpha [meV*A]    m*/m_e     Delta [meV]")
    for eps in (-1.0, -0.5, 0.0, 0.5, 1.0):
        e = eps / 100.0
        print(f"  {eps:+5.1f}        {alpha_strain(e):8.2f}        "
              f"{m_eff_strain(e):.4f}     {delta_strain(e):.3f}")
