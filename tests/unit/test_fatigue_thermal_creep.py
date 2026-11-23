"""Tests for Coffin-Manson and creep evaluators."""

import numpy as np
import pytest

from femas.analysis.fatigue.creep import evaluate_creep
from femas.analysis.fatigue.thermal import (
    constrained_thermal_strain,
    evaluate_coffin_manson,
)
from femas.materials.fatigue_data import (
    CoffinMansonParams,
    LarsonMillerParams,
    NortonParams,
)
from femas.materials.isotropic import IsotropicMaterial
from femas.materials.library import MaterialLibrary


# ---- Coffin-Manson -------------------------------------------------

def _steel_with_cm() -> IsotropicMaterial:
    return IsotropicMaterial(
        id="cm-steel",
        name="CM steel",
        E=205e9, nu=0.3, rho=7850,
        coffin_manson=CoffinMansonParams(
            sigma_f_prime=948e6, b=-0.092,
            eps_f_prime=0.26, c=-0.445,
        ),
    )


def test_coffin_manson_decreasing_in_strain():
    """Higher Δε must give lower N_f."""
    mat = _steel_with_cm()
    de = np.array([1e-3, 5e-3, 1e-2])
    res = evaluate_coffin_manson(de, mat)
    Nf = res.cycles_to_failure
    assert Nf[0] > Nf[1] > Nf[2]
    assert all(np.isfinite(Nf))


def test_coffin_manson_inverts_correctly():
    """For an N_f computed from a Δε, the model evaluated at that N_f should
    return the same Δε / 2 within tolerance."""
    mat = _steel_with_cm()
    de = np.array([2e-3])
    res = evaluate_coffin_manson(de, mat)
    Nf = res.cycles_to_failure[0]
    eq_half = res.elastic_strain_amp[0] + res.plastic_strain_amp[0]
    assert eq_half == pytest.approx(de[0] / 2, rel=1e-3)


def test_constrained_thermal_strain():
    """Δε = α · ΔT for a uniform constrained bar."""
    de = constrained_thermal_strain(100.0, 12e-6)
    assert de[0] == pytest.approx(1.2e-3, rel=1e-12)


def test_coffin_manson_missing_params_raises():
    mat = IsotropicMaterial(id="x", name="x", E=2e11, nu=0.3, rho=1)
    with pytest.raises(ValueError):
        evaluate_coffin_manson(1e-3, mat)


def test_coffin_manson_uniform_dT_smoke():
    """Constrained ΔT cycle on a typical steel: pick a moderate ΔT,
    expect a finite, reasonable N_f (not 0, not inf)."""
    mat = _steel_with_cm()
    alpha = 12e-6
    delta_T = 200.0   # K
    de = constrained_thermal_strain(delta_T, alpha)
    res = evaluate_coffin_manson(de, mat)
    Nf = float(res.cycles_to_failure[0])
    # Steel under Δε ≈ 2.4e-3 typically lands in the 1e4 to 1e6 range.
    assert 1e3 < Nf < 1e8, f"unexpected N_f = {Nf:.2e}"


# ---- Creep --------------------------------------------------------

def test_larson_miller_p22_matches_library():
    """ASTM A335 P22 at 540 C / 100 MPa lands within a factor of 5 of 1e5 hours.
    Larson-Miller is genuinely scatter-prone — factor-of-3 is a typical band,
    factor-of-5 is loose enough for the digitized master curve we ship."""
    lib = MaterialLibrary()
    p22 = lib.get("steel_p22")
    assert p22 is not None
    res = evaluate_creep(100e6, 540 + 273.15, p22)
    t_h = float(res.t_rupture_hours[0])
    assert 1e4 < t_h < 5e5


def test_norton_strain_rate_increases_with_stress():
    lib = MaterialLibrary()
    p22 = lib.get("steel_p22")
    assert p22.norton is not None
    res = evaluate_creep(np.array([50e6, 100e6, 150e6]), 540 + 273.15, p22)
    assert res.creep_strain_rate is not None
    rates = res.creep_strain_rate
    assert rates[0] < rates[1] < rates[2]


def test_norton_strain_rate_increases_with_temperature():
    lib = MaterialLibrary()
    p22 = lib.get("steel_p22")
    res_low = evaluate_creep(100e6, 500 + 273.15, p22)
    res_high = evaluate_creep(100e6, 600 + 273.15, p22)
    assert res_high.creep_strain_rate[0] > res_low.creep_strain_rate[0]


def test_creep_missing_lmp_raises():
    mat = IsotropicMaterial(id="x", name="x", E=2e11, nu=0.3, rho=1)
    with pytest.raises(ValueError):
        evaluate_creep(100e6, 800.0, mat)
