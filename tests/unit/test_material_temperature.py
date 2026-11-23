"""Tests for IsotropicMaterial temperature dependence.

Verifies the linear knockdown formula and the polymer Tg-collapse behaviour
against the cited engineering coefficients (ASME II-D for steel, Eurocode 9
for aluminium, etc.).
"""

import pytest

from femas.materials.isotropic import IsotropicMaterial
from femas.materials.library import MaterialLibrary


def test_room_temperature_returns_reference():
    """At T_ref, E_at and sigma_y_at return the reference values exactly."""
    m = IsotropicMaterial(
        E=200e9, nu=0.3, rho=7850, sigma_y=250e6,
        T_ref_K=293.15, E_alpha_per_K=-3e-4, sigma_y_alpha_per_K=-5e-4,
    )
    assert m.E_at(293.15) == pytest.approx(200e9)
    assert m.sigma_y_at(293.15) == pytest.approx(250e6)


def test_none_temperature_passthrough():
    """T_K=None must leave the material untouched (back-compat with load cases
    that don't set a temperature)."""
    m = IsotropicMaterial(E=200e9, sigma_y=250e6, E_alpha_per_K=-3e-4)
    assert m.E_at(None) == 200e9
    assert m.sigma_y_at(None) == 250e6
    assert m.at_temperature(None) is m


def test_steel_linear_knockdown_400C():
    """AISI-style carbon steel with alpha=-3.4e-4: E(400°C) ≈ 0.87 × E(20°C).

    Verifies that 400°C = 673.15 K, ΔT = 380 K, factor = 1 - 3.4e-4 × 380 = 0.8708.
    """
    m = IsotropicMaterial(
        E=205e9, nu=0.29, rho=7870, sigma_y=370e6,
        T_ref_K=293.15, E_alpha_per_K=-3.4e-4, sigma_y_alpha_per_K=-5.5e-4,
    )
    E_400C = m.E_at(673.15)
    expected = 205e9 * (1.0 - 3.4e-4 * 380.0)
    assert E_400C == pytest.approx(expected, rel=1e-6)
    # And the at_temperature() copy has the right E
    m_hot = m.at_temperature(673.15)
    assert m_hot.E == pytest.approx(expected, rel=1e-6)
    # The hot material's OWN alpha should be 0 so downstream code doesn't
    # double-apply the knockdown
    assert m_hot.E_alpha_per_K == 0.0


def test_aluminum_steeper_knockdown():
    """Aluminum 6061-T6 (alpha=-8.5e-4) drops faster than steel."""
    al = IsotropicMaterial(
        E=68.9e9, T_ref_K=293.15, E_alpha_per_K=-8.5e-4,
    )
    st = IsotropicMaterial(
        E=205e9, T_ref_K=293.15, E_alpha_per_K=-3.4e-4,
    )
    # At 200 °C (= 473.15 K, ΔT = 180 K):
    al_ratio = al.E_at(473.15) / al.E
    st_ratio = st.E_at(473.15) / st.E
    # Al drops more than steel
    assert al_ratio < st_ratio
    # Roughly: Al ≈ 0.847 × E0;  Steel ≈ 0.939 × E0
    assert al_ratio == pytest.approx(1 - 8.5e-4 * 180, rel=1e-6)
    assert st_ratio == pytest.approx(1 - 3.4e-4 * 180, rel=1e-6)


def test_polymer_below_Tg_uses_linear_knockdown():
    """PLA with Tg=60°C — at 40°C (still below Tg) we should see only the
    linear part."""
    pla = IsotropicMaterial(
        E=3.5e9, nu=0.36, T_ref_K=293.15,
        E_alpha_per_K=-2.0e-3,
        glass_transition_K=333.15,
        polymer_above_Tg_factor=0.05,
    )
    # 40 °C = 313.15 K, ΔT = 20 K, factor = 1 - 2e-3*20 = 0.96
    assert pla.E_at(313.15) == pytest.approx(3.5e9 * 0.96, rel=1e-6)


def test_polymer_above_Tg_collapses():
    """PLA above Tg=60°C: E drops by ~95% (rubbery plateau factor 0.05)."""
    pla = IsotropicMaterial(
        E=3.5e9, T_ref_K=293.15,
        E_alpha_per_K=-2.0e-3,
        glass_transition_K=333.15,
        polymer_above_Tg_factor=0.05,
    )
    # 80 °C = 353.15 K > Tg=333.15, ΔT = 60 K
    # First the linear knockdown: 3.5e9 * (1 - 2e-3*60) = 3.5e9 * 0.88 = 3.08e9
    # Then ×0.05 above Tg: 3.08e9 * 0.05 = 1.54e8
    E_hot = pla.E_at(353.15)
    expected = 3.5e9 * (1 - 2.0e-3 * 60) * 0.05
    assert E_hot == pytest.approx(expected, rel=1e-6)
    # Confirm the magnitude is small (rubbery)
    assert E_hot < 0.1 * pla.E


def test_at_temperature_preserves_nu_rho_alpha():
    """The temperature-adjusted material keeps nu, rho, thermal alpha, and
    fatigue/creep params unchanged. Only E and sigma_y vary with T."""
    m = IsotropicMaterial(
        E=205e9, nu=0.29, rho=7850, sigma_y=370e6,
        alpha=11.7e-6, k_thermal=51, cp=486,
        E_alpha_per_K=-3.4e-4,
    )
    m_hot = m.at_temperature(673.15)
    assert m_hot.nu == m.nu
    assert m_hot.rho == m.rho
    assert m_hot.alpha == m.alpha
    assert m_hot.k_thermal == m.k_thermal
    assert m_hot.cp == m.cp


def test_E_floor_prevents_zero_at_extreme_T():
    """At an extreme T_K (e.g. T much greater than 1/|alpha|), the linear
    formula could produce negative E. The implementation floors at 1% of
    the reference E to keep the solver well-posed."""
    m = IsotropicMaterial(E=200e9, T_ref_K=293.15, E_alpha_per_K=-1e-3)
    # T = 2000 K, ΔT = 1707 K, raw formula gives 1 - 1e-3 * 1707 = -0.707
    # but we floor at 0.01
    E_extreme = m.E_at(2000.0)
    assert E_extreme == pytest.approx(0.01 * 200e9)


def test_library_steel_1018_has_knockdown_coefficients():
    """Confirm the library entry for AISI 1018 ships with the expected
    ASME-II-D-based alphas."""
    lib = MaterialLibrary()
    mats = {m.id: m for m in lib.all()}
    assert "steel_1018" in mats
    s = mats["steel_1018"]
    assert s.E_alpha_per_K == pytest.approx(-3.4e-4)
    assert s.sigma_y_alpha_per_K == pytest.approx(-5.5e-4)


def test_library_pla_has_tg_and_collapse():
    """PLA library entry must carry Tg ≈ 60°C and a low rubbery-plateau factor."""
    lib = MaterialLibrary()
    mats = {m.id: m for m in lib.all()}
    assert "pla" in mats
    pla = mats["pla"]
    assert pla.glass_transition_K is not None
    assert pla.glass_transition_K == pytest.approx(333.15, rel=1e-3)
    assert pla.polymer_above_Tg_factor <= 0.1


def test_pla_above_melting_point_raises():
    """The whole reason this feature exists: PLA at 250°C is a viscous liquid.
    Tm for PLA ≈ 160 °C. The user asked: 'spinning my fan in PLA at 250 °C,
    at 3000 rpm, gets me 30 μm?' — the answer must be 'no, the analysis
    refuses to run because the polymer is melted'."""
    lib = MaterialLibrary()
    mats = {m.id: m for m in lib.all()}
    pla = mats["pla"]
    assert pla.melting_temperature_K is not None
    assert pla.melting_temperature_K == pytest.approx(433.15, rel=1e-3)
    # T=250°C = 523.15 K, well above Tm=160°C
    with pytest.raises(ValueError, match="(?i)melting"):
        pla.E_at(523.15)
    with pytest.raises(ValueError, match="(?i)melting"):
        pla.at_temperature(523.15)


def test_pla_at_just_below_Tm_still_works():
    """At T = Tm − ε, the analysis must still run (just with very low E).
    PLA at 150°C is hot but technically still semi-solid; we let it through."""
    lib = MaterialLibrary()
    mats = {m.id: m for m in lib.all()}
    pla = mats["pla"]
    # Tm = 160°C, so 150°C should pass
    E_150C = pla.E_at(423.15)
    assert E_150C > 0
    # Should be very low: well above Tg, so ×0.05 collapse + linear knockdown
    # ≈ 3.5e9 × (1 − 2e-3 × 130) × 0.05 = 3.5e9 × 0.74 × 0.05 ≈ 130 MPa
    # But floored at 1% of reference = 35 MPa. Whichever wins is fine.
    assert E_150C < 0.2 * pla.E      # well below glassy modulus


def test_metals_have_no_Tm_so_high_T_still_evaluates():
    """Steels in the library don't carry Tm — at e.g. 800°C the linear
    knockdown applies (clamped at 1% of reference), no exception."""
    lib = MaterialLibrary()
    mats = {m.id: m for m in lib.all()}
    s = mats["steel_1018"]
    assert s.melting_temperature_K is None
    # 800 °C = 1073.15 K
    E_hot = s.E_at(1073.15)
    assert E_hot > 0    # no exception, just very low
    assert E_hot <= s.E
