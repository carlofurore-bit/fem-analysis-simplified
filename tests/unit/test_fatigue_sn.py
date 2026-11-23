"""S-N fatigue evaluator tests.

Pin behaviours of:
- Mean-stress corrections (Goodman / Soderberg / Gerber / none)
- Compressive mean clamped to zero
- Endurance limit produces inf life
- Inverse S-N lookup matches the curve
- Signed von Mises sign agrees with principal stress sign
"""

import numpy as np
import pytest

from femas.analysis.fatigue.sn import (
    SNResult,
    evaluate_sn,
    signed_von_mises,
)
from femas.materials.fatigue_data import SNCurve
from femas.materials.isotropic import IsotropicMaterial


@pytest.fixture
def steel():
    return IsotropicMaterial(
        id="s",
        name="S",
        E=210e9,
        nu=0.3,
        rho=7850,
        sigma_y=300e6,
        sigma_u=500e6,
        sn_curve=SNCurve(
            N=[1e3, 1e6],
            sigma_a=[450e6, 250e6],
            endurance_limit=250e6,
        ),
    )


def test_zero_mean_just_uses_curve(steel):
    sa = np.array([250e6])
    res = evaluate_sn(sa, sigma_m=0.0, material=steel, correction="none")
    # σ_a = 250 MPa, exactly at the endurance limit / 1e6 knot
    assert res.cycles_to_failure[0] >= 1e6 - 1
    assert res.infinite_life[0]


def test_goodman_increases_required_amplitude(steel):
    """At σ_m = σ_u/2 = 250 MPa, Goodman doubles the equivalent amplitude."""
    sa = np.array([100e6])
    sm = np.array([250e6])
    res = evaluate_sn(sa, sigma_m=sm, material=steel, correction="goodman")
    assert res.sigma_a_equivalent[0] == pytest.approx(200e6, rel=1e-9)


def test_soderberg_uses_yield(steel):
    """At σ_m = σ_y/2 = 150 MPa, Soderberg doubles the equivalent amplitude."""
    sa = np.array([100e6])
    sm = np.array([150e6])
    res = evaluate_sn(sa, sigma_m=sm, material=steel, correction="soderberg")
    assert res.sigma_a_equivalent[0] == pytest.approx(200e6, rel=1e-9)


def test_gerber_quadratic(steel):
    """At σ_m = σ_u/2 = 250 MPa, Gerber gives σ_a_eq = σ_a / (1 - 0.25) = σ_a * 4/3."""
    sa = np.array([90e6])
    sm = np.array([250e6])
    res = evaluate_sn(sa, sigma_m=sm, material=steel, correction="gerber")
    assert res.sigma_a_equivalent[0] == pytest.approx(120e6, rel=1e-9)


def test_compressive_mean_clamped(steel):
    """Compressive mean must NOT extend life — clamped to zero."""
    sa = np.array([200e6])
    res_neg = evaluate_sn(sa, sigma_m=-200e6, material=steel, correction="goodman")
    res_zero = evaluate_sn(sa, sigma_m=0.0, material=steel, correction="goodman")
    assert res_neg.sigma_a_equivalent[0] == pytest.approx(res_zero.sigma_a_equivalent[0])


def test_above_yield_clamped(steel):
    """As σ_m approaches σ_u, Goodman blows up. We require σ_a_eq finite (capped,
    not NaN/inf) and cycles_to_failure ≤ the curve's lowest knot (≤ 1e3 here).
    The S-N curve clamps below its range rather than extrapolating, so the
    finite life lands at the lower knot — which is conservative for the user."""
    sa = np.array([100e6])
    sm = np.array([499e6])
    res = evaluate_sn(sa, sigma_m=sm, material=steel, correction="goodman")
    assert np.isfinite(res.sigma_a_equivalent[0])
    assert res.sigma_a_equivalent[0] > 1e9  # ~50 GPa equivalent, way above the curve
    assert res.cycles_to_failure[0] <= 1e3 + 1  # capped at curve lower knot


def test_safety_factor_at_design_N(steel):
    """SF = σ_allowable(N=1e6) / σ_a_eq. With σ_a = 125, σ_m = 0 → SF = 250/125 = 2."""
    sa = np.array([125e6])
    res = evaluate_sn(sa, sigma_m=0.0, material=steel, correction="none", design_N=1e6)
    assert res.safety_factor[0] == pytest.approx(2.0, rel=1e-9)


def test_missing_sn_curve_raises():
    mat = IsotropicMaterial(id="x", name="x", E=1, nu=0.3, rho=1)
    with pytest.raises(ValueError):
        evaluate_sn(np.array([1.0]), 0.0, mat)


def test_signed_von_mises_uniaxial_tension():
    """Uniaxial tension σxx=100, others 0 → signed vM = +100."""
    s = np.array([[100e6, 0, 0, 0, 0, 0]])
    out = signed_von_mises(s)
    assert out[0] == pytest.approx(100e6, rel=1e-6)


def test_signed_von_mises_uniaxial_compression():
    """Uniaxial compression σxx=-100, others 0 → signed vM = -100."""
    s = np.array([[-100e6, 0, 0, 0, 0, 0]])
    out = signed_von_mises(s)
    assert out[0] == pytest.approx(-100e6, rel=1e-6)


def test_signed_von_mises_pure_shear():
    """Pure shear σxy=100 → vM = sqrt(3)*100. Sign depends on principals; |out| = sqrt(3)*100."""
    s = np.array([[0, 0, 0, 100e6, 0, 0]])
    out = signed_von_mises(s)
    assert abs(out[0]) == pytest.approx(np.sqrt(3) * 100e6, rel=1e-6)
