"""Magnetopause escape of the C++ tracer (TrajectoryTracer.set_magnetopause)."""

from pathlib import Path

import numpy as np
import pytest

import gtracr
from gtracr._libgtracr import TrajectoryTracer
from gtracr.constants import (
    EARTH_RADIUS,
    ELEMENTARY_CHARGE,
    KG_PER_GEVC2,
    SPEED_OF_LIGHT,
)

DATA = str(Path(gtracr.__file__).parent / "data")
MASS = 0.938272 * KG_PER_GEVC2
R0, ALPHA, R_CAP = 4.0, 0.58, 30.0


def _final_radius(direction, magnetopause, solver="a"):
    """Final radius (R_E) of a 500 GV proton launched radially from the equator along `direction`."""
    t = TrajectoryTracer(
        ELEMENTARY_CHARGE,
        MASS,
        100e3,
        10 * EARTH_RADIUS,
        1e-5,
        100000,
        "d",
        (DATA, 2024.0),
        solver,
    )
    t.set_escape_scaling(0.0, 0.0)
    if magnetopause:
        t.set_magnetopause([1.0, 0.0, 0.0], R0, ALPHA, R_CAP * EARTH_RADIUS)
    p = 500e9 * ELEMENTARY_CHARGE / SPEED_OF_LIGHT
    phi = 0.0 if direction == "sun" else np.pi
    t.evaluate(0.0, [EARTH_RADIUS + 200e3, np.pi / 2, phi, p, 0.0, 0.0])
    assert t.particle_escaped
    return t.final_sixvector[0] / EARTH_RADIUS


@pytest.mark.parametrize("solver", ["a", "r", "b"])
def test_escape_at_the_magnetopause(solver):
    """Sunward the particle leaves at the stand-off distance, tailward at the cap radius."""
    assert _final_radius("sun", False, solver) > 10.0
    assert R0 < _final_radius("sun", True, solver) < R0 + 0.6
    assert R_CAP < _final_radius("tail", True, solver) < R_CAP + 0.6


def test_magnetopause_off():
    """r0 <= 0 restores the radius criterion."""
    t = TrajectoryTracer(
        ELEMENTARY_CHARGE,
        MASS,
        100e3,
        10 * EARTH_RADIUS,
        1e-5,
        100000,
        "d",
        (DATA, 2024.0),
        "a",
    )
    t.set_escape_scaling(0.0, 0.0)
    t.set_magnetopause([1.0, 0.0, 0.0], R0, ALPHA, R_CAP * EARTH_RADIUS)
    t.set_magnetopause([1.0, 0.0, 0.0], 0.0, 0.0, 0.0)
    p = 500e9 * ELEMENTARY_CHARGE / SPEED_OF_LIGHT
    t.evaluate(0.0, [EARTH_RADIUS + 200e3, np.pi / 2, 0.0, p, 0.0, 0.0])
    assert t.final_sixvector[0] > 10 * EARTH_RADIUS
