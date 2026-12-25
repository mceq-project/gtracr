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
SUN = [1.0, 0.0, 0.0]


def _tracer(solver="a"):
    """Proton tracer in the dipole field with a fixed escape radius of 10 R_E."""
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
    return t


def _launch(t, rigidity, phi, direction=(1.0, 0.0, 0.0)):
    """Trace from 200 km above the equator; rigidity in GV, direction in (r, theta, phi)."""
    p = rigidity * 1e9 * ELEMENTARY_CHARGE / SPEED_OF_LIGHT
    d = p * np.asarray(direction) / np.linalg.norm(direction)
    t.evaluate(0.0, [EARTH_RADIUS + 200e3, np.pi / 2, phi, *d])
    return t.particle_escaped, np.array(t.final_sixvector)


def _final_radius(phi, magnetopause, solver="a"):
    """Final radius (R_E) of a nearly straight track (500 GV, bent by about 3 degrees), launched radially at `phi`."""
    t = _tracer(solver)
    if magnetopause:
        t.set_magnetopause(SUN, R0, ALPHA, R_CAP * EARTH_RADIUS)
    escaped, end = _launch(t, 500.0, phi)
    assert escaped
    return end[0] / EARTH_RADIUS


@pytest.mark.parametrize("solver", ["a", "r", "b"])
def test_escape_at_the_magnetopause(solver):
    """Exit at the stand-off distance sunward, at r0 2^alpha on the flank, at the cap radius tailward."""
    flank = R0 * 2**ALPHA
    assert _final_radius(0.0, False, solver) > 10.0
    assert R0 < _final_radius(0.0, True, solver) < R0 + 0.6
    assert flank < _final_radius(np.pi / 2, True, solver) < flank + 0.6
    assert R_CAP < _final_radius(np.pi, True, solver) < R_CAP + 0.6


@pytest.mark.parametrize("solver", ["a", "r", "b"])
def test_spherical_magnetopause_at_cutoff_rigidities(solver):
    """With alpha = 0 the surface is a sphere: same trajectories as with the escape radius, 2 to 30 GV."""
    outcomes = set()
    for rigidity in np.arange(2.0, 30.0, 2.0):
        for direction in ((1, 0, 0), (1, 0, 1), (1, 0, -1)):
            radius, sphere = _tracer(solver), _tracer(solver)
            sphere.set_magnetopause(SUN, 10.0, 0.0, R_CAP * EARTH_RADIUS)
            escaped, end = _launch(radius, rigidity, 0.0, direction)
            escaped_sphere, end_sphere = _launch(sphere, rigidity, 0.0, direction)
            assert escaped == escaped_sphere
            np.testing.assert_array_equal(end, end_sphere)
            outcomes.add(bool(escaped))
    assert outcomes == {True, False}


def test_magnetopause_off():
    """r0 <= 0 restores the radius criterion."""
    t = _tracer()
    t.set_magnetopause(SUN, R0, ALPHA, R_CAP * EARTH_RADIUS)
    t.set_magnetopause(SUN, 0.0, 0.0, 0.0)
    assert _launch(t, 500.0, 0.0)[1][0] > 10 * EARTH_RADIUS
