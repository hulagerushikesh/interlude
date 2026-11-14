import math

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st

from interlude.process.schedule import VPSchedule
from interlude.seeding import generator_for


@given(t=st.floats(min_value=0.0, max_value=20.0))
def test_variance_is_preserved(t: float) -> None:
    schedule = VPSchedule()
    assert schedule.a(t) ** 2 + schedule.s(t) ** 2 == pytest.approx(1.0, abs=1e-12)


def test_endpoints() -> None:
    schedule = VPSchedule()
    assert schedule.a(0.0) == 1.0 and schedule.s(0.0) == 0.0
    assert schedule.a(30.0) < 1e-12 and schedule.s(30.0) == pytest.approx(1.0)


def test_noise_scale_is_accurate_at_tiny_times() -> None:
    """For small t, s_t^2 = 1 - exp(-2t) is close to 2t - 2t^2."""
    t = 1e-9
    assert VPSchedule().s(t) ** 2 == pytest.approx(2 * t - 2 * t**2, rel=1e-9)


def test_negative_time_is_rejected() -> None:
    with pytest.raises(ValueError):
        VPSchedule().a(-0.1)


def test_noised_points_have_the_stated_mean_and_spread() -> None:
    schedule = VPSchedule()
    t = 0.7
    x0 = torch.full((100_000, 2), 3.0, dtype=torch.float64)
    xt = schedule.noise(x0, t, generator_for(2, "schedule"))
    assert xt.mean().item() == pytest.approx(schedule.a(t) * 3.0, abs=0.01)
    assert xt.std().item() == pytest.approx(schedule.s(t), abs=0.01)
    assert math.isfinite(xt.sum().item())
