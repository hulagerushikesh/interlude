"""Tests for the network, the training step and the speed measurement."""

import math

import pytest
import torch

from interlude import cli
from interlude.models.mlp import (
    ScoreNet,
    build_score_net,
    count_parameters,
    network_score,
    paper_parameter_count,
)
from interlude.process.schedule import VPSchedule
from interlude.seeding import generator_for
from interlude.train.bench import Trainer
from interlude.train.loop import (
    ddpm_times,
    draw_times,
    log_spaced_steps,
    noise_guess_loss,
    scales,
    train,
)


def small_net(seed: int = 0, dtype: torch.dtype = torch.float64) -> ScoreNet:
    return build_score_net(2, generator_for(seed, "test-init"), width=16, blocks=2, dtype=dtype)


def test_parameter_count_by_hand() -> None:
    # d = 8, width 128, 3 blocks; the time code has no weights:
    #   in:     8 * 128 + 128                         =   1,152
    #   blocks: 3 * (2 * (128 * 128 + 128) + 2 * 128) =  99,840
    #   out:    128 * 8 + 8                           =   1,032
    model = build_score_net(8, generator_for(0, "test-init"))
    assert count_parameters(model) == 1_152 + 99_840 + 1_032 == 102_024


@pytest.mark.parametrize("d", [1, 2, 8, 16, 50])
@pytest.mark.parametrize("width", [2, 16, 64, 128, 256])
def test_parameter_count_matches_the_paper_formula(d: int, width: int) -> None:
    """W(2d + 13) + d + 6W^2, Bonnaire et al. appendix B.1 (request R-004)."""
    model = ScoreNet(d, width=width, blocks=3)
    assert count_parameters(model) == paper_parameter_count(d, width)
    assert paper_parameter_count(8, 128) == 102_024


def test_odd_width_is_refused() -> None:
    with pytest.raises(ValueError):
        ScoreNet(8, width=127)


def test_time_enters_every_block() -> None:
    """Changing t alone changes each block's output, not only the first."""
    model = build_score_net(2, generator_for(0, "test-init"), width=16, dtype=torch.float64)
    x = torch.randn(3, 2, generator=generator_for(0, "test-x"), dtype=torch.float64)
    early, late = (torch.full((3,), t, dtype=torch.float64) for t in (0.01, 1.0))
    h = model.enter(x)
    for block in model.blocks:
        assert not torch.allclose(block(h, model.time_code(early)), block(h, model.time_code(late)))
        h = block(h, model.time_code(early))


def test_same_stream_gives_the_same_starting_weights() -> None:
    first, again, other = small_net(0), small_net(0), small_net(1)
    for a, b in zip(first.parameters(), again.parameters(), strict=True):
        assert torch.equal(a, b)
    assert any(
        not torch.equal(a, b) for a, b in zip(first.parameters(), other.parameters(), strict=True)
    )


def test_output_shape_and_precision() -> None:
    for dtype in (torch.float32, torch.float64):
        model = small_net(dtype=dtype)
        x = torch.zeros(5, 2, dtype=dtype)
        t = torch.full((5,), 0.3, dtype=dtype)
        out = model(x, t)
        assert out.shape == (5, 2) and out.dtype == dtype


def test_scales_match_the_schedule() -> None:
    schedule = VPSchedule()
    times = [1e-4, 0.05, 0.5, 3.0]
    a, s = scales(torch.tensor(times, dtype=torch.float64))
    for index, t in enumerate(times):
        assert a[index].item() == pytest.approx(schedule.a(t), rel=1e-12)
        assert s[index].item() == pytest.approx(schedule.s(t), rel=1e-12)


def test_ddpm_times_match_a_step_by_step_product() -> None:
    """t_k = -1/2 log((1 - beta_1)...(1 - beta_k)), beta rising evenly 1e-4 to 2e-2 (D-013)."""
    grid = ddpm_times()
    assert grid.shape == (1000,) and grid.dtype == torch.float64
    abar = 1.0
    expected = []
    for k in range(1000):
        beta = 1e-4 + (2e-2 - 1e-4) * k / 999
        abar *= 1.0 - beta
        expected.append(-0.5 * math.log(abar))
    assert torch.allclose(grid, torch.tensor(expected, dtype=torch.float64), rtol=1e-10, atol=0)
    assert grid[0].item() == pytest.approx(-0.5 * math.log(1 - 1e-4), rel=1e-12)
    assert bool((grid[1:] > grid[:-1]).all())
    # Sum of the betas is 1000 * (1e-4 + 2e-2) / 2 = 10.05, so the last time is
    # a little above 10.05 / 2; the schedule ends with almost no signal left.
    assert 5.0 < grid[-1].item() < 5.1
    with pytest.raises(ValueError):
        ddpm_times(beta_first=0.1, beta_last=0.01)


def test_times_are_drawn_evenly_from_the_grid() -> None:
    grid = ddpm_times()
    t = draw_times(100_000, grid, generator_for(0, "test-times"))
    assert t.dtype == torch.float64
    assert bool(torch.isin(t, grid).all())
    # Even over steps: each step is drawn about 100 times, and half the draws
    # fall in steps 1 to 500.
    counts = torch.bincount(torch.searchsorted(grid, t), minlength=1000)
    assert counts.min().item() > 50 and counts.max().item() < 150
    assert (t <= grid[499]).double().mean().item() == pytest.approx(0.5, abs=0.01)
    with pytest.raises(ValueError):
        draw_times(5, torch.tensor([]), generator_for(0, "test-times"))


def test_log_spaced_steps() -> None:
    assert log_spaced_steps(1000, 4) == [1, 10, 100, 1000]
    steps = log_spaced_steps(50, 20)
    assert steps[0] == 1 and steps[-1] == 50 and steps == sorted(set(steps))
    with pytest.raises(ValueError):
        log_spaced_steps(0, 4)


def test_loss_is_zero_for_a_perfect_guess() -> None:
    """If the model returns exactly the noise that was added, the loss is 0."""
    x0 = torch.randn(6, 2, generator=generator_for(0, "test-x0"), dtype=torch.float64)
    eps = torch.randn(6, 2, generator=generator_for(0, "test-eps"), dtype=torch.float64)
    t = torch.full((6,), 0.4, dtype=torch.float64)
    a, s = scales(t)

    class Oracle(ScoreNet):
        def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            return (x - a[:, None] * x0) / s[:, None]

    assert noise_guess_loss(Oracle(2), x0, t, eps).item() == pytest.approx(0.0, abs=1e-20)


def test_training_is_repeatable_and_lowers_the_loss() -> None:
    train_set = torch.tensor([[2.0, 0.0], [-2.0, 0.0], [0.0, 2.0]], dtype=torch.float64)

    def run() -> tuple[ScoreNet, list[float]]:
        model = small_net()
        optimiser = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
        losses: list[float] = []
        train(
            model,
            train_set,
            optimiser,
            steps=300,
            generator=generator_for(0, "test-train"),
            after_step=lambda step, loss: losses.append(loss),
        )
        return model, losses

    model, losses = run()
    model_again, losses_again = run()
    assert losses == losses_again
    for a, b in zip(model.parameters(), model_again.parameters(), strict=True):
        assert torch.equal(a, b)
    assert len(losses) == 300
    # Each loss uses fresh noise, so compare averages, not single steps.
    assert sum(losses[-50:]) / 50 < 0.8 * sum(losses[:50]) / 50


def test_training_can_resume_at_a_later_step_number() -> None:
    model = small_net()
    optimiser = torch.optim.SGD(model.parameters(), lr=0.01)
    seen: list[int] = []
    train(
        model,
        torch.zeros(4, 2, dtype=torch.float64),
        optimiser,
        steps=3,
        generator=generator_for(0, "test-resume"),
        first_step=11,
        after_step=lambda step, loss: seen.append(step),
    )
    assert seen == [11, 12, 13]


def test_network_score_is_minus_the_noise_guess_over_s() -> None:
    schedule = VPSchedule()
    model = small_net(dtype=torch.float32)
    x = torch.randn(4, 2, generator=generator_for(0, "test-score"), dtype=torch.float64)
    t = 0.3
    score = network_score(model, schedule)(x, t)
    with torch.no_grad():
        guess = model(x.float(), torch.full((4,), t, dtype=torch.float32))
    assert score.dtype == torch.float64
    assert torch.allclose(score, -guess.double() / schedule.s(t), atol=1e-12)


def test_speed_measurement_counts_steps() -> None:
    timing = Trainer(n=16, precision="single").run_for(0.2, chunk=2)
    assert timing.steps >= 2 and timing.steps % 2 == 0
    assert timing.seconds >= 0.2 and timing.steps_per_second > 0


def test_time_training_command(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["time-training", "--sizes", "16", "--seconds", "0.2"]) == 0
    printed = capsys.readouterr().out
    assert "Estimated run time" in printed and "steps per second" in printed
    assert "single" in printed and "double" in printed
