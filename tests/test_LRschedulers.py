"""Tests for schedulers."""

import pytest
import warnings
import numpy as np
import torch
from torch.optim import SGD
from yoke.lr_schedulers import (
    power_decay_lr_calc,
    cos_decay_lr_calc,
    warmup_to_constant_lr,
    WarmUpPowerDecayScheduler,
    CosineWithWarmupScheduler,
    ConstantWithWarmupScheduler,
)


@pytest.fixture
def optimizer() -> SGD:
    """Fixture for creating a simple optimizer."""
    model = torch.nn.Linear(10, 1)
    return SGD(model.parameters(), lr=0.1)


def test_power_decay_lr_calc() -> None:
    """Test power_decay_lr_calc function."""
    step = 500
    anchor_lr = 0.001
    decay_power = 0.5
    warmup_steps = 1000
    dim_embed = 128

    lr = power_decay_lr_calc(
        step=step,
        anchor_lr=anchor_lr,
        decay_power=decay_power,
        warmup_steps=warmup_steps,
        dim_embed=dim_embed,
    )

    assert isinstance(lr, float)
    assert lr > 0
    assert lr <= anchor_lr


def test_cos_decay_lr_calc() -> None:
    """Test cos_decay_lr_calc function."""
    step = 700
    anchor_lr = 0.001
    warmup_steps = 100
    terminal_steps = 1000
    min_fraction = 0.1
    num_cycles = 0.5

    lr = cos_decay_lr_calc(
        step=step,
        anchor_lr=anchor_lr,
        warmup_steps=warmup_steps,
        terminal_steps=terminal_steps,
        min_fraction=min_fraction,
        num_cycles=num_cycles,
    )

    assert isinstance(lr, float)
    assert lr >= anchor_lr * min_fraction
    assert lr <= anchor_lr


def test_warmup_to_constant_lr() -> None:
    """Test warmup_to_constant_lr function."""
    step = 50
    warmup_steps = 100
    lr_constant = 0.001

    lr = warmup_to_constant_lr(
        step=step,
        warmup_steps=warmup_steps,
        lr_constant=lr_constant,
    )

    assert isinstance(lr, float)
    assert lr >= 0
    assert lr <= lr_constant


def test_warm_up_power_decay_scheduler(optimizer: SGD) -> None:
    """Test WarmUpPowerDecayScheduler."""
    scheduler = WarmUpPowerDecayScheduler(
        optimizer=optimizer,
        anchor_lr=0.001,
        decay_power=0.5,
        warmup_steps=100,
        dim_embed=4,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        for step in range(1000):
            scheduler.step()
            lr = scheduler.get_last_lr()[0]
            assert lr <= 0.001 / np.power(4, 0.5)


def test_cosine_with_warmup_scheduler(optimizer: SGD) -> None:
    """Test CosineWithWarmupScheduler."""
    scheduler = CosineWithWarmupScheduler(
        optimizer=optimizer,
        anchor_lr=0.001,
        terminal_steps=1000,
        warmup_steps=100,
        num_cycles=0.5,
        min_fraction=0.1,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        for step in range(1000):
            scheduler.step()
            lr = scheduler.get_last_lr()[0]
            if step < 100:
                assert lr <= 0.001
            else:
                assert lr >= 0.001 * 0.1


def test_constant_with_warmup_scheduler(optimizer: SGD) -> None:
    """Test ConstantWithWarmupScheduler."""
    scheduler = ConstantWithWarmupScheduler(
        optimizer=optimizer,
        lr_constant=0.001,
        warmup_steps=100,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        for step in range(200):
            scheduler.step()
            lr = scheduler.get_last_lr()[0]
            assert lr > 0
            if step < 100:
                assert lr <= 0.001
            else:
                assert lr == 0.001


# ---------------------------------------------------------------------------
# Continuation: a scheduler rebuilt from a checkpoint must follow the same LR
# trajectory as an uninterrupted one (regression test for the warmup-restart
# bug, see dev_plans/lr_scheduler_continuation_bug.md).
# ---------------------------------------------------------------------------
_N_STEPS = 50
_SCHEDULER_CASES = {
    "power_decay": (
        WarmUpPowerDecayScheduler,
        {"anchor_lr": 1e-3, "decay_power": 0.5, "warmup_steps": 10, "dim_embed": 4},
        lambda step: power_decay_lr_calc(
            step=step, anchor_lr=1e-3, decay_power=0.5, warmup_steps=10, dim_embed=4
        ),
    ),
    "cosine": (
        CosineWithWarmupScheduler,
        {
            "anchor_lr": 1e-3,
            "terminal_steps": _N_STEPS,
            "warmup_steps": 10,
            "num_cycles": 0.5,
            "min_fraction": 0.1,
        },
        lambda step: cos_decay_lr_calc(
            step=step,
            anchor_lr=1e-3,
            warmup_steps=10,
            terminal_steps=_N_STEPS,
            min_fraction=0.1,
            num_cycles=0.5,
        ),
    ),
    "constant": (
        ConstantWithWarmupScheduler,
        {"warmup_steps": 10, "lr_constant": 1e-3},
        lambda step: warmup_to_constant_lr(step=step, warmup_steps=10, lr_constant=1e-3),
    ),
}


def _step_and_record(
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    n_steps: int,
) -> list[float]:
    """Step optimizer then scheduler ``n_steps`` times, recording the LR used.

    The LR is recorded *before* each step, i.e. the LR the optimizer step
    actually uses, so the list starts with the scheduler's construction LR.
    """
    lrs = []
    for _ in range(n_steps):
        lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    return lrs


@pytest.mark.parametrize("case", sorted(_SCHEDULER_CASES))
def test_scheduler_fresh_run_matches_lr_calc(case: str) -> None:
    """A fresh scheduler's LR at its k-th step equals the calc fn at step k+1.

    This pins fresh-run behavior to the original ``_step_count``-based values.
    """
    sched_class, kwargs, lr_calc = _SCHEDULER_CASES[case]
    model = torch.nn.Linear(2, 2)
    opt = SGD(model.parameters(), lr=0.1)
    lrs = _step_and_record(opt, sched_class(opt, **kwargs), _N_STEPS)

    expected = [lr_calc(step) for step in range(1, _N_STEPS + 1)]
    assert lrs == pytest.approx(expected)


@pytest.mark.parametrize("case", sorted(_SCHEDULER_CASES))
@pytest.mark.parametrize("k", [5, 30])  # inside the warmup, inside the decay
def test_scheduler_continuation_matches_uninterrupted(case: str, k: int) -> None:
    """Rebuilding at step k (``last_epoch=k-1``) continues the same LR sequence."""
    sched_class, kwargs, _ = _SCHEDULER_CASES[case]
    model = torch.nn.Linear(2, 2)

    # Uninterrupted reference run.
    opt_ref = SGD(model.parameters(), lr=0.1)
    ref_lrs = _step_and_record(opt_ref, sched_class(opt_ref, **kwargs), _N_STEPS)

    # Interrupted run: k steps, then a "continuation job" that reloads the
    # optimizer state (which carries ``initial_lr``) and builds a new scheduler.
    opt1 = SGD(model.parameters(), lr=0.1)
    first_lrs = _step_and_record(opt1, sched_class(opt1, **kwargs), k)
    opt2 = SGD(model.parameters(), lr=0.1)
    opt2.load_state_dict(opt1.state_dict())
    sched2 = sched_class(opt2, last_epoch=k - 1, **kwargs)
    assert sched2.last_epoch == k
    second_lrs = _step_and_record(opt2, sched2, _N_STEPS - k)

    assert first_lrs + second_lrs == pytest.approx(ref_lrs)
