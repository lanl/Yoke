"""Tests for the LodeRunner training datastep utilities."""

# test_loderunner_datastep.py

import random
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
import pytest

from yoke.utils.training.datastep.loderunner import (
    train_loderunner_datastep,
    train_scheduled_loderunner_datastep,
    train_DDP_loderunner_datastep,
    eval_loderunner_datastep,
    eval_scheduled_loderunner_datastep,
    eval_DDP_loderunner_datastep,
    eval_loderunner_datastep_cylex,
    eval_loderunner_2frame_datastep,
    eval_loderunner_2frame_lp_datastep,
    train_DDP_loderunner_datastep_cylex,
    eval_DDP_loderunner_datastep_cylex,
    train_DDP_loderunner_2frame_datastep,
    eval_DDP_loderunner_2frame_datastep,
    train_DDP_loderunner_2frame_lp_datastep,
    eval_DDP_loderunner_2frame_lp_datastep,
    train_DDP_loderunner_2frame_varchan_datastep,
    eval_DDP_loderunner_2frame_varchan_datastep,
)
from yoke.losses.lp_loss import LpLoss


class DummyModel(nn.Module):
    """A dummy model that adds 1.0 to its input and holds one parameter."""

    def __init__(self) -> None:
        """Initialize the DummyModel with a single parameter."""
        super().__init__()
        self.param = nn.Parameter(torch.tensor(1.0))

    def forward(
        self,
        x: torch.Tensor,
        in_vars: torch.Tensor,
        out_vars: torch.Tensor,
        Dt: torch.Tensor,
    ) -> torch.Tensor:
        """Add 1.0 to the input tensor x and return the result.

        Args:
            x (torch.Tensor): Input tensor.
            in_vars (torch.Tensor): Input variables (unused).
            out_vars (torch.Tensor): Output variables (unused).
            Dt (torch.Tensor): Time step tensor (unused).

        Returns:
            torch.Tensor: The input tensor x incremented by 1.0.
        """
        return x + self.param


class DummyTwoFrameModel(nn.Module):
    """Dummy 2-in/1-out model: averages the two input frames then adds 1.0."""

    def __init__(self) -> None:
        """Initialize with a single parameter."""
        super().__init__()
        self.param = nn.Parameter(torch.tensor(1.0))

    def forward(
        self,
        x: torch.Tensor,
        in_vars: torch.Tensor,
        out_vars: torch.Tensor,
        lead_times: torch.Tensor,
    ) -> torch.Tensor:
        """Reduce the (B, 2, C, H, W) input over the time axis and add 1.0.

        Args:
            x (torch.Tensor): Input of shape (B, 2, C, H, W).
            in_vars (torch.Tensor): Input variables (unused).
            out_vars (torch.Tensor): Output variables (unused).
            lead_times (torch.Tensor): (B, 2) lead-times (unused).

        Returns:
            torch.Tensor: Prediction of shape (B, C, H, W).
        """
        return x.mean(dim=1) + self.param


@pytest.fixture(autouse=True)
def patch_ddp_and_random(monkeypatch: pytest.MonkeyPatch) -> None:
    """Seed Python RNG and patch dist.all_gather for DDP tests."""
    random.seed(0)

    def fake_all_gather(output_list: list, tensor: torch.Tensor) -> None:
        for i in range(len(output_list)):
            output_list[i].copy_(tensor)

    monkeypatch.setattr(dist, "all_gather", fake_all_gather)


@pytest.fixture
def loss_fn() -> nn.Module:
    """Return an elementwise MSE loss for testing."""
    return nn.MSELoss(reduction="none")


@pytest.fixture
def device() -> torch.device:
    """Return CPU device."""
    return torch.device("cpu")


def test_train_loderunner_datastep_basic(
    device: torch.device, loss_fn: nn.Module
) -> None:
    """Test train_loderunner_datastep returns expected shapes and values."""
    model = DummyModel()
    optimizer = optim.SGD(model.parameters(), lr=0.1)
    B, C, H, W = 2, 1, 2, 2
    start = torch.zeros((B, C, H, W))
    end = torch.zeros((B, C, H, W))
    Dt = torch.ones((B, 1))
    end_img, pred_img, per_loss = train_loderunner_datastep(
        (start, end, Dt), model, optimizer, loss_fn, device, channel_map=[0]
    )
    # end_img is returned unmodified
    assert torch.equal(end_img, end)
    # pred_img == start + 1.0
    assert torch.equal(pred_img, start + 1.0)
    # per-sample loss: MSE((start+1)-end)=1.0 averaged over dims
    assert per_loss.shape == (B,)
    assert torch.allclose(per_loss, torch.ones(B))


@pytest.mark.parametrize("p", [1.0, 0.0])
def test_train_scheduled_loderunner_datastep_branches(
    p: float, device: torch.device, loss_fn: nn.Module
) -> None:
    """Test scheduled training with both branches of scheduled_prob."""
    model = DummyModel()
    optimizer = optim.SGD(model.parameters(), lr=0.1)
    # Build img_seq shape [B, S, C, H, W] with distinct values
    B, S, C, H, W = 2, 3, 1, 2, 2
    base = torch.arange(S, dtype=torch.float32)
    # shape (S,) -> (S, C, H, W)
    slices = [b.repeat(C, H, W) for b in base]
    seq = torch.stack(slices, dim=0).unsqueeze(0).repeat(B, 1, 1, 1, 1)
    Dt = torch.ones((B, 1))
    img_gt, pred_seq, per_loss = train_scheduled_loderunner_datastep(
        (seq, Dt), model, optimizer, loss_fn, device, scheduled_prob=p
    )
    # img_gt == seq[:,1:]
    assert torch.equal(img_gt, seq[:, 1:])
    # pred_seq shape [B, S-1, C, H, W]
    assert pred_seq.shape == (B, S - 1, C, H, W)
    # Because model(x)=x+1, for both p=0 and p=1 pred_seq == seq[:,:-1]+1
    expected = seq[:, :-1] + 1.0
    assert torch.equal(pred_seq, expected)
    # per_loss zeros because expected==seq[:,1:]
    assert per_loss.shape == (B,)
    assert torch.allclose(per_loss, torch.zeros(B))


@pytest.mark.parametrize("rank", [0, 1])
def test_train_DDP_loderunner_datastep(
    rank: int, device: torch.device, loss_fn: nn.Module
) -> None:
    """Test DDP training step returns all_losses only on rank 0."""
    model = DummyModel()
    optimizer = optim.SGD(model.parameters(), lr=0.1)
    B, C, H, W = 2, 1, 2, 2
    start = torch.zeros((B, C, H, W))
    end = torch.zeros((B, C, H, W))
    Dt = torch.ones((B, 1))
    world_size = 3
    end_img, pred_img, all_losses = train_DDP_loderunner_datastep(
        (start, end, Dt),
        model,
        optimizer,
        loss_fn,
        device,
        rank,
        world_size,
    )
    assert torch.equal(end_img, end)
    assert torch.equal(pred_img, start + 1.0)
    if rank == 0:
        assert all_losses is not None
        assert all_losses.shape == (world_size * B,)
    else:
        assert all_losses is None


@pytest.mark.parametrize("rank", [0, 1])
def test_train_DDP_loderunner_2frame_datastep(
    rank: int, device: torch.device, loss_fn: nn.Module
) -> None:
    """Test the 2-frame DDP training step shapes and rank-0 loss gathering."""
    model = DummyTwoFrameModel()
    optimizer = optim.SGD(model.parameters(), lr=0.1)
    B, T, C, H, W = 2, 2, 1, 2, 2
    input_frames = torch.zeros((B, T, C, H, W))
    target = torch.zeros((B, C, H, W))
    lead_times = torch.ones((B, 2))
    world_size = 3

    end_img, pred_img, all_losses = train_DDP_loderunner_2frame_datastep(
        (input_frames, target, lead_times),
        model,
        optimizer,
        loss_fn,
        device,
        rank,
        world_size,
        channel_map=[0],
    )

    assert torch.equal(end_img, target)
    # mean over frames (all zeros) + 1.0
    assert torch.equal(pred_img, target + 1.0)
    if rank == 0:
        assert all_losses.shape == (world_size * B,)
    else:
        assert all_losses is None


def test_train_DDP_loderunner_2frame_datastep_grad_clip(
    device: torch.device, loss_fn: nn.Module, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test grad_clip invokes clip_grad_norm_ before the optimizer step."""
    model = DummyTwoFrameModel()
    optimizer = optim.SGD(model.parameters(), lr=0.1)
    B, T, C, H, W = 2, 2, 1, 2, 2
    input_frames = torch.ones((B, T, C, H, W))
    target = torch.zeros((B, C, H, W))
    lead_times = torch.ones((B, 2))

    called = {"n": 0}
    orig = torch.nn.utils.clip_grad_norm_

    def spy(*args: object, **kwargs: object) -> torch.Tensor:
        called["n"] += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", spy)

    train_DDP_loderunner_2frame_datastep(
        (input_frames, target, lead_times),
        model,
        optimizer,
        loss_fn,
        device,
        rank=0,
        world_size=1,
        channel_map=[0],
        grad_clip=1.0,
    )

    assert called["n"] == 1


@pytest.mark.parametrize("rank", [0, 1])
def test_eval_DDP_loderunner_2frame_datastep(
    rank: int, device: torch.device, loss_fn: nn.Module
) -> None:
    """Test the 2-frame DDP eval step shapes and rank-0 loss gathering."""
    model = DummyTwoFrameModel()
    B, T, C, H, W = 2, 2, 1, 2, 2
    input_frames = torch.zeros((B, T, C, H, W))
    target = torch.zeros((B, C, H, W))
    lead_times = torch.ones((B, 2))
    world_size = 4

    end_img, pred_img, all_losses = eval_DDP_loderunner_2frame_datastep(
        (input_frames, target, lead_times),
        model,
        loss_fn,
        device,
        rank,
        world_size,
        channel_map=[0],
    )

    assert torch.equal(end_img, target)
    assert torch.equal(pred_img, target + 1.0)
    if rank == 0:
        assert all_losses.shape == (world_size * B,)
    else:
        assert all_losses is None


@pytest.fixture
def lp_loss_fn() -> nn.Module:
    """Return a per-channel LpLoss (reduction='none') for 2-frame Lp tests."""
    return LpLoss(d=2, p=2, method="abs", eps=1e-4, reduction="none")


@pytest.mark.parametrize("rank", [0, 1])
def test_train_DDP_loderunner_2frame_lp_datastep(
    rank: int, device: torch.device, lp_loss_fn: nn.Module
) -> None:
    """Test the 2-frame Lp DDP training step shapes and rank-0 gathering."""
    model = DummyTwoFrameModel()
    optimizer = optim.SGD(model.parameters(), lr=0.1)
    B, T, C, H, W = 2, 2, 3, 2, 2
    input_frames = torch.randn((B, T, C, H, W))
    target = torch.randn((B, C, H, W))
    lead_times = torch.ones((B, 2))
    world_size = 3

    end_img, pred_img, all_losses = train_DDP_loderunner_2frame_lp_datastep(
        (input_frames, target, lead_times),
        model,
        optimizer,
        lp_loss_fn,
        device,
        rank,
        world_size,
        channel_map=[0, 1, 2],
    )

    assert torch.equal(end_img, target)
    # Prediction is the frame-mean + 1.0 (DummyTwoFrameModel).
    assert torch.allclose(pred_img, input_frames.mean(dim=1) + 1.0)
    if rank == 0:
        assert all_losses is not None
        assert all_losses.shape == (world_size * B,)
        # Recorded per-sample loss is the per-(B, C) norm averaged over C.
        per_bc = lp_loss_fn(pred_img.detach(), target)
        assert torch.allclose(all_losses[:B], per_bc.mean(dim=1))
    else:
        assert all_losses is None


def test_train_DDP_loderunner_2frame_lp_datastep_grad_clip(
    device: torch.device, lp_loss_fn: nn.Module, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test grad_clip invokes clip_grad_norm_ before the optimizer step."""
    model = DummyTwoFrameModel()
    optimizer = optim.SGD(model.parameters(), lr=0.1)
    B, T, C, H, W = 2, 2, 1, 2, 2
    input_frames = torch.ones((B, T, C, H, W))
    target = torch.zeros((B, C, H, W))
    lead_times = torch.ones((B, 2))

    called = {"n": 0}
    orig = torch.nn.utils.clip_grad_norm_

    def spy(*args: object, **kwargs: object) -> torch.Tensor:
        called["n"] += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", spy)

    train_DDP_loderunner_2frame_lp_datastep(
        (input_frames, target, lead_times),
        model,
        optimizer,
        lp_loss_fn,
        device,
        rank=0,
        world_size=1,
        channel_map=[0],
        grad_clip=1.0,
    )

    assert called["n"] == 1


def test_train_DDP_loderunner_2frame_lp_datastep_updates_weights(
    device: torch.device, lp_loss_fn: nn.Module
) -> None:
    """Test the Lp training step actually updates model parameters."""
    model = DummyTwoFrameModel()
    optimizer = optim.SGD(model.parameters(), lr=0.1)
    B, T, C, H, W = 2, 2, 1, 2, 2
    input_frames = torch.ones((B, T, C, H, W))
    target = torch.zeros((B, C, H, W))
    lead_times = torch.ones((B, 2))

    before = model.param.detach().clone()
    train_DDP_loderunner_2frame_lp_datastep(
        (input_frames, target, lead_times),
        model,
        optimizer,
        lp_loss_fn,
        device,
        rank=0,
        world_size=1,
        channel_map=[0],
    )
    assert not torch.allclose(before, model.param.detach())


@pytest.mark.parametrize("rank", [0, 1])
def test_eval_DDP_loderunner_2frame_lp_datastep(
    rank: int, device: torch.device, lp_loss_fn: nn.Module
) -> None:
    """Test the 2-frame Lp DDP eval step shapes and rank-0 gathering."""
    model = DummyTwoFrameModel()
    B, T, C, H, W = 2, 2, 3, 2, 2
    input_frames = torch.randn((B, T, C, H, W))
    target = torch.randn((B, C, H, W))
    lead_times = torch.ones((B, 2))
    world_size = 4

    end_img, pred_img, all_losses = eval_DDP_loderunner_2frame_lp_datastep(
        (input_frames, target, lead_times),
        model,
        lp_loss_fn,
        device,
        rank,
        world_size,
        channel_map=[0, 1, 2],
    )

    assert torch.equal(end_img, target)
    assert torch.allclose(pred_img, input_frames.mean(dim=1) + 1.0)
    if rank == 0:
        assert all_losses is not None
        assert all_losses.shape == (world_size * B,)
        per_bc = lp_loss_fn(pred_img.detach(), target)
        assert torch.allclose(all_losses[:B], per_bc.mean(dim=1))
    else:
        assert all_losses is None


def test_eval_loderunner_2frame_datastep(
    device: torch.device, loss_fn: nn.Module
) -> None:
    """The non-DDP 2-frame eval step feeds both frames and averages per sample."""
    model = DummyTwoFrameModel()
    B, T, C, H, W = 2, 2, 1, 2, 2
    input_frames = torch.zeros((B, T, C, H, W))
    target = torch.zeros((B, C, H, W))
    lead_times = torch.ones((B, 2), dtype=torch.float64)

    end_img, pred_img, per_sample = eval_loderunner_2frame_datastep(
        (input_frames, target, lead_times), model, loss_fn, device, [0]
    )

    assert torch.equal(end_img, target)
    assert torch.equal(pred_img, target + 1.0)
    # MSE of (pred - target) = 1.0 for every element.
    assert per_sample.shape == (B,)
    assert torch.allclose(per_sample, torch.ones(B))
    assert not pred_img.requires_grad


def test_eval_loderunner_2frame_lp_datastep(
    device: torch.device, lp_loss_fn: nn.Module
) -> None:
    """The non-DDP 2-frame Lp eval step returns the channel-mean of the norm."""
    model = DummyTwoFrameModel()
    B, T, C, H, W = 2, 2, 3, 2, 2
    input_frames = torch.randn((B, T, C, H, W))
    target = torch.randn((B, C, H, W))
    lead_times = torch.ones((B, 2))

    end_img, pred_img, per_sample = eval_loderunner_2frame_lp_datastep(
        (input_frames, target, lead_times), model, lp_loss_fn, device, [0, 1, 2]
    )

    assert torch.equal(end_img, target)
    assert torch.allclose(pred_img, input_frames.mean(dim=1) + 1.0)
    assert per_sample.shape == (B,)
    assert torch.allclose(per_sample, lp_loss_fn(pred_img, target).mean(dim=1))


def test_eval_loderunner_datastep(device: torch.device, loss_fn: nn.Module) -> None:
    """Test eval_loderunner_datastep returns correct shapes and values."""
    model = DummyModel()
    B, C, H, W = 2, 1, 2, 2
    start = torch.zeros((B, C, H, W))
    end = torch.zeros((B, C, H, W))
    Dt = torch.ones((B, 1))
    end_img, pred_img, per_loss = eval_loderunner_datastep(
        (start, end, Dt), model, loss_fn, device, channel_map=[0]
    )
    assert torch.equal(end_img, end)
    assert torch.equal(pred_img, start + 1.0)
    assert per_loss.shape == (B,)
    assert torch.allclose(per_loss, torch.ones(B))


@pytest.mark.parametrize("p", [1.0, 0.0])
def test_eval_scheduled_loderunner_datastep(
    p: float, device: torch.device, loss_fn: nn.Module
) -> None:
    """Test eval_scheduled_loderunner_datastep for both scheduled_prob branches."""
    model = DummyModel()
    optimizer = optim.SGD(model.parameters(), lr=0.1)
    B, S, C, H, W = 2, 3, 1, 2, 2
    base = torch.arange(S, dtype=torch.float32)
    slices = [b.repeat(C, H, W) for b in base]
    seq = torch.stack(slices, dim=0).unsqueeze(0).repeat(B, 1, 1, 1, 1)
    Dt = torch.ones((B, 1))
    img_gt, pred_seq, per_loss = eval_scheduled_loderunner_datastep(
        (seq, Dt), model, optimizer, loss_fn, device, scheduled_prob=p
    )
    assert torch.equal(img_gt, seq[:, 1:])
    assert pred_seq.shape == (B, S - 1, C, H, W)
    assert torch.equal(pred_seq, seq[:, :-1] + 1.0)
    assert per_loss.shape == (B,)
    assert torch.allclose(per_loss, torch.zeros(B))


@pytest.mark.parametrize("rank", [0, 1])
def test_eval_DDP_loderunner_datastep(
    rank: int, device: torch.device, loss_fn: nn.Module
) -> None:
    """Test eval_DDP step returns all_losses only on rank 0."""
    model = DummyModel()
    B, C, H, W = 2, 1, 2, 2
    start = torch.zeros((B, C, H, W))
    end = torch.zeros((B, C, H, W))
    Dt = torch.ones((B, 1))
    world_size = 4
    end_img, pred_img, all_losses = eval_DDP_loderunner_datastep(
        (start, end, Dt), model, loss_fn, device, rank, world_size
    )
    assert torch.equal(end_img, end)
    assert torch.equal(pred_img, start + 1.0)
    if rank == 0:
        assert all_losses.shape == (world_size * B,)
    else:
        assert all_losses is None


def test_eval_loderunner_datastep_cylex(
    device: torch.device, loss_fn: nn.Module
) -> None:
    """Cylex eval datastep uses channel_map from the 5-tuple data."""
    model = DummyModel()
    B, C, H, W = 2, 1, 2, 2
    start = torch.zeros((B, C, H, W))
    end = torch.zeros((B, C, H, W))
    Dt = torch.ones((B, 1))
    channel_map = [0]

    end_img, pred_img, per_loss = eval_loderunner_datastep_cylex(
        (start, channel_map, end, channel_map, Dt),
        model,
        loss_fn,
        device,
        channel_map=None,
    )
    assert torch.equal(end_img, end)
    assert torch.equal(pred_img, start + 1.0)
    assert per_loss.shape == (B,)
    assert torch.allclose(per_loss, torch.ones(B))


@pytest.mark.parametrize("rank", [0, 1])
def test_train_DDP_loderunner_datastep_cylex(
    rank: int,
    device: torch.device,
    loss_fn: nn.Module,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cylex DDP train returns concatenated losses only on rank 0."""
    # Avoid CUDA calls on CPU runners.
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    model = DummyModel()
    optimizer = optim.SGD(model.parameters(), lr=0.1)

    B, C, H, W = 2, 1, 2, 2
    start = torch.zeros((B, C, H, W))
    end = torch.zeros((B, C, H, W))
    Dt = torch.ones((B, 1))
    channel_map = [0, 1]

    world_size = 3
    end_img, pred_img, all_losses = train_DDP_loderunner_datastep_cylex(
        (start, channel_map, end, channel_map, Dt),
        model,
        optimizer,
        loss_fn,
        device,
        rank,
        world_size,
    )

    assert torch.equal(end_img, end)
    assert torch.equal(pred_img, start + 1.0)

    if rank == 0:
        assert all_losses is not None
        assert all_losses.shape == (world_size * B,)
    else:
        assert all_losses is None


@pytest.mark.parametrize("rank", [0, 1])
def test_eval_DDP_loderunner_datastep_cylex(
    rank: int,
    device: torch.device,
    loss_fn: nn.Module,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cylex DDP eval returns concatenated losses only on rank 0."""
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    model = DummyModel()
    B, C, H, W = 2, 1, 2, 2
    start = torch.zeros((B, C, H, W))
    end = torch.zeros((B, C, H, W))
    Dt = torch.ones((B, 1))
    channel_map = [0, 1]

    world_size = 4
    end_img, pred_img, all_losses = eval_DDP_loderunner_datastep_cylex(
        (start, channel_map, end, channel_map, Dt),
        model,
        loss_fn,
        device,
        rank,
        world_size,
    )

    assert torch.equal(end_img, end)
    assert torch.equal(pred_img, start + 1.0)

    if rank == 0:
        assert all_losses is not None
        assert all_losses.shape == (world_size * B,)
    else:
        assert all_losses is None


def _varchan_batch(
    channel_map: torch.Tensor, ids: list[int]
) -> tuple[torch.Tensor, ...]:
    """Build a 5-tuple variable-channel batch of zeros."""
    B, C = channel_map.shape
    return (
        torch.zeros((B, 2, C, 2, 2)),
        torch.zeros((B, C, 2, 2)),
        torch.ones((B, 2)),
        channel_map,
        torch.tensor(ids),
    )


class RecordingTwoFrameModel(DummyTwoFrameModel):
    """DummyTwoFrameModel that records the variable indices it receives."""

    def forward(
        self,
        x: torch.Tensor,
        in_vars: torch.Tensor,
        out_vars: torch.Tensor,
        lead_times: torch.Tensor,
    ) -> torch.Tensor:
        """Record ``in_vars``/``out_vars`` and defer to the parent.

        Args:
            x (torch.Tensor): Input of shape (B, 2, C, H, W).
            in_vars (torch.Tensor): Input variable indices.
            out_vars (torch.Tensor): Output variable indices.
            lead_times (torch.Tensor): (B, 2) lead-times.

        Returns:
            torch.Tensor: Prediction of shape (B, C, H, W).
        """
        self.seen = (in_vars, out_vars)
        return super().forward(x, in_vars, out_vars, lead_times)


@pytest.fixture
def lp_loss() -> LpLoss:
    """Return the per-channel LpLoss used by the varchan datasteps."""
    return LpLoss(d=2, p=2, method="abs", eps=1e-4, reduction="none")


def test_train_varchan_datastep_uses_batch_channel_map(
    device: torch.device, lp_loss: LpLoss
) -> None:
    """The batch's channel map drives in/out vars; ids are gathered by rank."""
    model = RecordingTwoFrameModel()
    optimizer = optim.SGD(model.parameters(), lr=0.1)
    batch = _varchan_batch(torch.tensor([[3, 7, 9]]), [1])

    end_img, pred_img, losses, ids = train_DDP_loderunner_2frame_varchan_datastep(
        batch, model, optimizer, lp_loss, device, rank=0, world_size=2, grad_clip=5.0
    )

    assert torch.equal(model.seen[0], torch.tensor([3, 7, 9]))
    assert torch.equal(model.seen[1], torch.tensor([3, 7, 9]))
    assert pred_img.shape == end_img.shape == (1, 3, 2, 2)
    assert torch.equal(ids, torch.tensor([1, 1]))
    assert model.param.item() != 1.0  # optimizer stepped


def test_train_varchan_datastep_lp_reductions(
    device: torch.device, lp_loss: LpLoss
) -> None:
    """Records the channel-mean LpLoss and backprops its batch+channel mean.

    The prediction is ``param`` everywhere (2x2 images, zero target), so each
    ``(B, C)`` norm is ``n = sqrt(4 * param**2 + eps)`` and the gradient of the
    batch-and-channel *mean* is ``4 * param / n``. A sum reduction would be
    ``B * C`` times larger.
    """
    model = DummyTwoFrameModel()
    optimizer = optim.SGD(model.parameters(), lr=0.1)
    batch = _varchan_batch(torch.tensor([[0, 1, 2], [0, 1, 2]]), [0, 1])
    norm = (4.0 + 1e-4) ** 0.5

    _, _, losses, ids = train_DDP_loderunner_2frame_varchan_datastep(
        batch, model, optimizer, lp_loss, device, rank=0, world_size=1
    )

    assert torch.allclose(losses, torch.full((2,), norm))
    assert torch.equal(ids, torch.tensor([0, 1]))
    assert model.param.item() == pytest.approx(1.0 - 0.1 * 4.0 / norm)


def test_eval_varchan_datastep_records_channel_mean(
    device: torch.device, lp_loss: LpLoss
) -> None:
    """Eval records the channel-mean LpLoss and leaves params untouched."""
    model = DummyTwoFrameModel()
    batch = _varchan_batch(torch.tensor([[0, 1], [0, 1]]), [0, 1])
    batch[1][0, 1] = 1.0  # sample 0, channel 1 matches the prediction exactly

    _, pred_img, losses, _ = eval_DDP_loderunner_2frame_varchan_datastep(
        batch, model, lp_loss, device, rank=0, world_size=1
    )

    expected = lp_loss(pred_img, batch[1]).mean(dim=1)
    assert torch.allclose(losses, expected)
    assert losses[0] < losses[1]
    assert model.param.item() == 1.0


def test_eval_varchan_datastep_nonzero_rank_returns_none(
    device: torch.device, lp_loss: LpLoss
) -> None:
    """Non-zero ranks get no gathered losses or ids."""
    model = DummyTwoFrameModel()
    batch = _varchan_batch(torch.tensor([[0, 1], [0, 1]]), [0, 1])

    _, pred_img, losses, ids = eval_DDP_loderunner_2frame_varchan_datastep(
        batch, model, lp_loss, device, rank=1, world_size=2
    )

    assert losses is None and ids is None
    assert pred_img.shape == (2, 2, 2, 2)


@pytest.mark.parametrize("train", [True, False])
def test_varchan_datastep_rejects_elementwise_loss(
    device: torch.device, loss_fn: nn.Module, train: bool
) -> None:
    """An elementwise loss such as MSE(reduction="none") is rejected."""
    model = DummyTwoFrameModel()
    batch = _varchan_batch(torch.tensor([[0, 1]]), [0])
    with pytest.raises(ValueError, match="per-channel loss"):
        if train:
            optimizer = optim.SGD(model.parameters(), lr=0.1)
            train_DDP_loderunner_2frame_varchan_datastep(
                batch, model, optimizer, loss_fn, device, rank=0, world_size=1
            )
        else:
            eval_DDP_loderunner_2frame_varchan_datastep(
                batch, model, loss_fn, device, rank=0, world_size=1
            )


def test_varchan_datastep_rejects_mixed_channel_maps(
    device: torch.device, lp_loss: LpLoss
) -> None:
    """A batch whose samples have different channel maps raises."""
    model = DummyTwoFrameModel()
    batch = _varchan_batch(torch.tensor([[0, 1], [0, 2]]), [0, 1])
    with pytest.raises(ValueError, match="share one channel_map"):
        eval_DDP_loderunner_2frame_varchan_datastep(
            batch, model, lp_loss, device, rank=0, world_size=1
        )
