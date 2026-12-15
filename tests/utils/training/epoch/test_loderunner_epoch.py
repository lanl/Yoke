"""Tests for LodeRunner epoch training utilities."""
# ruff: noqa: E402
# Due to pytest warnings needing to be filtered prior to other imports.

import pytest

pytestmark = pytest.mark.filterwarnings(
    "ignore:Detected call of.*lr_scheduler.step.*:UserWarning"
)

import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from pytest import MonkeyPatch

import yoke.utils.training.epoch.loderunner as epoch_mod


class DummyEpochStep:
    """Helper callable that counts invocations and returns fixed loss tensors."""

    def __init__(self) -> None:
        """Initialize the DummyEpochStep with a call counter."""
        self.calls = 0

    def __call__(
        self, *args: object, **kwargs: object
    ) -> tuple[None, None, torch.Tensor]:
        """Simulate a datastep: returns (truth, pred, loss_tensor)."""
        self.calls += 1
        # return dummy truth/pred (ignored) and a single-sample loss
        return None, None, torch.tensor([0.5], dtype=torch.float32)


@pytest.fixture
def simple_loaders() -> tuple[DataLoader, DataLoader]:
    """Create two DataLoaders each yielding two dummy 3-tuples of Tensors."""
    # Each sample is (start_img, end_img, Dt)
    # shapes here are arbitrary – our DummyEpochStep ignores them
    sample = (
        torch.zeros((1, 1, 1, 1), dtype=torch.float32),
        torch.zeros((1, 1, 1, 1), dtype=torch.float32),
        torch.zeros((1, 1), dtype=torch.float32),
    )
    # two such samples -> two batches at batch_size=1
    data = [sample, sample]
    loader = DataLoader(data, batch_size=1)
    return loader, loader


@pytest.fixture
def dummy_model_optimizer() -> tuple[nn.Module, torch.optim.Optimizer]:
    """Return a dummy model object and a real optimizer with one parameter."""
    model = nn.Linear(1, 1)  # simple linear model
    optimizer = optim.SGD(model.parameters(), lr=0.1)
    return model, optimizer


@pytest.fixture
def loss_fn() -> object:
    """Return a dummy loss function (not actually called)."""
    return lambda *args, **kwargs: None


def test_train_simple_loderunner_epoch(
    tmp_path: Path,
    simple_loaders: tuple[DataLoader, DataLoader],
    dummy_model_optimizer: tuple[object, torch.optim.Optimizer],
    loss_fn: object,
    monkeypatch: MonkeyPatch,
) -> None:
    """Test that train_simple writes both train and val CSV files."""
    train_loader, val_loader = simple_loaders
    model, optimizer = dummy_model_optimizer

    # Patch the imported datastep functions
    fake_train = DummyEpochStep()
    fake_eval = DummyEpochStep()
    monkeypatch.setattr(epoch_mod, "train_loderunner_datastep", fake_train)
    monkeypatch.setattr(epoch_mod, "eval_loderunner_datastep", fake_eval)

    # Filenames with placeholder
    train_file = str(tmp_path / "train_<epochIDX>.csv")
    val_file = str(tmp_path / "val_<epochIDX>.csv")

    # Run with epochIDX=1 and train_per_val=1 => both train & val run
    epoch_mod.train_simple_loderunner_epoch(
        channel_map=[0],
        training_data=train_loader,
        validation_data=val_loader,
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
        epochIDX=1,
        train_per_val=1,
        train_rcrd_filename=train_file,
        val_rcrd_filename=val_file,
        device=torch.device("cpu"),
        verbose=False,
    )

    # Check that files exist and have two lines each
    tpath = tmp_path / "train_0001.csv"
    vpath = tmp_path / "val_0001.csv"
    assert tpath.exists(), "Train CSV not created"
    assert vpath.exists(), "Val CSV not created"

    assert len(tpath.read_text().splitlines()) == 2
    assert len(vpath.read_text().splitlines()) == 2

    # Ensure the fake steps were invoked once per batch
    assert fake_train.calls == 2
    assert fake_eval.calls == 2


def test_train_scheduled_loderunner_epoch(
    tmp_path: Path,
    simple_loaders: tuple[DataLoader, DataLoader],
    dummy_model_optimizer: tuple[object, torch.optim.Optimizer],
    loss_fn: object,
    monkeypatch: MonkeyPatch,
) -> None:
    """Test scheduled epoch writes files and returns same scheduled_prob."""
    train_loader, val_loader = simple_loaders
    model, optimizer = dummy_model_optimizer

    fake_train = DummyEpochStep()
    fake_eval = DummyEpochStep()
    monkeypatch.setattr(epoch_mod, "train_scheduled_loderunner_datastep", fake_train)
    monkeypatch.setattr(epoch_mod, "eval_scheduled_loderunner_datastep", fake_eval)

    # Filenames
    tf = str(tmp_path / "train_<epochIDX>.csv")
    vf = str(tmp_path / "val_<epochIDX>.csv")

    sched = 0.7
    out = epoch_mod.train_scheduled_loderunner_epoch(
        training_data=train_loader,
        validation_data=val_loader,
        model=model,
        optimizer=optimizer,
        LRsched=optim.lr_scheduler.StepLR(optimizer, step_size=1),
        loss_fn=loss_fn,
        epochIDX=2,
        train_per_val=2,
        train_rcrd_filename=tf,
        val_rcrd_filename=vf,
        device=torch.device("cpu"),
        scheduled_prob=sched,
    )
    # Returns identified scheduled_prob
    assert out == sched

    # Since 2 % 2 == 0, validation runs
    assert (tmp_path / "train_0002.csv").exists()
    assert (tmp_path / "val_0002.csv").exists()

    assert fake_train.calls == 2
    assert fake_eval.calls == 2


def test_train_LRsched_loderunner_epoch(
    tmp_path: Path,
    simple_loaders: tuple[DataLoader, DataLoader],
    dummy_model_optimizer: tuple[object, torch.optim.Optimizer],
    loss_fn: object,
    monkeypatch: MonkeyPatch,
) -> None:
    """Test LR-scheduler epoch writes CSVs and steps scheduler."""
    train_loader, val_loader = simple_loaders
    model, optimizer = dummy_model_optimizer

    fake_train = DummyEpochStep()
    fake_eval = DummyEpochStep()
    monkeypatch.setattr(epoch_mod, "train_loderunner_datastep", fake_train)
    monkeypatch.setattr(epoch_mod, "eval_loderunner_datastep", fake_eval)

    tf = str(tmp_path / "train_<epochIDX>.csv")
    vf = str(tmp_path / "val_<epochIDX>.csv")

    epoch_mod.train_LRsched_loderunner_epoch(
        channel_map=[0],
        training_data=train_loader,
        validation_data=val_loader,
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
        epochIDX=3,
        LRsched=optim.lr_scheduler.StepLR(optimizer, step_size=1),
        train_per_val=1,
        train_rcrd_filename=tf,
        val_rcrd_filename=vf,
        device=torch.device("cpu"),
        verbose=False,
    )
    assert (tmp_path / "train_0003.csv").exists()
    assert (tmp_path / "val_0003.csv").exists()
    assert fake_train.calls == 2
    assert fake_eval.calls == 2


def test_train_DDP_loderunner_epoch(
    tmp_path: Path,
    simple_loaders: tuple[DataLoader, DataLoader],
    dummy_model_optimizer: tuple[object, torch.optim.Optimizer],
    loss_fn: object,
    monkeypatch: MonkeyPatch,
) -> None:
    """Test DDP epoch writes only for rank 0 and obeys batch limits."""
    train_loader, val_loader = simple_loaders
    model, optimizer = dummy_model_optimizer

    fake_ddp_train = DummyEpochStep()
    fake_ddp_eval = DummyEpochStep()
    monkeypatch.setattr(epoch_mod, "train_DDP_loderunner_datastep", fake_ddp_train)
    monkeypatch.setattr(epoch_mod, "eval_DDP_loderunner_datastep", fake_ddp_eval)

    tf = str(tmp_path / "train_<epochIDX>.csv")
    vf = str(tmp_path / "val_<epochIDX>.csv")

    # Rank 0: should write files, stop after 1 batch
    epoch_mod.train_DDP_loderunner_epoch(
        training_data=train_loader,
        validation_data=val_loader,
        num_train_batches=1,
        num_val_batches=1,
        model=model,
        channel_map=[0],
        optimizer=optimizer,
        loss_fn=loss_fn,
        LRsched=optim.lr_scheduler.StepLR(optimizer, step_size=1),
        epochIDX=4,
        train_per_val=1,
        train_rcrd_filename=tf,
        val_rcrd_filename=vf,
        device=torch.device("cpu"),
        rank=0,
        world_size=2,
        dataset="pli",
    )
    assert (tmp_path / "train_0004.csv").exists()
    assert (tmp_path / "val_0004.csv").exists()
    assert fake_ddp_train.calls == 1
    assert fake_ddp_eval.calls == 1

    # Clean up and rerun as rank=1: no files should be created
    os.remove(tmp_path / "train_0004.csv")
    os.remove(tmp_path / "val_0004.csv")
    fake_ddp_train.calls = 0
    fake_ddp_eval.calls = 0

    epoch_mod.train_DDP_loderunner_epoch(
        training_data=train_loader,
        validation_data=val_loader,
        num_train_batches=1,
        num_val_batches=1,
        model=model,
        channel_map=[0],
        optimizer=optimizer,
        loss_fn=loss_fn,
        LRsched=optim.lr_scheduler.StepLR(optimizer, step_size=1),
        epochIDX=5,
        train_per_val=2,
        train_rcrd_filename=tf,
        val_rcrd_filename=vf,
        device=torch.device("cpu"),
        rank=1,
        world_size=2,
        dataset="pli",
    )
    assert not (tmp_path / "train_0005.csv").exists()
    assert not (tmp_path / "val_0005.csv").exists()
    assert fake_ddp_train.calls == 1
    assert fake_ddp_eval.calls == 0


def test_train_DDP_loderunner_epoch_without_scheduler(
    tmp_path: Path,
    simple_loaders: tuple[DataLoader, DataLoader],
    dummy_model_optimizer: tuple[object, torch.optim.Optimizer],
    loss_fn: object,
    monkeypatch: MonkeyPatch,
) -> None:
    """``LRsched=None`` (no ``scheduler_builder``) trains without a scheduler."""
    train_loader, val_loader = simple_loaders
    model, optimizer = dummy_model_optimizer

    fake_ddp_train = DummyEpochStep()
    monkeypatch.setattr(epoch_mod, "train_DDP_loderunner_datastep", fake_ddp_train)
    monkeypatch.setattr(epoch_mod, "eval_DDP_loderunner_datastep", DummyEpochStep())

    epoch_mod.train_DDP_loderunner_epoch(
        training_data=train_loader,
        validation_data=val_loader,
        num_train_batches=2,
        num_val_batches=1,
        model=model,
        channel_map=[0],
        optimizer=optimizer,
        loss_fn=loss_fn,
        LRsched=None,
        epochIDX=1,
        train_per_val=1,
        train_rcrd_filename=str(tmp_path / "train_<epochIDX>.csv"),
        val_rcrd_filename=str(tmp_path / "val_<epochIDX>.csv"),
        device=torch.device("cpu"),
        rank=0,
        world_size=1,
        dataset="pli",
    )

    assert fake_ddp_train.calls == 2
    assert (tmp_path / "train_0001.csv").exists()


def test_train_DDP_loderunner_epoch_cylex_uses_batch_channel_map(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    dummy_model_optimizer: tuple[object, torch.optim.Optimizer],
    loss_fn: object,
) -> None:
    """DDP epoch supports cylex-style datasteps without explicit channel_map."""
    sample = (
        torch.zeros((1, 1, 1, 1), dtype=torch.float32),
        torch.tensor([0], dtype=torch.int64),
        torch.zeros((1, 1, 1, 1), dtype=torch.float32),
        torch.tensor([0], dtype=torch.int64),
        torch.zeros((1, 1), dtype=torch.float32),
    )
    data = [sample, sample]
    train_loader = DataLoader(data, batch_size=1)
    val_loader = DataLoader(data, batch_size=1)

    model, optimizer = dummy_model_optimizer

    fake_ddp_train = DummyEpochStep()
    fake_ddp_eval = DummyEpochStep()
    monkeypatch.setattr(epoch_mod, "train_DDP_loderunner_datastep_cylex", fake_ddp_train)
    monkeypatch.setattr(epoch_mod, "eval_DDP_loderunner_datastep_cylex", fake_ddp_eval)

    tf = str(tmp_path / "train_<epochIDX>.csv")
    vf = str(tmp_path / "val_<epochIDX>.csv")

    epoch_mod.train_DDP_loderunner_epoch(
        training_data=train_loader,
        validation_data=val_loader,
        num_train_batches=1,
        num_val_batches=1,
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
        LRsched=optim.lr_scheduler.StepLR(optimizer, step_size=1),
        epochIDX=6,
        train_per_val=1,
        train_rcrd_filename=tf,
        val_rcrd_filename=vf,
        device=torch.device("cpu"),
        rank=0,
        world_size=2,
        dataset="cylex",
    )

    assert (tmp_path / "train_0006.csv").exists()
    assert (tmp_path / "val_0006.csv").exists()
    assert fake_ddp_train.calls == 1
    assert fake_ddp_eval.calls == 1


def test_train_DDP_loderunner_epoch_pli_2frame_lp_dispatch(
    tmp_path: Path,
    simple_loaders: tuple[DataLoader, DataLoader],
    dummy_model_optimizer: tuple[object, torch.optim.Optimizer],
    loss_fn: object,
    monkeypatch: MonkeyPatch,
) -> None:
    """DDP epoch dispatches to the Lp 2-frame datasteps for 'pli_2frame_lp'."""
    train_loader, val_loader = simple_loaders
    model, optimizer = dummy_model_optimizer

    fake_ddp_train = DummyEpochStep()
    fake_ddp_eval = DummyEpochStep()
    monkeypatch.setattr(
        epoch_mod, "train_DDP_loderunner_2frame_lp_datastep", fake_ddp_train
    )
    monkeypatch.setattr(
        epoch_mod, "eval_DDP_loderunner_2frame_lp_datastep", fake_ddp_eval
    )

    tf = str(tmp_path / "train_<epochIDX>.csv")
    vf = str(tmp_path / "val_<epochIDX>.csv")

    epoch_mod.train_DDP_loderunner_epoch(
        training_data=train_loader,
        validation_data=val_loader,
        num_train_batches=1,
        num_val_batches=1,
        model=model,
        channel_map=[0],
        optimizer=optimizer,
        loss_fn=loss_fn,
        LRsched=optim.lr_scheduler.StepLR(optimizer, step_size=1),
        epochIDX=6,
        train_per_val=1,
        train_rcrd_filename=tf,
        val_rcrd_filename=vf,
        device=torch.device("cpu"),
        rank=0,
        world_size=1,
        dataset="pli_2frame_lp",
    )

    assert (tmp_path / "train_0006.csv").exists()
    assert (tmp_path / "val_0006.csv").exists()
    assert fake_ddp_train.calls == 1
    assert fake_ddp_eval.calls == 1


def test_train_DDP_loderunner_epoch_pli_requires_channel_map(
    tmp_path: Path,
    simple_loaders: tuple[DataLoader, DataLoader],
    dummy_model_optimizer: tuple[object, torch.optim.Optimizer],
    loss_fn: object,
    monkeypatch: MonkeyPatch,
) -> None:
    """Verify PLI training raises a ValueError when channel_map is omitted."""
    train_loader, val_loader = simple_loaders
    model, optimizer = dummy_model_optimizer

    def fake_ddp_train(
        data: object,
        model: object,
        optimizer: object,
        loss_fn: object,
        device: torch.device,
        rank: int,
        world_size: int,
        channel_map: list[int],
    ) -> tuple[None, None, torch.Tensor]:
        return None, None, torch.tensor([0.5], dtype=torch.float32)

    def fake_ddp_eval(
        data: object,
        model: object,
        loss_fn: object,
        device: torch.device,
        rank: int,
        world_size: int,
        channel_map: list[int],
    ) -> tuple[None, None, torch.Tensor]:
        return None, None, torch.tensor([0.5], dtype=torch.float32)

    monkeypatch.setattr(epoch_mod, "train_DDP_loderunner_datastep", fake_ddp_train)
    monkeypatch.setattr(epoch_mod, "eval_DDP_loderunner_datastep", fake_ddp_eval)

    with pytest.raises(ValueError, match="requires explicit channel_map"):
        epoch_mod.train_DDP_loderunner_epoch(
            training_data=train_loader,
            validation_data=val_loader,
            num_train_batches=1,
            num_val_batches=1,
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            LRsched=optim.lr_scheduler.StepLR(optimizer, step_size=1),
            epochIDX=7,
            train_per_val=1,
            train_rcrd_filename=str(tmp_path / "train_<epochIDX>.csv"),
            val_rcrd_filename=str(tmp_path / "val_<epochIDX>.csv"),
            device=torch.device("cpu"),
            rank=0,
            world_size=2,
            dataset="pli",
        )


def test_eval_loderunner_epoch_unsupported_dataset_raises(
    simple_loaders: tuple[DataLoader, DataLoader],
) -> None:
    """eval_loderunner_epoch raises for an unsupported dataset name."""
    test_loader, _ = simple_loaders
    model = nn.Linear(1, 1)
    loss_fn = nn.MSELoss(reduction="none")

    with pytest.raises(ValueError, match="Unsupported dataset"):
        epoch_mod.eval_loderunner_epoch(
            testing_data=test_loader,
            num_test_batches=1,
            model=model,
            channel_map=[0],
            loss_fn=loss_fn,
            epochIDX=1,
            test_rcrd_filename="test_<epochIDX>.csv",
            device=torch.device("cpu"),
            dataset="not_a_dataset",
        )


def test_eval_loderunner_epoch_writes_csv_and_stops_after_limit(
    tmp_path: Path,
    simple_loaders: tuple[DataLoader, DataLoader],
    monkeypatch: MonkeyPatch,
) -> None:
    """eval_loderunner_epoch writes CSV and respects num_test_batches."""
    test_loader, _ = simple_loaders
    model = nn.Linear(1, 1)
    loss_fn = nn.MSELoss(reduction="none")

    fake_eval = DummyEpochStep()
    monkeypatch.setattr(epoch_mod, "eval_loderunner_datastep", fake_eval)

    # Patch DATASTEP_FN so "eval" is a callable (the function), not a string.
    # monkeypatch.setattr(
    #    epoch_mod,
    #    "DATASTEP_FN",
    #    {"pli": {"eval": epoch_mod.eval_loderunner_datastep}},
    # )

    out_file = str(tmp_path / "test_<epochIDX>.csv")
    epoch_mod.eval_loderunner_epoch(
        testing_data=test_loader,
        num_test_batches=1,
        model=model,
        channel_map=[0],
        loss_fn=loss_fn,
        epochIDX=9,
        test_rcrd_filename=out_file,
        device=torch.device("cpu"),
        dataset="pli",
    )

    p = tmp_path / "test_0009.csv"
    assert p.exists()
    # Only 1 batch recorded because num_test_batches=1.
    assert len(p.read_text().splitlines()) == 1


def test_eval_loderunner_epoch_uses_inference_mode(
    tmp_path: Path,
    simple_loaders: tuple[DataLoader, DataLoader],
    monkeypatch: MonkeyPatch,
) -> None:
    """Evaluation datasteps run with inference mode enabled."""
    test_loader, _ = simple_loaders
    modes: list[bool] = []

    def inference_step(
        *args: object, **kwargs: object
    ) -> tuple[None, None, torch.Tensor]:
        """Record the inference context used by the evaluation loop."""
        modes.append(torch.is_inference_mode_enabled())
        return None, None, torch.tensor([0.5])

    monkeypatch.setattr(epoch_mod, "eval_loderunner_datastep", inference_step)
    epoch_mod.eval_loderunner_epoch(
        testing_data=test_loader,
        num_test_batches=1,
        model=nn.Linear(1, 1),
        channel_map=[0],
        loss_fn=nn.MSELoss(reduction="none"),
        epochIDX=1,
        test_rcrd_filename=str(tmp_path / "test.csv"),
        device=torch.device("cpu"),
    )

    assert modes == [True]


@pytest.mark.parametrize(
    "dataset, step_name",
    [
        ("pli_2frame", "eval_loderunner_2frame_datastep"),
        ("pli_2frame_lp", "eval_loderunner_2frame_lp_datastep"),
    ],
)
def test_eval_loderunner_epoch_2frame_dispatch(
    tmp_path: Path, monkeypatch: MonkeyPatch, dataset: str, step_name: str
) -> None:
    """Non-DDP 2-frame eval entries use the 2-frame datasteps, not the 1-step one."""
    assert epoch_mod.DATASTEP_FN[dataset]["eval"] == step_name

    # Record the input shape each step sees; a 2-frame batch is (B, 2, C, H, W).
    seen: list[tuple[str, tuple]] = []

    def recording_step(name: str) -> object:
        def step(data: tuple, *args: object) -> tuple[None, None, torch.Tensor]:
            seen.append((name, tuple(data[0].shape)))
            return None, None, torch.tensor([0.5])

        return step

    monkeypatch.setattr(epoch_mod, step_name, recording_step(step_name))
    monkeypatch.setattr(epoch_mod, "eval_loderunner_datastep", recording_step("1-step"))

    sample = (torch.zeros((2, 1, 2, 2)), torch.zeros((1, 2, 2)), torch.ones(2))
    epoch_mod.eval_loderunner_epoch(
        testing_data=DataLoader([sample, sample], batch_size=1),
        num_test_batches=2,
        model=nn.Linear(1, 1),
        channel_map=[0],
        loss_fn=nn.MSELoss(reduction="none"),
        epochIDX=1,
        test_rcrd_filename=str(tmp_path / "test.csv"),
        device=torch.device("cpu"),
        dataset=dataset,
    )

    assert seen == [(step_name, (1, 2, 1, 2, 2))] * 2


class _CountingEMA:
    """Minimal stand-in for an AveragedModel tracking update_parameters calls."""

    def __init__(self) -> None:
        """Initialize the update counter."""
        self.updates = 0

    def update_parameters(self, model: object) -> None:
        """Count EMA update calls."""
        self.updates += 1


def test_train_DDP_loderunner_epoch_returns_global_step(
    tmp_path: Path,
    simple_loaders: tuple[DataLoader, DataLoader],
    dummy_model_optimizer: tuple[object, torch.optim.Optimizer],
    loss_fn: object,
    monkeypatch: MonkeyPatch,
) -> None:
    """The DDP epoch advances and returns the global optimizer-step counter."""
    train_loader, val_loader = simple_loaders
    model, optimizer = dummy_model_optimizer

    monkeypatch.setattr(epoch_mod, "train_DDP_loderunner_datastep", DummyEpochStep())
    monkeypatch.setattr(epoch_mod, "eval_DDP_loderunner_datastep", DummyEpochStep())

    tf = str(tmp_path / "train_<epochIDX>.csv")
    vf = str(tmp_path / "val_<epochIDX>.csv")

    new_step = epoch_mod.train_DDP_loderunner_epoch(
        training_data=train_loader,
        validation_data=val_loader,
        num_train_batches=2,
        num_val_batches=1,
        model=model,
        channel_map=[0],
        optimizer=optimizer,
        loss_fn=loss_fn,
        LRsched=optim.lr_scheduler.StepLR(optimizer, step_size=1),
        epochIDX=1,
        train_per_val=1,
        train_rcrd_filename=tf,
        val_rcrd_filename=vf,
        device=torch.device("cpu"),
        rank=0,
        world_size=1,
        dataset="pli",
        global_step=10,
    )

    # Two training batches -> global step advances by 2.
    assert new_step == 12


def test_train_DDP_loderunner_epoch_ema_update_gating(
    tmp_path: Path,
    simple_loaders: tuple[DataLoader, DataLoader],
    dummy_model_optimizer: tuple[object, torch.optim.Optimizer],
    loss_fn: object,
    monkeypatch: MonkeyPatch,
) -> None:
    """EMA is only updated once the global step exceeds ema_update_after_step."""
    train_loader, val_loader = simple_loaders
    model, optimizer = dummy_model_optimizer

    monkeypatch.setattr(epoch_mod, "train_DDP_loderunner_datastep", DummyEpochStep())
    monkeypatch.setattr(epoch_mod, "eval_DDP_loderunner_datastep", DummyEpochStep())

    tf = str(tmp_path / "train_<epochIDX>.csv")
    vf = str(tmp_path / "val_<epochIDX>.csv")

    ema = _CountingEMA()

    # Start one step below the threshold; with two batches, only the second
    # (global_step 6 > 5) triggers an EMA update.
    new_step = epoch_mod.train_DDP_loderunner_epoch(
        training_data=train_loader,
        validation_data=val_loader,
        num_train_batches=2,
        num_val_batches=1,
        model=model,
        channel_map=[0],
        optimizer=optimizer,
        loss_fn=loss_fn,
        LRsched=optim.lr_scheduler.StepLR(optimizer, step_size=1),
        epochIDX=1,
        train_per_val=1,
        train_rcrd_filename=tf,
        val_rcrd_filename=vf,
        device=torch.device("cpu"),
        rank=0,
        world_size=1,
        dataset="pli",
        ema_model=ema,
        global_step=4,
        ema_update_after_step=5,
    )

    assert new_step == 6
    assert ema.updates == 1


class DummyVarchanStep:
    """Fake varchan datastep returning fixed losses and dataset ids."""

    def __init__(self, ids: list[int]) -> None:
        """Store the per-sample ids to return and a call counter."""
        self.ids = torch.tensor(ids)
        self.calls = 0

    def __call__(
        self, *args: object, **kwargs: object
    ) -> tuple[None, None, torch.Tensor, torch.Tensor]:
        """Return ``(truth, pred, losses, ids)`` like the real step on rank 0."""
        self.calls += 1
        losses = torch.full((len(self.ids),), 0.25)
        return None, None, losses, self.ids


def _run_multidataset_epoch(
    tmp_path: Path,
    loaders: tuple[DataLoader, DataLoader],
    model_opt: tuple[nn.Module, torch.optim.Optimizer],
    epochIDX: int,
    rank: int = 0,
    **kwargs: object,
) -> int:
    """Run train_DDP_loderunner_multidataset_epoch with 2 train/val batches."""
    model, optimizer = model_opt
    return epoch_mod.train_DDP_loderunner_multidataset_epoch(
        training_data=loaders[0],
        validation_data=loaders[1],
        num_train_batches=2,
        num_val_batches=1,
        model=model,
        optimizer=optimizer,
        loss_fn=None,
        LRsched=optim.lr_scheduler.StepLR(optimizer, step_size=1),
        epochIDX=epochIDX,
        train_per_val=2,
        train_rcrd_filename=str(tmp_path / "train_<epochIDX>.csv"),
        val_rcrd_filename=str(tmp_path / "val_<epochIDX>.csv"),
        device=torch.device("cpu"),
        rank=rank,
        world_size=2,
        **kwargs,
    )


def test_multidataset_epoch_writes_tagged_records(
    tmp_path: Path,
    simple_loaders: tuple[DataLoader, DataLoader],
    dummy_model_optimizer: tuple[nn.Module, torch.optim.Optimizer],
    monkeypatch: MonkeyPatch,
) -> None:
    """Records gain a dataset column; validation follows train_per_val."""
    train_step = DummyVarchanStep([0, 1])
    eval_step = DummyVarchanStep([1, 7])
    monkeypatch.setattr(
        epoch_mod, "train_DDP_loderunner_2frame_varchan_datastep", train_step
    )
    monkeypatch.setattr(
        epoch_mod, "eval_DDP_loderunner_2frame_varchan_datastep", eval_step
    )

    step = _run_multidataset_epoch(
        tmp_path, simple_loaders, dummy_model_optimizer, epochIDX=4, global_step=10
    )

    assert step == 12
    assert train_step.calls == 2 and eval_step.calls == 1
    train_rows = (tmp_path / "train_0004.csv").read_text().splitlines()
    assert train_rows == [
        "4, 0, 0.25000000, lsc",
        "4, 0, 0.25000000, cyl",
        "4, 1, 0.25000000, lsc",
        "4, 1, 0.25000000, cyl",
    ]
    # Unknown ids fall back to the integer.
    val_rows = (tmp_path / "val_0004.csv").read_text().splitlines()
    assert val_rows == ["4, 0, 0.25000000, cyl", "4, 0, 0.25000000, 7"]

    # Odd epoch: no validation; non-zero rank: no files.
    _run_multidataset_epoch(
        tmp_path, simple_loaders, dummy_model_optimizer, epochIDX=5, rank=1
    )
    assert not (tmp_path / "train_0005.csv").exists()
    assert eval_step.calls == 1


def test_multidataset_epoch_ema_gating(
    tmp_path: Path,
    simple_loaders: tuple[DataLoader, DataLoader],
    dummy_model_optimizer: tuple[nn.Module, torch.optim.Optimizer],
    monkeypatch: MonkeyPatch,
) -> None:
    """EMA updates only after ema_update_after_step global steps."""
    monkeypatch.setattr(
        epoch_mod,
        "train_DDP_loderunner_2frame_varchan_datastep",
        DummyVarchanStep([0]),
    )

    class CountingEMA:
        """Counts update_parameters calls."""

        def __init__(self) -> None:
            """Initialize the counter."""
            self.updates = 0

        def update_parameters(self, model: nn.Module) -> None:
            """Count an update."""
            self.updates += 1

    ema = CountingEMA()
    _run_multidataset_epoch(
        tmp_path,
        simple_loaders,
        dummy_model_optimizer,
        epochIDX=1,
        ema_model=ema,
        global_step=0,
        ema_update_after_step=1,
    )
    assert ema.updates == 1
