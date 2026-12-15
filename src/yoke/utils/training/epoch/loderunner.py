"""Functions to train and evaluate LodeRunner over a single epoch."""

import torch
import numpy as np
import time
import inspect
from contextlib import nullcontext

from yoke.utils.training.datastep.loderunner import (
    train_loderunner_datastep,
    eval_loderunner_datastep,
    eval_loderunner_datastep_cylex,
    eval_loderunner_2frame_datastep,
    eval_loderunner_2frame_lp_datastep,
    train_scheduled_loderunner_datastep,
    eval_scheduled_loderunner_datastep,
    train_DDP_loderunner_datastep,
    eval_DDP_loderunner_datastep,
    train_DDP_loderunner_datastep_cylex,
    eval_DDP_loderunner_datastep_cylex,
    train_DDP_loderunner_2frame_datastep,
    eval_DDP_loderunner_2frame_datastep,
    train_DDP_loderunner_2frame_lp_datastep,
    eval_DDP_loderunner_2frame_lp_datastep,
    train_DDP_loderunner_2frame_varchan_datastep,
    eval_DDP_loderunner_2frame_varchan_datastep,
)
from yoke.datasets.pagosa_fields import DATASET_NAMES

# These datastep functions are resolved dynamically at runtime via
# ``globals()[...]`` using the ``DATASTEP_FN`` dispatch table below, so they must
# remain importable in this module's namespace. Re-export them explicitly so
# static analysis recognizes the imports as intentional rather than unused.
__all__ = [
    "train_loderunner_datastep",
    "eval_loderunner_datastep",
    "eval_loderunner_datastep_cylex",
    "eval_loderunner_2frame_datastep",
    "eval_loderunner_2frame_lp_datastep",
    "train_scheduled_loderunner_datastep",
    "eval_scheduled_loderunner_datastep",
    "train_DDP_loderunner_datastep",
    "eval_DDP_loderunner_datastep",
    "train_DDP_loderunner_datastep_cylex",
    "eval_DDP_loderunner_datastep_cylex",
    "train_DDP_loderunner_2frame_datastep",
    "eval_DDP_loderunner_2frame_datastep",
    "train_DDP_loderunner_2frame_lp_datastep",
    "eval_DDP_loderunner_2frame_lp_datastep",
    "train_DDP_loderunner_2frame_varchan_datastep",
    "eval_DDP_loderunner_2frame_varchan_datastep",
    "train_simple_loderunner_epoch",
    "train_scheduled_loderunner_epoch",
    "train_LRsched_loderunner_epoch",
    "train_DDP_loderunner_epoch",
    "train_DDP_loderunner_multidataset_epoch",
    "eval_loderunner_epoch",
]

DATASTEP_FN = {
    "pli": {
        "train_ddp": "train_DDP_loderunner_datastep",
        "eval_ddp": "eval_DDP_loderunner_datastep",
        "eval": "eval_loderunner_datastep",
    },
    "pli_2frame": {
        "train_ddp": "train_DDP_loderunner_2frame_datastep",
        "eval_ddp": "eval_DDP_loderunner_2frame_datastep",
        "eval": "eval_loderunner_2frame_datastep",
    },
    "pli_2frame_lp": {
        "train_ddp": "train_DDP_loderunner_2frame_lp_datastep",
        "eval_ddp": "eval_DDP_loderunner_2frame_lp_datastep",
        "eval": "eval_loderunner_2frame_lp_datastep",
    },
    "cylex": {
        "train_ddp": "train_DDP_loderunner_datastep_cylex",
        "eval_ddp": "eval_DDP_loderunner_datastep_cylex",
        "eval": "eval_loderunner_datastep_cylex",
    },
    "flyerplate": {
        "train_ddp": "train_DDP_loderunner_datastep_cylex",
        "eval_ddp": "eval_DDP_loderunner_datastep_cylex",
        "eval": "eval_loderunner_datastep_cylex"
    },
}


def train_simple_loderunner_epoch(
    channel_map: list,
    training_data: torch.utils.data.DataLoader,
    validation_data: torch.utils.data.DataLoader,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    loss_fn: torch.nn.Module,
    epochIDX: int,
    train_per_val: int,
    train_rcrd_filename: str,
    val_rcrd_filename: str,
    device: torch.device,
    verbose: bool = False,
) -> None:
    """Training and validation epochs on the LodeRunner architecture.

    Training and validation information is saved to successive CSV files.

    Args:
        channel_map (list): List mapping input/output channels for the model.
        training_data (torch.utils.data.DataLoader): training dataloader
        validation_data (torch.utils.data.DataLoader): validation dataloader
        model (torch.nn.Module): model to train
        optimizer (torch.optim.Optimizer): optimizer for training set
        loss_fn (torch.nn.Module): loss function for training set
        epochIDX (int): Index of current training epoch
        train_per_val (int): Number of Training epochs between each validation
        train_rcrd_filename (str): Name of CSV file to save training sample stats to
        val_rcrd_filename (str): Name of CSV file to save validation sample stats to
        device (torch.device): device index to select
        verbose (bool): Flag to print diagnostic output.
    """
    # Initialize things to save
    trainbatch_ID = 0
    valbatch_ID = 0

    train_batchsize = training_data.batch_size
    val_batchsize = validation_data.batch_size

    train_rcrd_filename = train_rcrd_filename.replace("<epochIDX>", f"{epochIDX:04d}")
    # Train on all training samples
    with open(train_rcrd_filename, "a") as train_rcrd_file:
        for traindata in training_data:
            trainbatch_ID += 1

            # Time each epoch and print to stdout
            if verbose:
                startTime = time.time()

            truth, pred, train_loss = train_loderunner_datastep(
                traindata, model, optimizer, loss_fn, device, channel_map
            )

            if verbose:
                endTime = time.time()
                batch_time = endTime - startTime
                print(
                    f"Batch {trainbatch_ID} time (seconds): {batch_time:.5f}", flush=True
                )

            if verbose:
                startTime = time.time()

            # Stack loss record and write using numpy
            batch_records = np.column_stack(
                [
                    np.full(train_batchsize, epochIDX),
                    np.full(train_batchsize, trainbatch_ID),
                    train_loss.detach().cpu().numpy().flatten(),
                ]
            )

            np.savetxt(train_rcrd_file, batch_records, fmt="%d, %d, %.8f")

            if verbose:
                endTime = time.time()
                record_time = endTime - startTime
                print(
                    f"Batch {trainbatch_ID} record time: {record_time:.5f}", flush=True
                )

    # Evaluate on all validation samples
    if epochIDX % train_per_val == 0:
        print("Validating...", epochIDX)
        val_rcrd_filename = val_rcrd_filename.replace("<epochIDX>", f"{epochIDX:04d}")
        with open(val_rcrd_filename, "a") as val_rcrd_file:
            with torch.no_grad():
                for valdata in validation_data:
                    valbatch_ID += 1
                    truth, pred, val_loss = eval_loderunner_datastep(
                        valdata, model, loss_fn, device, channel_map
                    )

                    # Stack loss record and write using numpy
                    batch_records = np.column_stack(
                        [
                            np.full(val_batchsize, epochIDX),
                            np.full(val_batchsize, valbatch_ID),
                            val_loss.detach().cpu().numpy().flatten(),
                        ]
                    )

                    np.savetxt(val_rcrd_file, batch_records, fmt="%d, %d, %.8f")


def train_scheduled_loderunner_epoch(
    training_data: torch.utils.data.DataLoader,
    validation_data: torch.utils.data.DataLoader,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    LRsched: torch.optim.lr_scheduler._LRScheduler | None,
    loss_fn: torch.nn.Module,
    epochIDX: int,
    train_per_val: int,
    train_rcrd_filename: str,
    val_rcrd_filename: str,
    device: torch.device,
    scheduled_prob: float,
) -> float:
    """Training and validation epoch for LodeRunner architecture with scheduled sampling.

    Updates the scheduled probability over time.

    Args:
        training_data (torch.utils.data.DataLoader): training dataloader
        validation_data (torch.utils.data.DataLoader): validation dataloader
        model (torch.nn.Module): model to train.
        optimizer (torch.optim.Optimizer): optimizer for training set.
        LRsched (torch.optim.lr_scheduler._LRScheduler): Learning-rate scheduler called
                                                         every training step.
                                                         ``None`` means no scheduler.
        loss_fn (torch.nn.Module): loss function for training set.
        epochIDX (int): Index of current training epoch.
        train_per_val (int): Number of training epochs between each validation.
        train_rcrd_filename (str): Name of CSV file to save training sample stats to.
        val_rcrd_filename (str): Name of CSV file to save validation sample stats to.
        device (torch.device): device index to select.
        scheduled_prob (float): Initial probability of using ground truth as input.

    Returns:
        scheduled_prob (float): Updated scheduled probability for the next epoch.
    """
    # Initialize variables for tracking batches
    trainbatch_ID = 0
    valbatch_ID = 0

    train_rcrd_filename = train_rcrd_filename.replace("<epochIDX>", f"{epochIDX:04d}")

    # Train on all training samples
    with open(train_rcrd_filename, "a") as train_rcrd_file:
        for traindata in training_data:
            trainbatch_ID += 1

            # Training step with scheduled sampling
            true_seq, pred_seq, train_losses = train_scheduled_loderunner_datastep(
                data=traindata,
                model=model,
                optimizer=optimizer,
                loss_fn=loss_fn,
                device=device,
                scheduled_prob=scheduled_prob,
            )

            # Increment the learning-rate scheduler
            if LRsched is not None:
                LRsched.step()

            # Save batch records to the training record file
            batch_records = np.column_stack(
                [
                    np.full(len(train_losses), epochIDX),
                    np.full(len(train_losses), trainbatch_ID),
                    train_losses.detach().cpu().numpy().flatten(),
                ]
            )
            np.savetxt(train_rcrd_file, batch_records, fmt="%d, %d, %.8f")

    # Evaluate on all validation samples
    if epochIDX % train_per_val == 0:
        print("Validating...", epochIDX)
        val_rcrd_filename = val_rcrd_filename.replace("<epochIDX>", f"{epochIDX:04d}")
        with open(val_rcrd_filename, "a") as val_rcrd_file:
            with torch.no_grad():
                for valdata in validation_data:
                    valbatch_ID += 1
                    truth, pred, val_losses = eval_scheduled_loderunner_datastep(
                        data=valdata,
                        model=model,
                        optimizer=optimizer,
                        loss_fn=loss_fn,
                        device=device,
                        scheduled_prob=scheduled_prob,
                    )

                    # Save validation batch records
                    batch_records = np.column_stack(
                        [
                            np.full(len(val_losses), epochIDX),
                            np.full(len(val_losses), valbatch_ID),
                            val_losses.detach().cpu().numpy().flatten(),
                        ]
                    )
                    np.savetxt(val_rcrd_file, batch_records, fmt="%d, %d, %.8f")

    # Return the updated scheduled probability
    return scheduled_prob


def train_LRsched_loderunner_epoch(
    channel_map: list,
    training_data: torch.utils.data.DataLoader,
    validation_data: torch.utils.data.DataLoader,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    loss_fn: torch.nn.Module,
    epochIDX: int,
    LRsched: torch.optim.lr_scheduler._LRScheduler | None,
    train_per_val: int,
    train_rcrd_filename: str,
    val_rcrd_filename: str,
    device: torch.device,
    verbose: bool = False,
) -> None:
    """Training and validation epoch on LodeRunner with LR-scheduler.

    Args:
        channel_map (list): List mapping input/output channels for the model.
        training_data (torch.utils.data.DataLoader): training dataloader
        validation_data (torch.utils.data.DataLoader): validation dataloader
        model (torch.nn.Module): model to train
        optimizer (torch.optim.Optimizer): optimizer for training set
        loss_fn (torch.nn.Module): loss function for training set
        LRsched (torch.optim.lr_scheduler._LRScheduler): Learning-rate scheduler called
                                                         every training step.
                                                         ``None`` means no scheduler.
        epochIDX (int): Index of current training epoch
        train_per_val (int): Number of Training epochs between each validation
        train_rcrd_filename (str): Name of CSV file to save training sample stats to
        val_rcrd_filename (str): Name of CSV file to save validation sample stats to
        device (torch.device): device index to select
        verbose (bool): Flag to print diagnostic output.
    """
    # Initialize things to save
    trainbatch_ID = 0
    valbatch_ID = 0

    train_batchsize = training_data.batch_size
    val_batchsize = validation_data.batch_size

    train_rcrd_filename = train_rcrd_filename.replace("<epochIDX>", f"{epochIDX:04d}")
    # Train on all training samples
    with open(train_rcrd_filename, "a") as train_rcrd_file:
        for traindata in training_data:
            trainbatch_ID += 1

            # Time each epoch and print to stdout
            if verbose:
                startTime = time.time()

            truth, pred, train_loss = train_loderunner_datastep(
                traindata, model, optimizer, loss_fn, device, channel_map
            )

            # Increment the learning-rate scheduler
            if LRsched is not None:
                LRsched.step()

            if verbose:
                endTime = time.time()
                batch_time = endTime - startTime
                print(
                    f"Batch {trainbatch_ID} time (seconds): {batch_time:.5f}", flush=True
                )

            if verbose:
                startTime = time.time()

            # Stack loss record and write using numpy
            batch_records = np.column_stack(
                [
                    np.full(train_batchsize, epochIDX),
                    np.full(train_batchsize, trainbatch_ID),
                    train_loss.detach().cpu().numpy().flatten(),
                ]
            )

            np.savetxt(train_rcrd_file, batch_records, fmt="%d, %d, %.8f")

            if verbose:
                endTime = time.time()
                record_time = endTime - startTime
                print(
                    f"Batch {trainbatch_ID} record time: {record_time:.5f}", flush=True
                )

    # Evaluate on all validation samples
    if epochIDX % train_per_val == 0:
        print("Validating...", epochIDX)
        val_rcrd_filename = val_rcrd_filename.replace("<epochIDX>", f"{epochIDX:04d}")
        with open(val_rcrd_filename, "a") as val_rcrd_file:
            with torch.no_grad():
                for valdata in validation_data:
                    valbatch_ID += 1
                    truth, pred, val_loss = eval_loderunner_datastep(
                        valdata, model, loss_fn, device, channel_map
                    )

                    # Stack loss record and write using numpy
                    batch_records = np.column_stack(
                        [
                            np.full(val_batchsize, epochIDX),
                            np.full(val_batchsize, valbatch_ID),
                            val_loss.detach().cpu().numpy().flatten(),
                        ]
                    )

                    np.savetxt(val_rcrd_file, batch_records, fmt="%d, %d, %.8f")


def train_DDP_loderunner_epoch(
    training_data: torch.utils.data.DataLoader,
    validation_data: torch.utils.data.DataLoader,
    num_train_batches: int,
    num_val_batches: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    loss_fn: torch.nn.Module,
    LRsched: torch.optim.lr_scheduler._LRScheduler | None,
    epochIDX: int,
    train_per_val: int,
    train_rcrd_filename: str,
    val_rcrd_filename: str,
    device: torch.device,
    rank: int,
    world_size: int,
    dataset: str = "pli",
    channel_map: list[int] | None = None,
    ema_model: torch.nn.Module = None,
    global_step: int = 0,
    ema_update_after_step: int = 1000,
    grad_clip: float = None,
) -> int:
    """Distributed data-parallel LodeRunner Epoch.

    Function to complete a training epoch on the LodeRunner architecture with
    fixed channels in the input and output. Training and validation information
    is saved to successive CSV files.

    Args:
        training_data (torch.utils.data.DataLoader): training dataloader
        validation_data (torch.utils.data.DataLoader): validation dataloader
        num_train_batches (int): Number of batches in training epoch
        num_val_batches (int): Number of batches in validation epoch
        model (torch.nn.Module): model to train
        channel_map (list[int]): list of channel indices to use
        optimizer (torch.optim.Optimizer): optimizer for training set
        loss_fn (torch.nn.Module): loss function for training set
        LRsched (torch.optim.lr_scheduler._LRScheduler): Learning-rate scheduler called
                                                         every training step.
                                                         ``None`` means no scheduler.
        epochIDX (int): Index of current training epoch
        train_per_val (int): Number of Training epochs between each validation
        train_rcrd_filename (str): Name of CSV file to save training sample stats to
        val_rcrd_filename (str): Name of CSV file to save validation sample stats to
        device (torch.device): device index to select
        rank (int): rank of process
        world_size (int): number of total processes
        dataset (string): name of dataset being analyzed. Options are "pli", "cylex",
                          and "pli_2frame".
        ema_model (torch.nn.Module): Optional EMA (``AveragedModel``) shadow of
            the underlying model, updated after each optimizer/scheduler step
            once ``global_step`` exceeds ``ema_update_after_step``. When ``None``
            no EMA update is performed.
        global_step (int): Global optimizer-step counter at the start of this
            epoch, persisted across continuation restarts so the EMA warmup
            schedule is continuous.
        ema_update_after_step (int): Only update the EMA once the global step
            exceeds this value (Diffusers warmup start).
        grad_clip (float | None): If not ``None``, clip the global gradient norm
            to this value before each optimizer step.

    Returns:
        int: The updated global optimizer-step counter after this epoch.

    """
    # Initialize things to save
    trainbatch_ID = 0
    valbatch_ID = 0

    # Resolve datastep functions at runtime (supports monkeypatching in tests)
    dataset_fns = DATASTEP_FN.get(dataset)
    if dataset_fns is None:
        raise ValueError(f"Unsupported dataset: {dataset}")

    train_fn = globals()[dataset_fns["train_ddp"]]
    eval_fn = globals()[dataset_fns["eval_ddp"]]

    train_uses_channel_map = "channel_map" in inspect.signature(train_fn).parameters
    eval_uses_channel_map = "channel_map" in inspect.signature(eval_fn).parameters

    if (train_uses_channel_map or eval_uses_channel_map) and channel_map is None:
        raise ValueError(
            f"Dataset '{dataset}' requires explicit channel_map but none was provided."
        )

    # Training loop
    model.train()
    train_rcrd_filename = train_rcrd_filename.replace("<epochIDX>", f"{epochIDX:04d}")
    with (
        open(train_rcrd_filename, "a") if rank == 0 else nullcontext()
    ) as train_rcrd_file:
        for trainbatch_ID, traindata in enumerate(training_data):
            # Stop when number of training batches is reached
            if trainbatch_ID >= num_train_batches:
                break

            # Training
            if train_uses_channel_map:
                truth, pred, train_losses = train_fn(
                    traindata,
                    model,
                    optimizer,
                    loss_fn,
                    device,
                    rank,
                    world_size,
                    channel_map,
                    grad_clip=grad_clip,
                )
            else:
                truth, pred, train_losses = train_fn(
                    traindata, model, optimizer, loss_fn, device, rank, world_size, grad_clip=grad_clip
                )

            # Increment the learning-rate scheduler
            if LRsched is not None:
                LRsched.step()

            # Advance the global optimizer-step counter and, once past the
            # warmup start, update the EMA shadow model. Ordering matches the
            # ArtIMich recipe:
            #   backward -> clip -> optimizer.step -> LRsched.step -> ema.update
            global_step += 1
            if ema_model is not None and global_step > ema_update_after_step:
                # Update EMA from the underlying (unwrapped) model when DDP.
                source = model.module if hasattr(model, "module") else model
                ema_model.update_parameters(source)

            # Save training record (rank 0 only)
            if rank == 0:
                batch_records = np.column_stack(
                    [
                        np.full(len(train_losses), epochIDX),
                        np.full(len(train_losses), trainbatch_ID),
                        train_losses.cpu().numpy().flatten(),
                    ]
                )
                np.savetxt(train_rcrd_file, batch_records, fmt="%d, %d, %.8f")

    # Validation loop
    if epochIDX % train_per_val == 0:
        print("Validating...", epochIDX)
        val_rcrd_filename = val_rcrd_filename.replace("<epochIDX>", f"{epochIDX:04d}")
        model.eval()
        with (
            open(val_rcrd_filename, "a") if rank == 0 else nullcontext()
        ) as val_rcrd_file:
            with torch.no_grad():
                for valbatch_ID, valdata in enumerate(validation_data):
                    # Stop when number of training batches is reached
                    if valbatch_ID >= num_val_batches:
                        break
                    
                    if eval_uses_channel_map:
                        end_img, pred_img, val_losses = eval_fn(
                            valdata,
                            model,
                            loss_fn,
                            device,
                            rank,
                            world_size,
                            channel_map,
                        )
                    else:
                        end_img, pred_img, val_losses = eval_fn(
                            valdata,
                            model,
                            loss_fn,
                            device,
                            rank,
                            world_size,
                        )


                    # Save validation record (rank 0 only)
                    if rank == 0:
                        batch_records = np.column_stack(
                            [
                                np.full(len(val_losses), epochIDX),
                                np.full(len(val_losses), valbatch_ID),
                                val_losses.cpu().numpy().flatten(),
                            ]
                        )
                        np.savetxt(val_rcrd_file, batch_records, fmt="%d, %d, %.8f")

    return global_step


def eval_loderunner_epoch(
    testing_data: torch.utils.data.DataLoader,
    num_test_batches: int,
    model: torch.nn.Module,
    channel_map: list[int],
    loss_fn: torch.nn.Module,
    epochIDX: int,
    test_rcrd_filename: str,
    device: torch.device,
    dataset: str = "pli",
) -> None:
    """LodeRunner Evaluation-Only Epoch.

    Function to complete a testing epoch on the LodeRunner architecture with
    fixed channels in the input and output. Testing information is saved to successive
    CSV files.

    Args:
        testing_data (torch.utils.data.DataLoader): testing dataloader
        num_test_batches (int): Number of batches in training epoch
        model (torch.nn.Module): model to train
        channel_map (list[int]): list of channel indices to use
        loss_fn (torch.nn.Module): loss function for training set
        epochIDX (int): Index of current training epoch
        test_rcrd_filename (str): Name of CSV file to save testing sample stats to
        device (torch.device): device index to select
        dataset (str): Name of the LodeRunner dataset/datastep family.

    """
    # Initialize things to save
    testbatch_ID = 0

    # Testing loop
    model.eval()
    test_rcrd_filename = test_rcrd_filename.replace("<epochIDX>", f"{epochIDX:04d}")

    # Get correct datastep function
    dataset_fns = DATASTEP_FN.get(dataset)
    if dataset_fns is None:
        raise ValueError(f"Unsupported dataset: {dataset}")

    eval_fn = globals()[dataset_fns["eval"]]

    with open(test_rcrd_filename, "a") as test_rcrd_file, torch.inference_mode():
        for testbatch_ID, testdata in enumerate(testing_data):
            # Stop when number of training batches is reached
            if testbatch_ID >= num_test_batches:
                break

            # Perform a single test step
            end_img, pred_img, test_losses = eval_fn(
                testdata,
                model,
                loss_fn,
                device,
                channel_map,
            )

            # Save testing record
            batch_records = np.column_stack(
                [
                    np.full(len(test_losses), epochIDX),
                    np.full(len(test_losses), testbatch_ID),
                    test_losses.cpu().detach().numpy().flatten(),
                ]
            )
            np.savetxt(test_rcrd_file, batch_records, fmt="%d, %d, %.8f")


def _write_tagged_records(
    rcrd_file: object,
    epochIDX: int,
    batchID: int,
    losses: torch.Tensor,
    dataset_ids: torch.Tensor,
) -> None:
    """Append ``epoch, batch, loss, dataset`` rows to an open record file.

    Args:
        rcrd_file (object): Open text file to append to.
        epochIDX (int): Current epoch.
        batchID (int): Current batch index.
        losses (torch.Tensor): Per-sample losses gathered over ranks.
        dataset_ids (torch.Tensor): Matching per-sample dataset IDs.
    """
    losses = losses.cpu().numpy().flatten()
    names = [DATASET_NAMES.get(int(i), str(int(i))) for i in dataset_ids.cpu()]
    for loss, name in zip(losses, names):
        rcrd_file.write(f"{epochIDX:d}, {batchID:d}, {loss:.8f}, {name}\n")


def train_DDP_loderunner_multidataset_epoch(
    training_data: torch.utils.data.DataLoader,
    validation_data: torch.utils.data.DataLoader,
    num_train_batches: int,
    num_val_batches: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    loss_fn: torch.nn.Module,
    LRsched: torch.optim.lr_scheduler._LRScheduler | None,
    epochIDX: int,
    train_per_val: int,
    train_rcrd_filename: str,
    val_rcrd_filename: str,
    device: torch.device,
    rank: int,
    world_size: int,
    ema_model: torch.nn.Module = None,
    global_step: int = 0,
    ema_update_after_step: int = 1000,
    grad_clip: float = None,
) -> int:
    """DDP 2-frame LodeRunner epoch over mixed, variable-channel datasets.

    Same loop as :func:`train_DDP_loderunner_epoch` (LR step every batch,
    warmup-EMA update, validation every ``train_per_val`` epochs), but for
    batches from :mod:`yoke.datasets.pagosa_2frame`: each batch carries its
    own channel map and dataset tag. Record CSV rows gain a fourth column
    naming the source dataset, e.g. ``12, 340, 0.00123400, cyl``.

    Args:
        training_data (torch.utils.data.DataLoader): Training dataloader.
        validation_data (torch.utils.data.DataLoader): Validation dataloader.
        num_train_batches (int): Number of batches in the training epoch.
        num_val_batches (int): Number of batches in the validation epoch.
        model (torch.nn.Module): Model to train.
        optimizer (torch.optim.Optimizer): Optimizer.
        loss_fn (torch.nn.Module): Elementwise loss function.
        LRsched (torch.optim.lr_scheduler._LRScheduler): Scheduler stepped every
            training batch. ``None`` means no scheduler.
        epochIDX (int): Index of the current epoch.
        train_per_val (int): Training epochs between validations.
        train_rcrd_filename (str): Training record CSV name (``<epochIDX>`` is
            substituted).
        val_rcrd_filename (str): Validation record CSV name.
        device (torch.device): Device to run on.
        rank (int): Rank of this process.
        world_size (int): Number of DDP processes.
        ema_model (torch.nn.Module): Optional EMA shadow, updated after each step
            once ``global_step`` exceeds ``ema_update_after_step``.
        global_step (int): Optimizer-step counter at the start of the epoch.
        ema_update_after_step (int): Global step after which EMA updates begin.
        grad_clip (float | None): Optional global gradient-norm clip value.

    Returns:
        int: The updated global optimizer-step counter.
    """
    model.train()
    train_rcrd_filename = train_rcrd_filename.replace("<epochIDX>", f"{epochIDX:04d}")
    with (
        open(train_rcrd_filename, "a") if rank == 0 else nullcontext()
    ) as train_rcrd_file:
        for trainbatch_ID, traindata in enumerate(training_data):
            if trainbatch_ID >= num_train_batches:
                break

            step_out = train_DDP_loderunner_2frame_varchan_datastep(
                traindata,
                model,
                optimizer,
                loss_fn,
                device,
                rank,
                world_size,
                grad_clip=grad_clip,
            )
            _, _, train_losses, train_ids = step_out

            if LRsched is not None:
                LRsched.step()

            # Same ordering as train_DDP_loderunner_epoch:
            #   backward -> clip -> optimizer.step -> LRsched.step -> ema.update
            global_step += 1
            if ema_model is not None and global_step > ema_update_after_step:
                source = model.module if hasattr(model, "module") else model
                ema_model.update_parameters(source)

            if rank == 0:
                _write_tagged_records(
                    train_rcrd_file, epochIDX, trainbatch_ID, train_losses, train_ids
                )

    if epochIDX % train_per_val == 0:
        print("Validating...", epochIDX)
        val_rcrd_filename = val_rcrd_filename.replace("<epochIDX>", f"{epochIDX:04d}")
        model.eval()
        with (
            open(val_rcrd_filename, "a") if rank == 0 else nullcontext()
        ) as val_rcrd_file:
            with torch.no_grad():
                for valbatch_ID, valdata in enumerate(validation_data):
                    if valbatch_ID >= num_val_batches:
                        break

                    step_out = eval_DDP_loderunner_2frame_varchan_datastep(
                        valdata, model, loss_fn, device, rank, world_size
                    )
                    _, _, val_losses, val_ids = step_out

                    if rank == 0:
                        _write_tagged_records(
                            val_rcrd_file, epochIDX, valbatch_ID, val_losses, val_ids
                        )

    return global_step
