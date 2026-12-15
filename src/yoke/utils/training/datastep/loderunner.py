"""Functions for training and evaluation datasteps for Loderunner.

This module provides functions to perform single training or evaluation steps on a
Loderunner model. The training methods for Loderunner are still developing so multiple
possible training methods are provided.
"""

import torch
import torch.distributed as dist
import random


def train_loderunner_datastep(
    data: tuple,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    loss_fn: torch.nn.Module,
    device: torch.device,
    channel_map: list[int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A training step for which the data is of multi-input, multi-output type.

    This is currently a proto-type function to get the LodeRunner architecture
    training on a non-variable set of channels.

    Args:
        data (tuple): tuple of model input, corresponding ground truth, and lead time
        model (torch.nn.Module): model to train
        optimizer (torch.optim.Optimizer): optimizer for training set
        loss_fn (torch.nn.Module): loss function for training set
        device (torch.device): device index to select
        channel_map (list): list of channel indices to use

    Returns:
        end_img (torch.Tensor): Ground truth end image
        pred_img (torch.Tensor): Predicted end image
        per_sample_loss (torch.Tensor): Per-sample loss for the batch
    """
    # Set model to train
    model.train()

    # Extract data
    (start_img, end_img, Dt) = data

    start_img = start_img.to(device, non_blocking=True)
    Dt = Dt.to(torch.float32).to(device, non_blocking=True)
    end_img = end_img.to(device, non_blocking=True)

    # For our first LodeRunner training on the lsc240420 dataset the input and
    # output prediction variables are fixed.
    #
    # Both in_vars and out_vars correspond to indices for every variable in
    # this training setup...
    #
    # in_vars = ['density_case',
    #            'density_cushion',
    #            'density_maincharge',
    #            'density_outside_air',
    #            'density_striker',
    #            'density_throw',
    #            'Uvelocity',
    #            'Wvelocity']
    in_vars = torch.tensor(channel_map).to(device, non_blocking=True)
    out_vars = torch.tensor(channel_map).to(device, non_blocking=True)

    # Perform a forward pass
    # NOTE: If training on GPU model should have already been moved to GPU
    # prior to initalizing optimizer.
    pred_img = model(start_img, in_vars, out_vars, Dt)

    # Expecting to use a *reduction="none"* loss function so we can track loss
    # between individual samples. However, this will make the loss be computed
    # element-wise so we need to still average over the (channel, height,
    # width) dimensions to get the per-sample loss.
    loss = loss_fn(pred_img, end_img)
    per_sample_loss = loss.mean(dim=[1, 2, 3])  # Shape: (batch_size,)

    # Perform backpropagation and update the weights
    optimizer.zero_grad(set_to_none=True)  # Possible speed-up
    loss.mean().backward()
    optimizer.step()

    return end_img, pred_img, per_sample_loss


def train_scheduled_loderunner_datastep(
    data: tuple,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    loss_fn: torch.nn.Module,
    device: torch.device,
    scheduled_prob: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Trainning step for LodeRunner with scheduled sampling.

    This training step implements scheduled sampling, where the model
    can either use the ground truth image or its own prediction as input.

    Args:
        data (tuple): Sequence of images in (img_seq, Dt) tuple.
        model (loaded pytorch model): model to train.
        optimizer (torch.optim): optimizer for training set.
        loss_fn (torch.nn Loss Function): loss function for training set.
        device (torch.device): device index to select.
        scheduled_prob (float): Probability of using the ground truth as input.

    Returns:
        img_seq (torch.Tensor): Ground truth image sequence.
        pred_seq (torch.Tensor): Predicted image sequence.
        per_sample_loss (torch.Tensor): Per-sample loss for the batch.
    """
    # Set model to train
    model.train()

    # Extract data
    img_seq, Dt = data

    # [B, S, C, H, W] where S=seq-length
    img_seq = img_seq.to(device, non_blocking=True)
    # [B, 1]
    Dt = Dt.to(device, non_blocking=True)

    # Input and output variable indices
    in_vars = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7]).to(device, non_blocking=True)
    out_vars = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7]).to(device, non_blocking=True)

    # Storage for predictions at each timestep
    pred_seq = []

    # Unbind and iterate over slices in sequence-length dimension
    # NOTE: we exclude img_seq[:, :-1] since we don't have the next
    #   timestep to compare to.
    for k, k_img in enumerate(torch.unbind(img_seq[:, :-1], dim=1)):
        if k == 0:
            # Forward pass for the initial step
            pred_img = model(k_img, in_vars, out_vars, Dt)
        else:
            # Apply scheduled sampling
            if random.random() < scheduled_prob:
                current_input = k_img
            else:
                current_input = pred_img

            pred_img = model(current_input, in_vars, out_vars, Dt)

        # Store the prediction
        pred_seq.append(pred_img)

    # Combine predictions into a tensor of shape [B, SeqLength, C, H, W]
    pred_seq = torch.stack(pred_seq, dim=1)

    # Compute loss
    loss = loss_fn(pred_seq, img_seq[:, 1:])
    per_sample_loss = loss.mean(dim=[1, 2, 3, 4])  # Shape: (batch_size,)

    # Perform backpropagation and update the weights
    optimizer.zero_grad(set_to_none=True)  # Possible speed-up
    loss.mean().backward()
    optimizer.step()

    return img_seq[:, 1:], pred_seq, per_sample_loss


def train_DDP_loderunner_datastep(
    data: tuple,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    loss_fn: torch.nn.Module,
    device: torch.device,
    rank: int,
    world_size: int,
    channel_map: list[int] = [0, 1, 2, 3, 4, 5, 6, 7],
    grad_clip: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A DDP-compatible training step for multi-input, multi-output data.

    Args:
        data (tuple): tuple of model input, corresponding ground truth, and lead time
        model (loaded pytorch model): model to train
        optimizer (torch.optim): optimizer for training set
        loss_fn (torch.nn Loss Function): loss function for training set
        channel_map (list): list of channel indices to use
        device (torch.device): device index to select
        rank (int): Rank of device
        world_size (int): Number of total DDP processes
        grad_clip (float | None): If not ``None``, clip the global gradient norm
            to this value (via :func:`torch.nn.utils.clip_grad_norm_`) before the
            optimizer step.

    Returns:
        end_img (torch.Tensor): Ground truth end image
        pred_img (torch.Tensor): Predicted end image
        all_losses (torch.Tensor): Concatenated per-sample losses from all processes
    """
    # Set model to train mode
    model.train()

    # Extract data
    start_img, end_img, Dt = data
    start_img = start_img.to(device, non_blocking=True)
    Dt = Dt.to(device, non_blocking=True)
    end_img = end_img.to(device, non_blocking=True)

    # Fixed input and output variable indices
    in_vars = torch.tensor(channel_map).to(device, non_blocking=True)
    out_vars = torch.tensor(channel_map).to(device, non_blocking=True)

    # Forward pass
    pred_img = model(start_img, in_vars, out_vars, Dt)

    # Compute loss
    loss = loss_fn(pred_img, end_img)
    per_sample_loss = loss.mean(dim=[1, 2, 3])  # Per-sample loss

    # Backward pass and optimization
    optimizer.zero_grad(set_to_none=True)
    loss.mean().backward()

    # Optional gradient-norm clipping (matches the ArtIMich recipe at 1.0).
    if grad_clip is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

    optimizer.step()

    # Gather per-sample losses from all processes
    gathered_losses = [torch.zeros_like(per_sample_loss) for _ in range(world_size)]
    dist.all_gather(gathered_losses, per_sample_loss)

    # Rank 0 concatenates and saves or returns all losses
    if rank == 0:
        all_losses = torch.cat(gathered_losses, dim=0)  # Shape: (total_batch_size,)
    else:
        all_losses = None

    return end_img, pred_img, all_losses


def train_DDP_loderunner_datastep_cylex(
    data: tuple,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    loss_fn: torch.nn.Module,
    device: torch.device,
    rank: int,
    world_size: int,
    channel_map: list[int] = None,
    grad_clip: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """A DDP-compatible training step for multi-input, multi-output data.

    Args:
        data (tuple): tuple of model input, corresponding ground truth, and lead time
        model (loaded pytorch model): model to train
        optimizer (torch.optim): optimizer for training set
        loss_fn (torch.nn Loss Function): loss function for training set
        device (torch.device): device index to select
        rank (int): Rank of device
        world_size (int): Number of total DDP processes
        channel_map (list): unused; channel map is unpacked from ``data``.
        grad_clip (float | None): If not ``None``, clip the global gradient norm
            to this value before the optimizer step.
    """
    # Extract data
    start_img, channel_map, end_img, channel_map, Dt = data

    start_img = start_img.to(device, non_blocking=True)
    Dt = Dt.to(device, non_blocking=True)
    end_img = end_img.to(device, non_blocking=True)

    # Set model to train mode
    model.train()

    # Map input and output variable indices according to channel map
    in_vars = torch.tensor(channel_map).flatten().to(device, non_blocking=True)
    out_vars = torch.tensor(channel_map).flatten().to(device, non_blocking=True)

    # Forward pass
    pred_img = model(start_img, in_vars, out_vars, Dt)

    # Compute loss
    loss = loss_fn(pred_img, end_img)
    per_sample_loss = loss.mean(dim=[1, 2, 3])  # Per-sample loss

    # Backward pass and optimization
    optimizer.zero_grad(set_to_none=True)
    loss.mean().backward()

    # Optional gradient-norm clipping.
    if grad_clip is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

    optimizer.step()

    # Gather per-sample losses from all processes
    gathered_losses = [torch.zeros_like(per_sample_loss) for _ in range(world_size)]
    dist.all_gather(gathered_losses, per_sample_loss)

    # Rank 0 concatenates and saves or returns all losses
    if rank == 0:
        all_losses = torch.cat(gathered_losses, dim=0)  # Shape: (total_batch_size,)

    else:
        all_losses = None

    # Free memory
    del in_vars, out_vars
    torch.cuda.empty_cache()

    return end_img, pred_img, all_losses


def train_DDP_loderunner_2frame_datastep(
    data: tuple,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    loss_fn: torch.nn.Module,
    device: torch.device,
    rank: int,
    world_size: int,
    channel_map: list[int] = [0, 1, 2, 3, 4, 5, 6, 7],
    grad_clip: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A DDP training step for the 2-input-frame / 1-output-frame path.

    Consumes a batch from :class:`LSC_rho2rho_temporal_2frame_DataSet` and
    trains a :class:`LodeRunnerViT` built with ``num_input_frames == 2``.

    Args:
        data (tuple): ``(input_frames, target_frame, lead_times)`` where
            ``input_frames`` is ``(B, 2, C, H, W)`` ordered ``[x_{t-1}, x_t]``,
            ``target_frame`` is ``(B, C, H, W)``, and ``lead_times`` is
            ``(B, 2) = (dt_in, dt_out)``.
        model (torch.nn.Module): model to train (``num_input_frames == 2``).
        optimizer (torch.optim.Optimizer): optimizer for training set.
        loss_fn (torch.nn.Module): loss function for training set.
        device (torch.device): device index to select.
        rank (int): Rank of device.
        world_size (int): Number of total DDP processes.
        channel_map (list[int]): list of channel indices to use.
        grad_clip (float | None): If not ``None``, clip the global gradient norm
            to this value before the optimizer step.

    Returns:
        end_img (torch.Tensor): Ground truth target image.
        pred_img (torch.Tensor): Predicted target image.
        all_losses (torch.Tensor): Concatenated per-sample losses from all ranks.
    """
    model.train()

    input_frames, end_img, lead_times = data
    input_frames = input_frames.to(device, non_blocking=True)
    lead_times = lead_times.to(torch.float32).to(device, non_blocking=True)
    end_img = end_img.to(device, non_blocking=True)

    in_vars = torch.tensor(channel_map).to(device, non_blocking=True)
    out_vars = torch.tensor(channel_map).to(device, non_blocking=True)

    # Forward pass through the 2-in/1-out model.
    pred_img = model(input_frames, in_vars, out_vars, lead_times)

    loss = loss_fn(pred_img, end_img)
    per_sample_loss = loss.mean(dim=[1, 2, 3])

    optimizer.zero_grad(set_to_none=True)
    loss.mean().backward()

    if grad_clip is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

    optimizer.step()

    gathered_losses = [torch.zeros_like(per_sample_loss) for _ in range(world_size)]
    dist.all_gather(gathered_losses, per_sample_loss)

    if rank == 0:
        all_losses = torch.cat(gathered_losses, dim=0)
    else:
        all_losses = None

    return end_img, pred_img, all_losses


def eval_DDP_loderunner_2frame_datastep(
    data: tuple,
    model: torch.nn.Module,
    loss_fn: torch.nn.Module,
    device: torch.device,
    rank: int,
    world_size: int,
    channel_map: list[int] = [0, 1, 2, 3, 4, 5, 6, 7],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A DDP evaluation step for the 2-input-frame / 1-output-frame path.

    Args:
        data (tuple): ``(input_frames, target_frame, lead_times)`` as produced
            by :class:`LSC_rho2rho_temporal_2frame_DataSet`.
        model (torch.nn.Module): model to evaluate (``num_input_frames == 2``).
        loss_fn (torch.nn.Module): loss function for evaluation.
        device (torch.device): device index to select.
        rank (int): Rank of device.
        world_size (int): Total number of DDP processes.
        channel_map (list[int]): list of channel indices to use.

    Returns:
        end_img (torch.Tensor): Ground truth target image.
        pred_img (torch.Tensor): Predicted target image.
        all_losses (torch.Tensor): Concatenated per-sample losses from all ranks.
    """
    model.eval()

    input_frames, end_img, lead_times = data
    input_frames = input_frames.to(device, non_blocking=True)
    lead_times = lead_times.to(torch.float32).to(device, non_blocking=True)
    end_img = end_img.to(device, non_blocking=True)

    in_vars = torch.tensor(channel_map).to(device, non_blocking=True)
    out_vars = torch.tensor(channel_map).to(device, non_blocking=True)

    with torch.no_grad():
        pred_img = model(input_frames, in_vars, out_vars, lead_times)

    loss = loss_fn(pred_img, end_img)
    per_sample_loss = loss.mean(dim=[1, 2, 3])

    gathered_losses = [torch.zeros_like(per_sample_loss) for _ in range(world_size)]
    dist.all_gather(gathered_losses, per_sample_loss)

    if rank == 0:
        all_losses = torch.cat(gathered_losses, dim=0)
    else:
        all_losses = None

    return end_img, pred_img, all_losses


def train_DDP_loderunner_2frame_lp_datastep(
    data: tuple,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    loss_fn: torch.nn.Module,
    device: torch.device,
    rank: int,
    world_size: int,
    channel_map: list[int] = [0, 1, 2, 3, 4, 5, 6, 7],
    grad_clip: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A DDP training step for the 2-frame path using a per-channel ``LpLoss``.

    Identical plumbing to :func:`train_DDP_loderunner_2frame_datastep` but tuned
    to the UMich WAMRViT loss convention
    (:class:`yoke.losses.lp_loss.LpLoss`). ``loss_fn`` is expected to return the
    per-``(B, C)`` L2 norm (``reduction="none"``). The backward pass minimizes
    the mean over batch *and* channel (matching the reference
    ``reduce_dims=[0, 1], reductions="mean"`` and its effective learning-rate
    scaling), while the per-sample value recorded/gathered is the mean over the
    channel axis (``(B,)``), so the epoch CSV stays on the same scale as the
    optimized objective.

    Args:
        data (tuple): ``(input_frames, target_frame, lead_times)`` where
            ``input_frames`` is ``(B, 2, C, H, W)`` ordered ``[x_{t-1}, x_t]``,
            ``target_frame`` is ``(B, C, H, W)``, and ``lead_times`` is
            ``(B, 2) = (dt_in, dt_out)``.
        model (torch.nn.Module): model to train (``num_input_frames == 2``).
        optimizer (torch.optim.Optimizer): optimizer for training set.
        loss_fn (torch.nn.Module): per-channel loss returning a ``(B, C)`` tensor
            (e.g. ``LpLoss(reduction="none")``).
        device (torch.device): device index to select.
        rank (int): Rank of device.
        world_size (int): Number of total DDP processes.
        channel_map (list[int]): list of channel indices to use.
        grad_clip (float | None): If not ``None``, clip the global gradient norm
            to this value before the optimizer step.

    Returns:
        end_img (torch.Tensor): Ground truth target image.
        pred_img (torch.Tensor): Predicted target image.
        all_losses (torch.Tensor): Concatenated per-sample losses (mean over the
            channel axis) from all ranks.
    """
    model.train()

    input_frames, end_img, lead_times = data
    input_frames = input_frames.to(device, non_blocking=True)
    lead_times = lead_times.to(torch.float32).to(device, non_blocking=True)
    end_img = end_img.to(device, non_blocking=True)

    in_vars = torch.tensor(channel_map).to(device, non_blocking=True)
    out_vars = torch.tensor(channel_map).to(device, non_blocking=True)

    # Forward pass through the 2-in/1-out model.
    pred_img = model(input_frames, in_vars, out_vars, lead_times)

    # Per-(B, C) L2 norm from the LpLoss (reduction="none").
    per_channel_loss = loss_fn(pred_img, end_img)  # (B, C)
    # Per-sample loss for recording/gathering: mean over the channel axis.
    per_sample_loss = per_channel_loss.mean(dim=1)  # (B,)

    optimizer.zero_grad(set_to_none=True)
    # Backprop on the mean over batch and channel (reference convention).
    per_channel_loss.mean().backward()

    if grad_clip is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

    optimizer.step()

    gathered_losses = [torch.zeros_like(per_sample_loss) for _ in range(world_size)]
    dist.all_gather(gathered_losses, per_sample_loss)

    if rank == 0:
        all_losses = torch.cat(gathered_losses, dim=0)
    else:
        all_losses = None

    return end_img, pred_img, all_losses


def eval_DDP_loderunner_2frame_lp_datastep(
    data: tuple,
    model: torch.nn.Module,
    loss_fn: torch.nn.Module,
    device: torch.device,
    rank: int,
    world_size: int,
    channel_map: list[int] = [0, 1, 2, 3, 4, 5, 6, 7],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A DDP evaluation step for the 2-frame path using a per-channel ``LpLoss``.

    Evaluation counterpart to
    :func:`train_DDP_loderunner_2frame_lp_datastep`. ``loss_fn`` returns the
    per-``(B, C)`` norm (``reduction="none"``) and the recorded/gathered
    per-sample value is the mean over the channel axis.

    Args:
        data (tuple): ``(input_frames, target_frame, lead_times)`` as produced
            by :class:`LSC_rho2rho_temporal_2frame_DataSet`.
        model (torch.nn.Module): model to evaluate (``num_input_frames == 2``).
        loss_fn (torch.nn.Module): per-channel loss returning a ``(B, C)`` tensor
            (e.g. ``LpLoss(reduction="none")``).
        device (torch.device): device index to select.
        rank (int): Rank of device.
        world_size (int): Total number of DDP processes.
        channel_map (list[int]): list of channel indices to use.

    Returns:
        end_img (torch.Tensor): Ground truth target image.
        pred_img (torch.Tensor): Predicted target image.
        all_losses (torch.Tensor): Concatenated per-sample losses (mean over the
            channel axis) from all ranks.
    """
    model.eval()

    input_frames, end_img, lead_times = data
    input_frames = input_frames.to(device, non_blocking=True)
    lead_times = lead_times.to(torch.float32).to(device, non_blocking=True)
    end_img = end_img.to(device, non_blocking=True)

    in_vars = torch.tensor(channel_map).to(device, non_blocking=True)
    out_vars = torch.tensor(channel_map).to(device, non_blocking=True)

    with torch.no_grad():
        pred_img = model(input_frames, in_vars, out_vars, lead_times)

    per_channel_loss = loss_fn(pred_img, end_img)  # (B, C)
    per_sample_loss = per_channel_loss.mean(dim=1)  # (B,)

    gathered_losses = [torch.zeros_like(per_sample_loss) for _ in range(world_size)]
    dist.all_gather(gathered_losses, per_sample_loss)

    if rank == 0:
        all_losses = torch.cat(gathered_losses, dim=0)
    else:
        all_losses = None

    return end_img, pred_img, all_losses


####################################
# Evaluating on a Datastep
####################################
def eval_loderunner_datastep(
    data: tuple,
    model: torch.nn.Module,
    loss_fn: torch.nn.Module,
    device: torch.device,
    channel_map: list[int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """An evaluation step for which the data is of multi-input, multi-output type.

    This is currently a proto-type function to get the LodeRunner architecture
    training on a non-variable set of channels.

    Args:
        data (tuple): tuple of model input, corresponding ground truth, and lead time
        model (torch.nn.Module): model to evaluate
        loss_fn (torch.nn.Module): loss function for evaluation
        device (torch.device): device index to select
        channel_map (list[int]): list of channel indices to use

    Returns:
        end_img (torch.Tensor): Ground truth end image
        pred_img (torch.Tensor): Predicted end image
        per_sample_loss (torch.Tensor): Per-sample loss for the batch

    """
    # Set model to train
    model.eval()

    # Extract data
    (start_img, end_img, Dt) = data
    start_img = start_img.to(device, non_blocking=True)
    Dt = Dt.to(device, non_blocking=True)

    end_img = end_img.to(device, non_blocking=True)

    # For our first LodeRunner training on the lsc240420 dataset the input and
    # output prediction variables are fixed.
    #
    # Both in_vars and out_vars correspond to indices for every variable in
    # this training setup...
    #
    # in_vars = ['density_case',
    #            'density_cushion',
    #            'density_maincharge',
    #            'density_outside_air',
    #            'density_striker',
    #            'density_throw',
    #            'Uvelocity',
    #            'Wvelocity']
    in_vars = torch.tensor(channel_map).to(device, non_blocking=True)
    out_vars = torch.tensor(channel_map).to(device, non_blocking=True)

    # Perform a forward pass
    # NOTE: If training on GPU model should have already been moved to GPU
    # prior to initalizing optimizer.
    pred_img = model(start_img, in_vars, out_vars, Dt)

    # Expecting to use a *reduction="none"* loss function so we can track loss
    # between individual samples. However, this will make the loss be computed
    # element-wise so we need to still average over the (channel, height,
    # width) dimensions to get the per-sample loss.
    loss = loss_fn(pred_img, end_img)
    per_sample_loss = loss.mean(dim=[1, 2, 3])  # Shape: (batch_size,)

    return end_img, pred_img, per_sample_loss


def eval_loderunner_2frame_datastep(
    data: tuple,
    model: torch.nn.Module,
    loss_fn: torch.nn.Module,
    device: torch.device,
    channel_map: list[int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A single-process evaluation step for the 2-input-frame path.

    Non-DDP counterpart to :func:`eval_DDP_loderunner_2frame_datastep`, used by
    :func:`yoke.utils.training.epoch.loderunner.eval_loderunner_epoch` for
    post-training evaluation. ``loss_fn`` is elementwise (``reduction="none"``).

    Args:
        data (tuple): ``(input_frames, target_frame, lead_times)`` as produced
            by :class:`LSC_rho2rho_temporal_2frame_DataSet`.
        model (torch.nn.Module): model to evaluate (``num_input_frames == 2``).
        loss_fn (torch.nn.Module): elementwise loss function for evaluation.
        device (torch.device): device index to select.
        channel_map (list[int]): list of channel indices to use.

    Returns:
        end_img (torch.Tensor): Ground truth target image.
        pred_img (torch.Tensor): Predicted target image.
        per_sample_loss (torch.Tensor): Per-sample loss for the batch.
    """
    model.eval()

    input_frames, end_img, lead_times = data
    input_frames = input_frames.to(device, non_blocking=True)
    lead_times = lead_times.to(torch.float32).to(device, non_blocking=True)
    end_img = end_img.to(device, non_blocking=True)

    in_vars = torch.tensor(channel_map).to(device, non_blocking=True)
    out_vars = torch.tensor(channel_map).to(device, non_blocking=True)

    with torch.no_grad():
        pred_img = model(input_frames, in_vars, out_vars, lead_times)

    # Elementwise loss, averaged over (channel, height, width) per sample.
    loss = loss_fn(pred_img, end_img)
    per_sample_loss = loss.mean(dim=[1, 2, 3])

    return end_img, pred_img, per_sample_loss


def eval_loderunner_2frame_lp_datastep(
    data: tuple,
    model: torch.nn.Module,
    loss_fn: torch.nn.Module,
    device: torch.device,
    channel_map: list[int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A single-process 2-frame evaluation step using a per-channel ``LpLoss``.

    Non-DDP counterpart to :func:`eval_DDP_loderunner_2frame_lp_datastep`.
    ``loss_fn`` returns the per-``(B, C)`` norm (``reduction="none"``) and the
    per-sample value is the mean over the channel axis.

    Args:
        data (tuple): ``(input_frames, target_frame, lead_times)`` as produced
            by :class:`LSC_rho2rho_temporal_2frame_DataSet`.
        model (torch.nn.Module): model to evaluate (``num_input_frames == 2``).
        loss_fn (torch.nn.Module): per-channel loss returning a ``(B, C)`` tensor
            (e.g. ``LpLoss(reduction="none")``).
        device (torch.device): device index to select.
        channel_map (list[int]): list of channel indices to use.

    Returns:
        end_img (torch.Tensor): Ground truth target image.
        pred_img (torch.Tensor): Predicted target image.
        per_sample_loss (torch.Tensor): Per-sample loss (mean over the channel
            axis) for the batch.
    """
    model.eval()

    input_frames, end_img, lead_times = data
    input_frames = input_frames.to(device, non_blocking=True)
    lead_times = lead_times.to(torch.float32).to(device, non_blocking=True)
    end_img = end_img.to(device, non_blocking=True)

    in_vars = torch.tensor(channel_map).to(device, non_blocking=True)
    out_vars = torch.tensor(channel_map).to(device, non_blocking=True)

    with torch.no_grad():
        pred_img = model(input_frames, in_vars, out_vars, lead_times)

    per_channel_loss = loss_fn(pred_img, end_img)  # (B, C)
    per_sample_loss = per_channel_loss.mean(dim=1)  # (B,)

    return end_img, pred_img, per_sample_loss


def eval_loderunner_datastep_cylex(
    data: tuple,
    model: torch.nn.Module,
    loss_fn: torch.nn.Module,
    device: torch.device,
    channel_map: None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """An evaluation step for which the data is of multi-input, multi-output type.

    This is currently a proto-type function to get the LodeRunner architecture
    training on a non-variable set of channels.

    Args:
        data (tuple): tuple of model input, corresponding ground truth, and lead time
        model (torch.nn.Module): model to evaluate
        loss_fn (torch.nn.Module): loss function for evaluation
        device (torch.device): device index to select
        channel_map (list[int]): list of channel indices to use

    Returns:
        end_img (torch.Tensor): Ground truth end image
        pred_img (torch.Tensor): Predicted end image
        per_sample_loss (torch.Tensor): Per-sample loss for the batch

    """
    # Set model to train
    model.eval()

    # Extract data
    start_img, channel_map, end_img, channel_map, Dt = data
    start_img = start_img.to(device, non_blocking=True)
    Dt = Dt.to(device, non_blocking=True)
    end_img = end_img.to(device, non_blocking=True)

    in_vars = torch.tensor(channel_map).flatten().to(device, non_blocking=True)
    out_vars = torch.tensor(channel_map).flatten().to(device, non_blocking=True)

    # Perform a forward pass
    # NOTE: If training on GPU model should have already been moved to GPU
    # prior to initalizing optimizer.
    pred_img = model(start_img, in_vars, out_vars, Dt)

    # Expecting to use a *reduction="none"* loss function so we can track loss
    # between individual samples. However, this will make the loss be computed
    # element-wise so we need to still average over the (channel, height,
    # width) dimensions to get the per-sample loss.
    loss = loss_fn(pred_img, end_img)
    per_sample_loss = loss.mean(dim=[1, 2, 3])  # Shape: (batch_size,)

    return end_img, pred_img, per_sample_loss


def eval_scheduled_loderunner_datastep(
    data: tuple,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    loss_fn: torch.nn.Module,
    device: torch.device,
    scheduled_prob: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluation step for LodeRunner with scheduled sampling.

    Args:
        data (tuple): Sequence of images in (img_seq, Dt) tuple.
        model (loaded pytorch model): model to train.
        optimizer (torch.optim): optimizer for training set.
        loss_fn (torch.nn Loss Function): loss function for training set.
        device (torch.device): device index to select.
        scheduled_prob (float): Probability of using the ground truth as input.

    Returns:
        img_seq (torch.Tensor): Ground truth image sequence.
        pred_seq (torch.Tensor): Predicted image sequence.
        per_sample_loss (torch.Tensor): Per-sample loss for the batch.
    """
    # Set model to evaluation
    model.eval()

    # Extract data
    img_seq, Dt = data

    # [B, S, C, H, W] where S=seq-length
    img_seq = img_seq.to(device, non_blocking=True)
    # [B, 1]
    Dt = Dt.to(device, non_blocking=True)

    # Input and output variable indices
    in_vars = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7]).to(device, non_blocking=True)
    out_vars = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7]).to(device, non_blocking=True)

    # Storage for predictions at each timestep
    pred_seq = []

    # Unbind and iterate over slices in sequence-length dimension
    # NOTE: we exclude img_seq[:, :-1] since we don't have the next
    #   timestep to compare to.
    for k, k_img in enumerate(torch.unbind(img_seq[:, :-1], dim=1)):
        if k == 0:
            # Forward pass for the initial step
            pred_img = model(k_img, in_vars, out_vars, Dt)
        else:
            # Apply scheduled sampling
            if random.random() < scheduled_prob:
                current_input = k_img
            else:
                current_input = pred_img

            pred_img = model(current_input, in_vars, out_vars, Dt)

        # Store the prediction
        pred_seq.append(pred_img)

    # Combine predictions into a tensor of shape [B, SeqLength, C, H, W]
    pred_seq = torch.stack(pred_seq, dim=1)

    # Compute loss
    loss = loss_fn(pred_seq, img_seq[:, 1:])
    per_sample_loss = loss.mean(dim=[1, 2, 3, 4])  # Shape: (batch_size,)

    return img_seq[:, 1:], pred_seq, per_sample_loss


def eval_DDP_loderunner_datastep(
    data: tuple,
    model: torch.nn.Module,
    loss_fn: torch.nn.Module,
    device: torch.device,
    rank: int,
    world_size: int,
    channel_map: list[int] = [0, 1, 2, 3, 4, 5, 6, 7],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A DDP-compatible evaluation step.

    Args:
        data (tuple): tuple of model input, corresponding ground truth, and lead time
        model (loaded pytorch model): model to train
        loss_fn (torch.nn Loss Function): loss function for training set
        channel_map (list): list of channel indices to use
        device (torch.device): device index to select
        rank (int): Rank of device
        world_size (int): Total number of DDP processes

    Returns:
        end_img (torch.Tensor): Ground truth end image
        pred_img (torch.Tensor): Predicted end image
        all_losses (torch.Tensor): Concatenated per-sample losses from all processes
    """
    # Set model to evaluation mode
    model.eval()

    # Extract data
    start_img, end_img, Dt = data
    start_img = start_img.to(device, non_blocking=True)
    Dt = Dt.to(device, non_blocking=True)
    end_img = end_img.to(device, non_blocking=True)

    # Fixed input and output variable indices
    in_vars = torch.tensor(channel_map).to(device, non_blocking=True)
    out_vars = torch.tensor(channel_map).to(device, non_blocking=True)

    # Forward pass
    with torch.no_grad():
        pred_img = model(start_img, in_vars, out_vars, Dt)

    # Compute loss
    loss = loss_fn(pred_img, end_img)
    per_sample_loss = loss.mean(dim=[1, 2, 3])  # Per-sample loss

    # Gather per-sample losses from all processes
    gathered_losses = [torch.zeros_like(per_sample_loss) for _ in range(world_size)]
    dist.all_gather(gathered_losses, per_sample_loss)

    # Rank 0 concatenates and saves or returns all losses
    if rank == 0:
        all_losses = torch.cat(gathered_losses, dim=0)  # Shape: (total_batch_size,)
    else:
        all_losses = None

    return end_img, pred_img, all_losses


def eval_DDP_loderunner_datastep_cylex(
    data: tuple,
    model: torch.nn.Module,
    loss_fn: torch.nn.Module,
    device: torch.device,
    rank: int,
    world_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """A DDP-compatible evaluation step.

    Args:
        data (tuple): tuple of model input, corresponding ground truth, and lead time
        model (loaded pytorch model): model to train
        loss_fn (torch.nn Loss Function): loss function for training set
        device (torch.device): device index to select
        rank (int): Rank of device
        world_size (int): Total number of DDP processes

    """
    # Set model to evaluation mode
    model.eval()

    # Extract data
    start_img, channel_map, end_img, channel_map, Dt = data
    start_img = start_img.to(device, non_blocking=True)
    Dt = Dt.to(device, non_blocking=True)
    end_img = end_img.to(device, non_blocking=True)

    # Map input and output variable indices according to channel map
    in_vars = torch.tensor(channel_map).flatten().to(device, non_blocking=True)
    out_vars = torch.tensor(channel_map).flatten().to(device, non_blocking=True)

    # Forward pass
    with torch.no_grad():
        pred_img = model(start_img, in_vars, out_vars, Dt)

    # Compute loss
    loss = loss_fn(pred_img, end_img)
    per_sample_loss = loss.mean(dim=[1, 2, 3])  # Per-sample loss

    # Gather per-sample losses from all processes
    gathered_losses = [torch.zeros_like(per_sample_loss) for _ in range(world_size)]
    dist.all_gather(gathered_losses, per_sample_loss)

    # Rank 0 concatenates and saves or returns all losses
    if rank == 0:
        all_losses = torch.cat(gathered_losses, dim=0)  # Shape: (total_batch_size,)
    else:
        all_losses = None

    # Free memory
    del in_vars, out_vars
    torch.cuda.empty_cache()

    return end_img, pred_img, all_losses


def _varchan_vars(channel_map: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Return the shared channel map of a variable-channel batch.

    Samples from :mod:`yoke.datasets.pagosa_2frame` carry their own
    ``channel_map``; after default collation it has shape ``(B, C)``. A batch
    can only be run through the model with one channel set, so every row must
    match (always true for batch size 1).

    Args:
        channel_map (torch.Tensor): Batched channel maps, shape ``(B, C)``.
        device (torch.device): Device to move the result to.

    Returns:
        torch.Tensor: The ``(C,)`` channel indices used as ``in_vars`` and
        ``out_vars``.

    Raises:
        ValueError: If the samples in the batch have different channel maps.
    """
    if not torch.equal(channel_map, channel_map[:1].expand_as(channel_map)):
        raise ValueError(
            "Samples in a variable-channel batch must share one channel_map; "
            "use batch_size=1 or group samples by channel set."
        )
    return channel_map[0].to(device, non_blocking=True)


def _varchan_lp_loss(
    loss_fn: torch.nn.Module, pred_img: torch.Tensor, end_img: torch.Tensor
) -> torch.Tensor:
    """Evaluate a per-channel ``LpLoss`` and check its ``(B, C)`` shape.

    The variable-channel steps only support per-channel losses such as
    :class:`yoke.losses.lp_loss.LpLoss` with ``reduction="none"``. An
    elementwise loss (e.g. ``nn.MSELoss(reduction="none")``, which returns
    ``(B, C, H, W)``) is rejected so a mis-wired harness fails immediately
    instead of silently training on a different objective.

    Args:
        loss_fn (torch.nn.Module): Per-channel loss returning ``(B, C)``.
        pred_img (torch.Tensor): Prediction of shape ``(B, C, H, W)``.
        end_img (torch.Tensor): Target of shape ``(B, C, H, W)``.

    Returns:
        torch.Tensor: Per-``(B, C)`` loss.

    Raises:
        ValueError: If the loss is not shaped ``(B, C)``.
    """
    per_channel_loss = loss_fn(pred_img, end_img)
    if per_channel_loss.shape != pred_img.shape[:2]:
        raise ValueError(
            "Variable-channel datasteps require a per-channel loss returning "
            f"(B, C) = {tuple(pred_img.shape[:2])}, e.g. "
            "LpLoss(reduction='none'); got shape "
            f"{tuple(per_channel_loss.shape)}."
        )
    return per_channel_loss


def _gather_losses_and_ids(
    per_sample_loss: torch.Tensor,
    dataset_id: torch.Tensor,
    rank: int,
    world_size: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """All-gather per-sample losses and their dataset tags across ranks.

    Args:
        per_sample_loss (torch.Tensor): ``(B,)`` losses on this rank.
        dataset_id (torch.Tensor): ``(B,)`` dataset tags on this rank.
        rank (int): Rank of this process.
        world_size (int): Number of DDP processes.

    Returns:
        tuple: ``(all_losses, all_ids)`` concatenated in rank order on rank 0,
        ``(None, None)`` elsewhere. Row ``i`` of each refers to the same sample.
    """
    per_sample_loss = per_sample_loss.detach()
    dataset_id = dataset_id.to(per_sample_loss.device).long()

    gathered_losses = [torch.zeros_like(per_sample_loss) for _ in range(world_size)]
    gathered_ids = [torch.zeros_like(dataset_id) for _ in range(world_size)]
    dist.all_gather(gathered_losses, per_sample_loss)
    dist.all_gather(gathered_ids, dataset_id)

    if rank == 0:
        return torch.cat(gathered_losses, dim=0), torch.cat(gathered_ids, dim=0)
    return None, None


def train_DDP_loderunner_2frame_varchan_datastep(
    data: tuple,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    loss_fn: torch.nn.Module,
    device: torch.device,
    rank: int,
    world_size: int,
    grad_clip: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """DDP ``LpLoss`` training step for 2-frame data with per-sample channels.

    Consumes batches from :mod:`yoke.datasets.pagosa_2frame` (directly or via
    :class:`~yoke.datasets.mixed_dataset.MixedDataSet`). The channel map comes
    from the batch rather than a fixed argument, and each per-sample loss is
    returned with its dataset tag.

    The loss handling matches :func:`train_DDP_loderunner_2frame_lp_datastep`:
    ``loss_fn`` returns the per-``(B, C)`` L2 norm, the backward pass minimizes
    its mean over batch *and* channel, and the recorded per-sample value is the
    mean over channels.

    Args:
        data (tuple): ``(input_frames, target_frame, lead_times, channel_map,
            dataset_id)`` with shapes ``(B, 2, C, H, W)``, ``(B, C, H, W)``,
            ``(B, 2)``, ``(B, C)`` and ``(B,)``.
        model (torch.nn.Module): 2-frame model to train.
        optimizer (torch.optim.Optimizer): Optimizer.
        loss_fn (torch.nn.Module): Per-channel loss returning ``(B, C)``,
            e.g. ``LpLoss(reduction="none")``.
        device (torch.device): Device to run on.
        rank (int): Rank of this process.
        world_size (int): Number of DDP processes.
        grad_clip (float | None): If not ``None``, clip the global gradient norm
            to this value before the optimizer step.

    Returns:
        tuple: ``(end_img, pred_img, all_losses, all_ids)``; the last two are
        gathered over ranks on rank 0 and ``None`` elsewhere.

    Raises:
        ValueError: If ``loss_fn`` does not return a ``(B, C)`` tensor.
    """
    model.train()

    input_frames, end_img, lead_times, channel_map, dataset_id = data
    input_frames = input_frames.to(device, non_blocking=True)
    lead_times = lead_times.to(torch.float32).to(device, non_blocking=True)
    end_img = end_img.to(device, non_blocking=True)
    variables = _varchan_vars(channel_map, device)

    pred_img = model(input_frames, variables, variables, lead_times)

    # Per-(B, C) L2 norm from the LpLoss (reduction="none").
    per_channel_loss = _varchan_lp_loss(loss_fn, pred_img, end_img)
    # Per-sample loss for recording/gathering: mean over the channel axis.
    per_sample_loss = per_channel_loss.mean(dim=1)

    optimizer.zero_grad(set_to_none=True)
    # Backprop on the mean over batch and channel (reference convention).
    per_channel_loss.mean().backward()

    if grad_clip is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

    optimizer.step()

    all_losses, all_ids = _gather_losses_and_ids(
        per_sample_loss, dataset_id, rank, world_size
    )
    return end_img, pred_img, all_losses, all_ids


def eval_DDP_loderunner_2frame_varchan_datastep(
    data: tuple,
    model: torch.nn.Module,
    loss_fn: torch.nn.Module,
    device: torch.device,
    rank: int,
    world_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """DDP ``LpLoss`` evaluation step for 2-frame data with per-sample channels.

    Evaluation counterpart to
    :func:`train_DDP_loderunner_2frame_varchan_datastep`; the recorded
    per-sample value is the per-channel loss averaged over channels, as in
    :func:`eval_DDP_loderunner_2frame_lp_datastep`.

    Args:
        data (tuple): Same 5-tuple as
            :func:`train_DDP_loderunner_2frame_varchan_datastep`.
        model (torch.nn.Module): 2-frame model to evaluate.
        loss_fn (torch.nn.Module): Per-channel loss returning ``(B, C)``,
            e.g. ``LpLoss(reduction="none")``.
        device (torch.device): Device to run on.
        rank (int): Rank of this process.
        world_size (int): Number of DDP processes.

    Returns:
        tuple: ``(end_img, pred_img, all_losses, all_ids)``; the last two are
        gathered over ranks on rank 0 and ``None`` elsewhere.

    Raises:
        ValueError: If ``loss_fn`` does not return a ``(B, C)`` tensor.
    """
    model.eval()

    input_frames, end_img, lead_times, channel_map, dataset_id = data
    input_frames = input_frames.to(device, non_blocking=True)
    lead_times = lead_times.to(torch.float32).to(device, non_blocking=True)
    end_img = end_img.to(device, non_blocking=True)
    variables = _varchan_vars(channel_map, device)

    with torch.no_grad():
        pred_img = model(input_frames, variables, variables, lead_times)

    per_channel_loss = _varchan_lp_loss(loss_fn, pred_img, end_img)
    per_sample_loss = per_channel_loss.mean(dim=1)

    all_losses, all_ids = _gather_losses_and_ids(
        per_sample_loss, dataset_id, rank, world_size
    )
    return end_img, pred_img, all_losses, all_ids
