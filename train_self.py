#!/usr/bin/env python3
"""Train the PhysDuo self-dynamics stage."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime, timedelta
import math
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from physduo.config import build_self, load_config
from physduo.data import StrideCycleBatchSampler, TrajectoryDataset
from physduo.losses import (
    acceleration_residual_loss,
    angular_geodesic_loss,
    centroid_acceleration_loss,
    floor_penetration_loss,
    flow_matching_loss,
    kabsch_shape_loss,
    omega_offset_consistency_loss,
    sample_flow_time,
)
from physduo.models.geometry import kabsch_transform, rotation_matrix_to_rotvec


def _format_duration(seconds: float) -> str:
    seconds = max(int(seconds), 0)
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{seconds:02d}s"
    return f"{seconds}s"


def _distributed_context(device_argument: str) -> tuple[torch.device, int, int, bool]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1
    if distributed:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        return torch.device("cuda", local_rank), dist.get_rank(), world_size, True
    return torch.device(device_argument), 0, 1, False


def _reduce_metrics(values: dict[str, torch.Tensor], world_size: int) -> dict[str, float]:
    keys = tuple(values)
    packed = torch.stack([values[key].detach().float() for key in keys])
    if world_size > 1:
        dist.all_reduce(packed, op=dist.ReduceOp.SUM)
        packed /= world_size
    return {key: float(value.item()) for key, value in zip(keys, packed)}


@torch.no_grad()
def _run_validation(
    model: torch.nn.Module,
    loaders: dict[int, DataLoader],
    cfg: dict,
    device: torch.device,
    *,
    global_step: int,
    num_batches: int,
    inference_steps: int,
    autocast_dtype: torch.dtype,
    use_autocast: bool,
) -> dict[str, float]:
    """Evaluate the training objective and four-step rollout on held-out data."""
    model.eval()
    training_cfg = cfg["training"]
    loss_cfg = training_cfg["loss"]
    flow_cfg = training_cfg.get("flow_matching", {})
    auxiliary_cfg = training_cfg.get("auxiliary", {})
    all_metrics: dict[str, float] = {}
    total_samples = 0
    total_sums: dict[str, float] = {}

    devices = [device.index] if device.type == "cuda" and device.index is not None else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(int(cfg["seed"]) + int(global_step))
        for stride, loader in loaders.items():
            loader.batch_sampler.epoch = 0
            stride_samples = 0
            stride_sums: dict[str, float] = {}
            for batch_index, batch in enumerate(loader):
                if batch_index >= num_batches:
                    break
                tensor = {
                    key: value.to(device, non_blocking=True)
                    for key, value in batch.items()
                    if torch.is_tensor(value)
                }
                batch_size = int(tensor["history"].shape[0])
                flow_time = sample_flow_time(
                    batch_size,
                    device,
                    mean=float(flow_cfg.get("logit_mean", 0.0)),
                    std=float(flow_cfg.get("logit_std", 1.0)),
                    minimum=float(flow_cfg.get("minimum", 0.001)),
                    maximum=float(flow_cfg.get("maximum", 0.999)),
                )
                noise = torch.randn_like(tensor["target"])
                noisy = (
                    (1 - flow_time[:, None, None]) * tensor["target"]
                    + flow_time[:, None, None] * noise
                )
                with torch.autocast(
                    device_type=device.type,
                    dtype=autocast_dtype,
                    enabled=use_autocast,
                ):
                    prediction, predicted_omega = model(
                        tensor["history"],
                        tensor["omega"],
                        tensor["physical"],
                        tensor["dt"],
                        flow_time,
                        noisy,
                        tensor["force"],
                        tensor["drag_point"],
                    )
                position = flow_matching_loss(
                    prediction, tensor["target"], noisy, noise, flow_time
                )
                acceleration = acceleration_residual_loss(
                    model,
                    tensor["target"],
                    tensor["dt"],
                    beta=float(auxiliary_cfg.get("smooth_l1_beta", 0.01)),
                )
                com_acceleration, _ = centroid_acceleration_loss(
                    model,
                    tensor["target"],
                    tensor["history"][:, -1],
                    tensor["physical"][:, 9],
                    tensor["dt"],
                    beta=float(auxiliary_cfg.get("smooth_l1_beta", 0.01)),
                    contact_margin=float(auxiliary_cfg.get("contact_margin", 0.02)),
                    contact_weight=float(auxiliary_cfg.get("contact_weight", 5.0)),
                )
                rotation = angular_geodesic_loss(
                    tensor["history"][:, -1], prediction, tensor["target"], tensor["dt"]
                )
                omega = F.mse_loss(
                    predicted_omega.float(), tensor["target_omega"].float()
                )
                consistency = omega_offset_consistency_loss(
                    tensor["history"][:, -1],
                    prediction,
                    predicted_omega,
                    tensor["dt"],
                    radius_eps=float(auxiliary_cfg.get("radius_eps", 1e-4)),
                )
                floor = floor_penetration_loss(prediction, tensor["physical"][:, 9])
                shape = kabsch_shape_loss(
                    prediction,
                    tensor["target"],
                    radius_eps=float(auxiliary_cfg.get("radius_eps", 1e-4)),
                )
                terms = {
                    "position": position,
                    "acceleration": acceleration,
                    "com_acceleration": com_acceleration,
                    "rotation": rotation,
                    "angular_velocity": omega,
                    "consistency": consistency,
                    "floor": floor,
                    "shape": shape,
                }
                objective = sum(float(loss_cfg[name]) * value for name, value in terms.items())

                rollout, rollout_omega = model.sample_next(
                    tensor["history"],
                    tensor["omega"],
                    tensor["physical"],
                    tensor["dt"],
                    steps=inference_steps,
                    force=tensor["force"],
                    drag_point=tensor["drag_point"],
                )
                point_rmse = (rollout.float() - tensor["target"].float()).square().mean().sqrt()
                centroid_rmse = (
                    rollout.float().mean(1) - tensor["target"].float().mean(1)
                ).square().mean().sqrt()
                error_rotation, _ = kabsch_transform(rollout, tensor["target"])
                orientation_rmse = (
                    rotation_matrix_to_rotvec(error_rotation).float().square().sum(-1).mean().sqrt()
                    * (180.0 / math.pi)
                )
                rollout_omega_rmse = (
                    rollout_omega.float() - tensor["target_omega"].float()
                ).square().mean().sqrt()
                batch_metrics = {
                    "loss": objective,
                    **terms,
                    "rollout_point_rmse": point_rmse,
                    "rollout_centroid_rmse": centroid_rmse,
                    "rollout_orientation_rmse_deg": orientation_rmse,
                    "rollout_omega_rmse": rollout_omega_rmse,
                }
                for name, value in batch_metrics.items():
                    scalar = float(value.item()) * batch_size
                    stride_sums[name] = stride_sums.get(name, 0.0) + scalar
                    total_sums[name] = total_sums.get(name, 0.0) + scalar
                stride_samples += batch_size
                total_samples += batch_size

            if stride_samples == 0:
                raise RuntimeError(f"validation loader for stride {stride} produced no batches")
            for name, value in stride_sums.items():
                all_metrics[f"val/stride{stride}/{name}"] = value / stride_samples

    if total_samples == 0:
        raise RuntimeError("validation produced no samples")
    for name, value in total_sums.items():
        all_metrics[f"val/{name}"] = value / total_samples
    model.train()
    return all_metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/self.yaml")
    parser.add_argument("--data", default="datasets/kubric/movib-single-f481_verts_h5")
    parser.add_argument("--output", default="checkpoints/self.pt")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--wandb-project")
    parser.add_argument("--wandb-entity")
    parser.add_argument("--wandb-name")
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"))
    parser.add_argument("--wandb-api-key-file")
    parser.add_argument("--checkpoint-every", type=int)
    parser.add_argument("--validation-every", type=int)
    parser.add_argument("--validation-num-batches", type=int)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device, rank, world_size, distributed = _distributed_context(args.device)
    is_main = rank == 0
    torch.manual_seed(int(cfg["seed"]) + rank)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(cfg["seed"]) + rank)

    base_model = build_self(cfg).to(device)
    model: torch.nn.Module = base_model
    if distributed:
        model = DistributedDataParallel(
            base_model,
            device_ids=[device.index],
            find_unused_parameters=True,
        )

    data_cfg = cfg["data"]
    training_cfg = cfg["training"]
    loss_cfg = training_cfg["loss"]
    strides = tuple(data_cfg["strides"])
    accumulation_steps = int(training_cfg.get("gradient_accumulation_steps", 1))
    dataset = TrajectoryDataset(
        args.data,
        "self",
        scene_list=data_cfg.get("train_split"),
        test_scene_list=data_cfg.get("test_split"),
        points=cfg["model"]["points"],
        history=cfg["model"]["history"],
        strides=strides,
        raw_dt=data_cfg["raw_dt"],
        world_scale=data_cfg["world_scale"],
        seed=cfg["seed"],
        reference_dt=cfg["model"]["reference_dt"],
        point_sampling=data_cfg.get("point_sampling", "random"),
        point_seed=data_cfg.get("point_seed", 0),
    )
    batch_sampler = StrideCycleBatchSampler(
        len(dataset),
        training_cfg["batch_size"],
        strides,
        seed=cfg["seed"],
        rank=rank,
        world_size=world_size,
        accumulation_steps=accumulation_steps,
    )
    loader = DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        num_workers=training_cfg["workers"],
        pin_memory=device.type == "cuda",
        persistent_workers=training_cfg["workers"] > 0,
    )
    validation_cfg = training_cfg.get("validation", {})
    validation_every = int(
        args.validation_every
        if args.validation_every is not None
        else validation_cfg.get("every_steps", 0)
    )
    validation_num_batches = int(
        args.validation_num_batches
        if args.validation_num_batches is not None
        else validation_cfg.get("num_batches", 10)
    )
    validation_inference_steps = int(validation_cfg.get("inference_steps", 4))
    validation_loaders: dict[int, DataLoader] = {}
    if is_main and validation_every > 0:
        if validation_num_batches < 1 or validation_inference_steps < 1:
            raise ValueError("validation num_batches and inference_steps must be positive")
        validation_dataset = TrajectoryDataset(
            args.data,
            "self",
            split="validation",
            scene_list=data_cfg.get("validation_split"),
            test_scene_list=data_cfg.get("test_split"),
            points=cfg["model"]["points"],
            history=cfg["model"]["history"],
            strides=strides,
            raw_dt=data_cfg["raw_dt"],
            world_scale=data_cfg["world_scale"],
            seed=cfg["seed"],
            reference_dt=cfg["model"]["reference_dt"],
            point_sampling=data_cfg.get("point_sampling", "random"),
            point_seed=data_cfg.get("point_seed", 0),
        )
        validation_batch_size = int(
            validation_cfg.get("batch_size", training_cfg["batch_size"])
        )
        validation_workers = int(validation_cfg.get("workers", 2))
        for stride in strides:
            sampler = StrideCycleBatchSampler(
                len(validation_dataset),
                validation_batch_size,
                (stride,),
                drop_last=False,
                seed=cfg["seed"],
            )
            validation_loaders[stride] = DataLoader(
                validation_dataset,
                batch_sampler=sampler,
                num_workers=validation_workers,
                pin_memory=device.type == "cuda",
                persistent_workers=validation_workers > 0,
            )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_cfg["learning_rate"],
        betas=(training_cfg["adam_beta1"], training_cfg["adam_beta2"]),
        eps=float(training_cfg.get("adam_epsilon", 1e-8)),
        weight_decay=training_cfg["weight_decay"],
    )
    maximum_steps = args.steps if args.steps is not None else training_cfg["steps"]
    if maximum_steps <= 0:
        raise ValueError("steps must be positive")
    output = Path(args.output)
    if is_main:
        output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_every = (
        args.checkpoint_every
        if args.checkpoint_every is not None
        else int(training_cfg.get("checkpoint_every", 0))
    )

    wandb_cfg = training_cfg.get("wandb", {})
    wandb_mode = args.wandb_mode or str(wandb_cfg.get("mode", "disabled"))
    wandb_run = None
    if is_main and wandb_mode != "disabled":
        if args.wandb_api_key_file:
            api_keys = load_config(args.wandb_api_key_file) or {}
            api_key = str(api_keys.get("wandb", "")).strip()
            if not api_key:
                raise ValueError(f"wandb key missing from {args.wandb_api_key_file}")
            os.environ["WANDB_API_KEY"] = api_key
        try:
            import wandb
        except ImportError as error:
            raise ImportError("wandb is required unless --wandb-mode disabled") from error
        wandb_run = wandb.init(
            project=args.wandb_project or str(wandb_cfg.get("project", "physduo")),
            entity=args.wandb_entity or wandb_cfg.get("entity"),
            name=args.wandb_name,
            config={
                **cfg,
                "run": {
                    "data": str(Path(args.data).resolve()),
                    "output": str(output.resolve()),
                    "maximum_steps": maximum_steps,
                    "world_size": world_size,
                    "effective_batch_size": (
                        int(training_cfg["batch_size"]) * world_size * accumulation_steps
                    ),
                },
            },
            dir=str(output.parent),
            mode=wandb_mode,
            tags=("self", "training"),
        )

    warmup = int(training_cfg.get("warmup_steps", 0))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (step + 1) / max(warmup, 1)
        if step < warmup
        else 0.5
        * (1 + math.cos(math.pi * (step - warmup) / max(maximum_steps - warmup, 1))),
    )
    iterator = iter(loader)
    model.train()
    if is_main:
        parameters = sum(parameter.numel() for parameter in base_model.parameters())
        effective_batch = training_cfg["batch_size"] * world_size * accumulation_steps
        print(
            f"training=self devices={world_size} steps={maximum_steps} "
            f"batch_per_device={training_cfg['batch_size']} accumulation={accumulation_steps} "
            f"effective_batch={effective_batch} strides={strides} parameters={parameters:,} "
            f"output={output} wandb={wandb_mode}",
            flush=True,
        )
        if validation_every > 0:
            print(
                f"validation_every={validation_every} batches_per_stride={validation_num_batches} "
                f"inference_steps={validation_inference_steps}",
                flush=True,
            )
        if wandb_run is not None:
            print(f"wandb_run={wandb_run.url or wandb_run.id}", flush=True)

    precision = str(training_cfg.get("mixed_precision", "no"))
    autocast_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    use_autocast = device.type == "cuda" and precision in {"bf16", "fp16"}
    flow_cfg = training_cfg.get("flow_matching", {})
    auxiliary_cfg = training_cfg.get("auxiliary", {})
    started = time.monotonic()
    smoothed_step_seconds = None

    try:
        for step in range(1, maximum_steps + 1):
            step_started = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            metric_sums: dict[str, torch.Tensor] = {}
            stride_values: list[float] = []

            for micro_step in range(accumulation_steps):
                try:
                    batch = next(iterator)
                except StopIteration:
                    iterator = iter(loader)
                    batch = next(iterator)
                tensor = {
                    key: value.to(device, non_blocking=True)
                    for key, value in batch.items()
                    if torch.is_tensor(value)
                }
                stride_values.append(
                    float(tensor["dt"][0].item() / data_cfg["raw_dt"])
                )
                flow_time = sample_flow_time(
                    tensor["history"].shape[0],
                    device,
                    mean=float(flow_cfg.get("logit_mean", 0.0)),
                    std=float(flow_cfg.get("logit_std", 1.0)),
                    minimum=float(flow_cfg.get("minimum", 0.001)),
                    maximum=float(flow_cfg.get("maximum", 0.999)),
                )
                noise = torch.randn_like(tensor["target"])
                noisy = (
                    (1 - flow_time[:, None, None]) * tensor["target"]
                    + flow_time[:, None, None] * noise
                )
                sync_context = (
                    model.no_sync()
                    if distributed and micro_step + 1 < accumulation_steps
                    else nullcontext()
                )
                with sync_context:
                    with torch.autocast(
                        device_type=device.type,
                        dtype=autocast_dtype,
                        enabled=use_autocast,
                    ):
                        prediction, predicted_omega = model(
                            tensor["history"],
                            tensor["omega"],
                            tensor["physical"],
                            tensor["dt"],
                            flow_time,
                            noisy,
                            tensor["force"],
                            tensor["drag_point"],
                        )
                    position = flow_matching_loss(
                        prediction, tensor["target"], noisy, noise, flow_time
                    )
                    acceleration = acceleration_residual_loss(
                        base_model,
                        tensor["target"],
                        tensor["dt"],
                        beta=float(auxiliary_cfg.get("smooth_l1_beta", 0.01)),
                    )
                    com_acceleration, contact_fraction = centroid_acceleration_loss(
                        base_model,
                        tensor["target"],
                        tensor["history"][:, -1],
                        tensor["physical"][:, 9],
                        tensor["dt"],
                        beta=float(auxiliary_cfg.get("smooth_l1_beta", 0.01)),
                        contact_margin=float(auxiliary_cfg.get("contact_margin", 0.02)),
                        contact_weight=float(auxiliary_cfg.get("contact_weight", 5.0)),
                    )
                    rotation = angular_geodesic_loss(
                        tensor["history"][:, -1],
                        prediction,
                        tensor["target"],
                        tensor["dt"],
                    )
                    omega = F.mse_loss(predicted_omega.float(), tensor["target_omega"].float())
                    consistency = omega_offset_consistency_loss(
                        tensor["history"][:, -1],
                        prediction,
                        predicted_omega,
                        tensor["dt"],
                        radius_eps=float(auxiliary_cfg.get("radius_eps", 1e-4)),
                    )
                    floor = floor_penetration_loss(
                        prediction, tensor["physical"][:, 9]
                    )
                    shape = kabsch_shape_loss(
                        prediction,
                        tensor["target"],
                        radius_eps=float(auxiliary_cfg.get("radius_eps", 1e-4)),
                    )
                    terms = {
                        "position": position,
                        "acceleration": acceleration,
                        "com_acceleration": com_acceleration,
                        "rotation": rotation,
                        "angular_velocity": omega,
                        "consistency": consistency,
                        "floor": floor,
                        "shape": shape,
                    }
                    loss = sum(float(loss_cfg[name]) * value for name, value in terms.items())
                    (loss / accumulation_steps).backward()

                for name, value in {**terms, "loss": loss, "contact_fraction": contact_fraction}.items():
                    metric_sums[name] = metric_sums.get(name, torch.zeros_like(value)) + value.detach()

            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(training_cfg["max_grad_norm"])
            )
            optimizer.step()
            scheduler.step()
            averaged = {
                name: value / accumulation_steps for name, value in metric_sums.items()
            }
            averaged["grad_norm"] = torch.as_tensor(grad_norm, device=device)
            metrics = _reduce_metrics(averaged, world_size)

            step_seconds = time.monotonic() - step_started
            smoothed_step_seconds = (
                step_seconds
                if smoothed_step_seconds is None
                else 0.98 * smoothed_step_seconds + 0.02 * step_seconds
            )
            eta_seconds = smoothed_step_seconds * (maximum_steps - step)
            estimated_finish = datetime.now() + timedelta(seconds=eta_seconds)
            learning_rate = float(optimizer.param_groups[0]["lr"])
            wandb_metrics = {
                **{f"train/{key}": value for key, value in metrics.items()},
                "train/learning_rate": learning_rate,
                "train/stride_mean": sum(stride_values) / len(stride_values),
                **{
                    f"train/stride_micro_{index + 1}": value
                    for index, value in enumerate(stride_values)
                },
                "perf/step_seconds": step_seconds,
                "perf/smoothed_step_seconds": smoothed_step_seconds,
                "perf/steps_per_second": 1.0 / max(smoothed_step_seconds, 1e-12),
                "perf/elapsed_seconds": time.monotonic() - started,
                "perf/eta_seconds": eta_seconds,
            }
            log_every = int(training_cfg["log_every"])
            should_validate = validation_every > 0 and step % validation_every == 0
            if is_main and (step == 1 or step % log_every == 0):
                print(
                    f"step={step}/{maximum_steps} loss={metrics['loss']:.6f} "
                    f"fm={metrics['position']:.6f} acc={metrics['acceleration']:.6f} "
                    f"com={metrics['com_acceleration']:.6f} rot={metrics['rotation']:.6f} "
                    f"omega={metrics['angular_velocity']:.6f} cons={metrics['consistency']:.6f} "
                    f"floor={metrics['floor']:.6f} shape={metrics['shape']:.6f} "
                    f"grad={metrics['grad_norm']:.4f} lr={learning_rate:.3e} "
                    f"strides={'/'.join(f'{value:g}' for value in stride_values)} "
                    f"sec={step_seconds:.2f} "
                    f"elapsed={_format_duration(wandb_metrics['perf/elapsed_seconds'])} "
                    f"eta={_format_duration(eta_seconds)} finish={estimated_finish:%Y-%m-%d_%H:%M}",
                    flush=True,
                )
                if wandb_run is not None:
                    wandb_run.log(
                        wandb_metrics,
                        step=step,
                        commit=not should_validate,
                    )

            if is_main and checkpoint_every > 0 and step % checkpoint_every == 0:
                checkpoint = output.with_name(f"{output.stem}_step_{step:06d}{output.suffix}")
                temporary = checkpoint.with_suffix(checkpoint.suffix + ".tmp")
                torch.save({"model": base_model.state_dict(), "config": cfg, "step": step}, temporary)
                temporary.replace(checkpoint)
                print(f"checkpoint={checkpoint}", flush=True)

            if should_validate:
                if is_main:
                    validation_started = time.monotonic()
                    validation_metrics = _run_validation(
                        base_model,
                        validation_loaders,
                        cfg,
                        device,
                        global_step=step,
                        num_batches=validation_num_batches,
                        inference_steps=validation_inference_steps,
                        autocast_dtype=autocast_dtype,
                        use_autocast=use_autocast,
                    )
                    validation_seconds = time.monotonic() - validation_started
                    validation_metrics["perf/validation_seconds"] = validation_seconds
                    print(
                        f"validation step={step} loss={validation_metrics['val/loss']:.6f} "
                        f"point_rmse={validation_metrics['val/rollout_point_rmse']:.6f} "
                        f"centroid_rmse={validation_metrics['val/rollout_centroid_rmse']:.6f} "
                        f"orientation_rmse_deg="
                        f"{validation_metrics['val/rollout_orientation_rmse_deg']:.4f} "
                        f"omega_rmse={validation_metrics['val/rollout_omega_rmse']:.6f} "
                        f"sec={validation_seconds:.1f}",
                        flush=True,
                    )
                    if wandb_run is not None:
                        wandb_run.log(validation_metrics, step=step, commit=True)
                if distributed:
                    dist.barrier()
                model.train()

        if is_main:
            temporary = output.with_suffix(output.suffix + ".tmp")
            torch.save(
                {"model": base_model.state_dict(), "config": cfg, "step": maximum_steps},
                temporary,
            )
            temporary.replace(output)
            print(f"complete step={maximum_steps} checkpoint={output}", flush=True)
    finally:
        if wandb_run is not None:
            wandb_run.finish()
        if distributed:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
