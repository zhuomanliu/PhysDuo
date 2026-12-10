#!/usr/bin/env python3
"""Run PhysDuo inference or the paper-protocol evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from physduo.config import build_pair, build_self, load_config, load_weights
from physduo.data import TrajectoryDataset
from physduo.evaluation import PAPER_HORIZONS, PAPER_STRIDES, evaluate, read_scene_ids
from physduo.rollout import rollout
from physduo.contact import CONTACT_MODES

ROOT = Path(__file__).resolve().parent

PAPER_PROTOCOLS = {
    "self": ("soft", 0.5, "none", 0.25, 0.0),
    "pair": ("hard", 0.5, "current", 0.25, 0.0),
    "movia": ("hard", 0.1, "toi", None, 0.0),
    "movib": ("hard", 0.1, "toi", None, 0.0),
    "movis": ("hard", 0.1, "toi", None, 0.0),
}


def _integers(value: str) -> tuple[int, ...]:
    try:
        result = tuple(int(item) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from error
    if not result:
        raise argparse.ArgumentTypeError("at least one integer is required")
    return result


def _release_models(
    checkpoint: Path,
    benchmark: str,
    self_config: dict,
    pair_config: dict,
    device: torch.device,
    self_checkpoint: Path | None = None,
) -> tuple[torch.nn.Module, torch.nn.Module | None]:
    # Trusted local training checkpoints may contain NumPy optimizer scalars.
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "model" not in payload:
        raise ValueError(f"not a release checkpoint: {checkpoint}")
    self_model = build_self(self_config)
    if benchmark == "self":
        if self_checkpoint is not None:
            raise ValueError("--self-checkpoint is only an override for paired evaluation")
        self_model.load_state_dict(payload["model"], strict=True)
        pair_model = None
    else:
        if self_checkpoint is not None:
            self_payload = torch.load(self_checkpoint, map_location="cpu", weights_only=True)
            if not isinstance(self_payload, dict) or "model" not in self_payload:
                raise ValueError(f"not a self release checkpoint: {self_checkpoint}")
            self_model.load_state_dict(self_payload["model"], strict=True)
        elif "self_model" not in payload:
            raise ValueError(f"paired release checkpoint has no self_model: {checkpoint}")
        else:
            self_model.load_state_dict(payload["self_model"], strict=True)
        pair_model = build_pair(pair_config)
        pair_model.load_state_dict(payload["model"], strict=True)
        pair_model.configure_phase_gate(payload.get("config", {}).get("model", {}).get("phase_gate", pair_config["model"].get("phase_gate")))
        pair_model.checkpoint_window_mode = payload.get("config", {}).get("training", {}).get("closed_loop", {}).get("window_mode")
        pair_model.checkpoint_gate_threshold = payload.get("config", {}).get("model", {}).get("gate_threshold", 0.5)
        pair_model.to(device).eval()
    return self_model.to(device).eval(), pair_model


def _evaluate(args: argparse.Namespace, device: torch.device) -> None:
    if not args.benchmark or not args.checkpoint:
        raise SystemExit("--evaluate requires --benchmark and --checkpoint")
    self_config = load_config(args.self_config)
    pair_config = load_config(args.pair_config)
    self_override = Path(args.self_checkpoint) if args.self_checkpoint else None
    self_model, pair_model = _release_models(
        Path(args.checkpoint),
        args.benchmark,
        self_config,
        pair_config,
        device,
        self_override,
    )
    gate_mode, gate_threshold, broad_phase, broad_scale, broad_hold = PAPER_PROTOCOLS[
        args.benchmark
    ]
    gate_mode = args.gate_mode or gate_mode
    gate_threshold = args.gate_threshold if args.gate_threshold is not None else gate_threshold
    broad_phase = args.broad_phase or getattr(pair_model, "checkpoint_window_mode", None) or broad_phase
    if broad_phase == "regenerate":
        if args.gate_mode == "soft":
            raise ValueError("regenerate uses hard/hard; soft inference is not supported")
        gate_mode = "hard"
        gate_threshold = args.gate_threshold if args.gate_threshold is not None else getattr(pair_model, "checkpoint_gate_threshold", 0.5)
    broad_scale = args.broad_phase_scale if args.broad_phase_scale is not None else broad_scale
    broad_hold = (
        args.broad_phase_hold_time
        if args.broad_phase_hold_time is not None
        else broad_hold
    )
    if pair_model is not None:
        pair_model.gate_threshold = gate_threshold
    default_split = {
        "self": ROOT / "datasets" / "splits" / "self.txt",
        "pair": ROOT / "datasets" / "splits" / "pair.txt",
        "movia": ROOT / "datasets" / "splits" / "movi.txt",
        "movib": ROOT / "datasets" / "splits" / "movi.txt",
        "movis": ROOT / "datasets" / "splits" / "movi.txt",
    }[args.benchmark]
    split = Path(args.scene_list) if args.scene_list else default_split
    scene_ids = read_scene_ids(split)
    if args.max_scenes is not None:
        scene_ids = scene_ids[: args.max_scenes]
    objects_dir = args.objects_dir
    evaluate(
        benchmark=args.benchmark,
        data_root=args.data,
        scene_ids=scene_ids,
        self_model=self_model,
        pair_model=pair_model,
        device=device,
        output_dir=args.output_dir,
        checkpoint_path=args.checkpoint,
        self_checkpoint_path=self_override,
        strides=args.strides,
        horizons=args.horizons,
        raw_dt=float(self_config["data"]["raw_dt"]),
        world_scale=float(self_config["data"]["world_scale"]),
        reference_dt=float(self_config["model"]["reference_dt"]),
        objects_dir=objects_dir,
        seed=args.seed,
        sampling_steps=args.sampling_steps,
        hard_gate=gate_mode == "hard",
        broad_phase_mode=broad_phase,
        broad_phase_scale=broad_scale,
        broad_phase_hold_time=broad_hold,
        swept_samples=args.swept_samples,
        compute_viou=not args.skip_viou,
        point_sampling=self_config["data"].get("point_sampling", "random"),
        point_seed=self_config["data"].get("point_seed", 0),
        bootstrap_states=args.bootstrap_states,
        report_pairs=args.report_pairs,
        contact_enter_scale=args.contact_enter_scale,
        contact_exit_scale=(args.contact_exit_scale if args.contact_exit_scale is not None
                            else (0.35 if broad_phase in ("proximity_window", "adaptive_window") else 0.10)),
        contact_hold_time=args.contact_hold_time,
        regenerate_max_passes=args.regenerate_max_passes,
        regenerate_penetration_tolerance_m=args.regenerate_penetration_tolerance_m,
        regenerate_residual_motion_ratio=args.regenerate_residual_motion_ratio,
    )
    print(Path(args.output_dir) / "metrics.json")


def _single_rollout(args: argparse.Namespace, device: torch.device) -> None:
    if not args.mode:
        raise SystemExit("inference requires --mode")
    if args.mode == "self" and not args.self_checkpoint:
        raise SystemExit("self inference requires --self-checkpoint")
    if args.mode != "self" and not args.pair_checkpoint:
        raise SystemExit("pair and movi inference require --pair-checkpoint")
    self_config = load_config(args.self_config)
    pair_config = load_config(args.pair_config)
    self_model = build_self(self_config).to(device).eval()
    if args.self_checkpoint:
        load_weights(self_model, args.self_checkpoint)
    pair_model = None
    if args.mode != "self":
        pair_model = build_pair(pair_config).to(device).eval()
        payload = torch.load(args.pair_checkpoint, map_location="cpu", weights_only=True)
        if isinstance(payload, dict) and "self_model" in payload:
            self_model.load_state_dict(payload["self_model"], strict=True)
        elif not args.self_checkpoint:
            raise ValueError("pair checkpoint has no bundled self_model")
        pair_model.load_state_dict(payload.get("model", payload), strict=True)
        pair_model.configure_phase_gate(payload.get("config", {}).get("model", {}).get("phase_gate", pair_config["model"].get("phase_gate")))
        pair_model.checkpoint_window_mode = payload.get("config", {}).get("training", {}).get("closed_loop", {}).get("window_mode")
        pair_model.checkpoint_gate_threshold = payload.get("config", {}).get("model", {}).get("gate_threshold", 0.5)
        if args.gate_threshold is not None:
            pair_model.gate_threshold = args.gate_threshold
    data_mode = "self" if args.mode == "self" else "pair" if args.mode == "pair" else "scene"
    data_config = self_config["data"]
    dataset = TrajectoryDataset(
        args.data,
        data_mode,
        split="val",
        points=self_config["model"]["points"],
        history=self_config["model"]["history"],
        strides=tuple(data_config["strides"]),
        raw_dt=data_config["raw_dt"],
        world_scale=data_config["world_scale"],
        reference_dt=self_config["model"]["reference_dt"],
        point_sampling=data_config.get("point_sampling", "random"),
        point_seed=data_config.get("point_seed", 0),
    )
    batch = next(iter(DataLoader(dataset, batch_size=1)))
    tensors = {key: value.to(device) for key, value in batch.items() if torch.is_tensor(value)}
    if args.mode == "self":
        history = tensors["history"][:, None]
        omega = tensors["omega"][:, None]
        physical = tensors["physical"][:, None]
        mass = tensors["mass"][:, None]
    else:
        history, omega = tensors["history"], tensors["omega"]
        physical, mass = tensors["physical"], tensors["mass"]
    default_benchmark = {
        "self": "self",
        "pair": "pair",
        "movi": "movib",
    }[args.mode]
    gate_mode, gate_threshold, broad_phase, broad_scale, broad_hold = PAPER_PROTOCOLS[
        default_benchmark
    ]
    gate_mode = args.gate_mode or gate_mode
    gate_threshold = args.gate_threshold if args.gate_threshold is not None else gate_threshold
    broad_phase = args.broad_phase or getattr(pair_model, "checkpoint_window_mode", None) or broad_phase
    if broad_phase == "regenerate":
        if args.gate_mode == "soft":
            raise ValueError("regenerate uses hard/hard; soft inference is not supported")
        gate_mode = "hard"
        gate_threshold = args.gate_threshold if args.gate_threshold is not None else getattr(pair_model, "checkpoint_gate_threshold", 0.5)
    broad_scale = args.broad_phase_scale if args.broad_phase_scale is not None else broad_scale
    broad_hold = (
        args.broad_phase_hold_time
        if args.broad_phase_hold_time is not None
        else broad_hold
    )
    if pair_model is not None:
        pair_model.gate_threshold = gate_threshold
    contact_geometry = None
    if broad_phase == "regenerate":
        if args.objects_dir is None:
            raise ValueError("regenerate inference requires --objects-dir")
        from physduo.contact_physics import ContactGeometry
        from physduo.regeneration import GEOMETRY_KEYS
        loader = ContactGeometry(str(args.objects_dir), world_scale=data_config["world_scale"],
            points=self_config["model"]["points"], point_seed=data_config.get("point_seed", 0),
            point_sampling=data_config.get("point_sampling", "random"), independent_precontact=True)
        rows = [loader._load(p)[2] for p in dataset.samples[0][1]]
        contact_geometry = {k: torch.stack([row[k] for row in rows]).unsqueeze(0).to(device) for k in rows[0]}
    trajectory, final_omega = rollout(
        self_model,
        pair_model,
        history,
        omega,
        physical,
        mass,
        tensors["dt"],
        args.steps,
        hard_gate=gate_mode == "hard",
        sampling_steps=args.sampling_steps,
        broad_phase_mode=broad_phase,
        broad_phase_scale=broad_scale,
        broad_phase_hold_time=broad_hold,
        swept_samples=args.swept_samples,
        generator=torch.Generator(device=device).manual_seed(args.seed),
        contact_enter_scale=args.contact_enter_scale,
        contact_exit_scale=(args.contact_exit_scale if args.contact_exit_scale is not None
                            else (0.35 if broad_phase in ("proximity_window", "adaptive_window") else 0.10)),
        contact_hold_time=args.contact_hold_time,
        regenerate_max_passes=args.regenerate_max_passes,
        regenerate_penetration_tolerance_m=args.regenerate_penetration_tolerance_m,
        regenerate_residual_motion_ratio=args.regenerate_residual_motion_ratio,
        contact_geometry=contact_geometry,
        force=(tensors["force"][:, None] if args.mode == "self" else tensors["force"]),
        drag_point=(
            tensors["drag_point"][:, None]
            if args.mode == "self" else tensors["drag_point"]
        ),
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, points=trajectory.cpu().numpy(), omega=final_omega.cpu().numpy())
    print(output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--benchmark", choices=("self", "pair", "movia", "movib", "movis"))
    parser.add_argument("--mode", choices=("self", "pair", "movi"))
    parser.add_argument("--data", required=True)
    parser.add_argument("--checkpoint", help="self-contained release checkpoint for evaluation")
    parser.add_argument("--self-checkpoint")
    parser.add_argument("--pair-checkpoint")
    parser.add_argument("--self-config", default="configs/self.yaml")
    parser.add_argument("--pair-config", default="configs/pair.yaml")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--sampling-steps", type=int, default=4)
    parser.add_argument("--bootstrap-states", type=int, default=2)
    parser.add_argument("--regenerate-max-passes", type=int, default=3)
    parser.add_argument("--regenerate-penetration-tolerance-m", type=float, default=0.001)
    parser.add_argument("--regenerate-residual-motion-ratio", type=float, default=1.5)
    parser.add_argument("--report-pairs", action="store_true", help="save aligned per-step pair gates, broad phase, corrections, and provenance")
    parser.add_argument("--gate-mode", choices=("soft", "hard"))
    parser.add_argument("--gate-threshold", type=float)
    parser.add_argument("--broad-phase", choices=("none", "current", "swept", "toi") + CONTACT_MODES)
    parser.add_argument("--contact-enter-scale", type=float, default=0.05)
    parser.add_argument("--contact-exit-scale", type=float)
    parser.add_argument("--contact-hold-time", type=float, default=0.0125)
    parser.add_argument("--broad-phase-scale", type=float)
    parser.add_argument("--broad-phase-hold-time", type=float)
    parser.add_argument("--swept-samples", type=int, default=5)
    parser.add_argument("--output", default="rollout.npz")
    parser.add_argument("--output-dir", default="outputs/evaluation")
    parser.add_argument("--scene-list")
    parser.add_argument("--objects-dir", type=Path, help="Collision meshes (default: objects beside the dataset, then bundled Kubric meshes)")
    parser.add_argument("--strides", type=_integers, default=PAPER_STRIDES)
    parser.add_argument("--horizons", type=_integers, default=PAPER_HORIZONS)
    parser.add_argument("--max-scenes", type=int)
    parser.add_argument("--skip-viou", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.objects_dir is None:
        sibling_objects = Path(args.data).parent / "objects"
        args.objects_dir = sibling_objects if sibling_objects.is_dir() else ROOT / "datasets" / "objects"
    device = torch.device(args.device)
    if args.evaluate:
        _evaluate(args, device)
    else:
        _single_rollout(args, device)


if __name__ == "__main__":
    main()
