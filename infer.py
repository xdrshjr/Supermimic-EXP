"""Inference entry point: load a trained actor and roll it out in the sim.

Weights come from one of two sources, selected by ``--source``:

- ``cloud``: a W&B run path ``entity/project/run_id``. The runner config is
  read from the run's own config and the run's ``latest`` model artifact is
  downloaded (cached by digest).
- ``local``: a directory holding ``world_model.pt`` and ``actor.pt``. This is a
  ``logs/<task>/<timestamp>`` training folder or an ``artifacts/model-*-vN``
  folder.

A local directory carries no runner config, so ``SuperMimicRunnerCfg``
defaults are used unless a ``runner_cfg.json`` sits next to the weights.

Examples:
    python infer.py --source local --model logs/SuperMimic-GenCoord-G1/2026-12-03_07-36-08
    python infer.py --source cloud --model xdrshjr-xdu/supermimic/vf8px0r3
    python infer.py --source local --model <dir> --check-only
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path
from typing import Literal

DEFAULT_TASK = "SuperMimic-GenCoord-G1"
DEFAULT_MOTION = Path("assets/motions/standing_synthetic.npz")
WEIGHT_FILES = ("world_model.pt", "actor.pt")

SourceKind = Literal["local", "cloud"]


def classify_source(source: str, model: str) -> SourceKind:
  """Resolve ``source`` into a concrete kind.

  ``auto`` treats an existing path as local and a three-segment
  ``entity/project/run_id`` string as cloud.

  Raises:
      ValueError: when ``auto`` cannot decide, or the value is not a known
          kind.
  """
  if source in ("local", "cloud"):
    return source  # type: ignore[return-value]
  if source != "auto":
    raise ValueError(f"unknown --source {source!r} (auto|local|cloud)")

  # Path("") is ".", so an empty --model would silently mean "the cwd".
  if not model.strip():
    raise ValueError(
      "cannot tell local from cloud for an empty --model: pass a directory "
      "holding world_model.pt and actor.pt, or entity/project/run_id"
    )

  if Path(model).exists():
    return "local"
  segments = model.split("/")
  if len(segments) == 3 and all(segments):
    return "cloud"
  raise ValueError(
    f"cannot tell local from cloud for {model!r}: pass --source explicitly. "
    "A cloud model looks like entity/project/run_id; a local model is a "
    "directory holding world_model.pt and actor.pt."
  )


def load_cfg_from_cloud(model: str):
  """Read the runner config of a W&B run and return ``(cfg, run)``."""
  import wandb

  from supermimic.runners.run_config import load_runner_cfg

  print(f"[INFO] Connecting to W&B run: {model}")
  run = wandb.Api().run(model)
  cfg = load_runner_cfg(run.config)
  print(f"[INFO] Rebuilt runner config from run {run.id}")
  return cfg, run


def load_cfg_from_local(model_dir: Path):
  """Read the runner config beside local weights, else use defaults."""
  from supermimic.runners.run_config import load_runner_cfg
  from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg

  sidecar = model_dir / "runner_cfg.json"
  if sidecar.exists():
    raw = json.loads(sidecar.read_text(encoding="utf-8"))
    print(f"[INFO] Runner config from {sidecar}")
    return load_runner_cfg({"runner_cfg": raw}), None

  print(
    "[WARN] No runner_cfg.json beside the weights; assuming "
    "SuperMimicRunnerCfg defaults. Network shapes must match or loading fails."
  )
  return SuperMimicRunnerCfg(), None


def load_cfg_from_defaults():
  """Runner config for a randomly initialised model: plain defaults."""
  from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg

  print(
    "[WARN] --random-weights: no checkpoint read, so SuperMimicRunnerCfg "
    "defaults are used. Shapes follow the env, so nothing else can mismatch."
  )
  return SuperMimicRunnerCfg(), None


def resolve_weights_dir(kind: SourceKind, model: str, run) -> Path:
  """Local directory holding the two weight files.

  Raises:
      FileNotFoundError: when the local directory lacks a weight file.
      RuntimeError: when the cloud run has no ``latest`` model artifact.
  """
  if kind == "cloud":
    from supermimic.utils.wandb_artifacts import download_model_dir

    return download_model_dir(run)

  model_dir = Path(model)
  missing = [name for name in WEIGHT_FILES if not (model_dir / name).is_file()]
  if missing:
    raise FileNotFoundError(
      f"{model_dir} is missing {', '.join(missing)}; point --model at a "
      "logs/<task>/<timestamp> or artifacts/model-*-vN folder"
    )
  return model_dir


def apply_cloud_motions(run, command_term) -> list[str]:
  """Use the motion artifacts a cloud run linked, if it has any."""
  from supermimic.utils.wandb_artifacts import download_artifact_cached

  artifacts = [a for a in run.used_artifacts() if a.type == "motions"]
  if not artifacts:
    return []

  files = []
  for artifact in artifacts:
    print(f"[INFO] Found linked motion artifact: {artifact.name}")
    files.append(str(download_artifact_cached(artifact) / "motion.npz"))
  return files


def resolve_motions(motion_file: str | None, run, command_term) -> list[str]:
  """Pick the motion clips: explicit flag, then cloud artifacts, then bundled.

  Returns:
      Display names for the viewer's clip dropdown.
  """
  if motion_file:
    expanded = os.path.expanduser(motion_file)
    if any(c in expanded for c in "*?[]"):
      files = sorted(glob.glob(expanded))
    else:
      files = [expanded]
    if not files:
      raise ValueError(f"No motion files matched: {motion_file}")
    command_term.motion_file = files
    print(f"[INFO] Using {len(files)} local motion(s)")
    return [Path(f).stem for f in files]

  if run is not None:
    files = apply_cloud_motions(run, command_term)
    if files:
      command_term.motion_file = files if len(files) > 1 else files[0]
      print(f"[INFO] Loaded {len(files)} cloud motion(s)")
      return [Path(f).stem for f in files]

  if not DEFAULT_MOTION.is_file():
    raise FileNotFoundError(
      f"no motion given and the bundled default {DEFAULT_MOTION} is missing"
    )
  command_term.motion_file = str(DEFAULT_MOTION)
  print(f"[INFO] Falling back to the bundled motion: {DEFAULT_MOTION}")
  return [DEFAULT_MOTION.stem]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description="Load a trained SuperMimic actor and roll it out.",
  )
  parser.add_argument("--task", default=DEFAULT_TASK, help="registered task id")
  parser.add_argument(
    "--model",
    default=None,
    help="local weights directory, or W&B path entity/project/run_id",
  )
  parser.add_argument(
    "--source",
    default="auto",
    choices=("auto", "local", "cloud"),
    help="where --model points; auto sniffs it",
  )
  parser.add_argument(
    "--motion-file",
    default=None,
    help="motion npz or glob; defaults to the run's artifacts, then the "
    "bundled synthetic clip",
  )
  parser.add_argument("--device", default=None, help="torch device, e.g. cuda:0")
  parser.add_argument(
    "--viewer",
    default="viser",
    choices=("auto", "native", "viser"),
    help="viser serves http://localhost:8080; native needs a display",
  )
  parser.add_argument(
    "--num-steps-rollout",
    type=int,
    default=1_000_000,
    help="how many env steps the viewer runs",
  )
  parser.add_argument(
    "--initial-task",
    default="motion",
    choices=("motion", "velocity"),
    help="task the actor starts on; switch live in the GUI",
  )
  parser.add_argument(
    "--check-only",
    action="store_true",
    help="load the weights, print a summary, then exit without the viewer",
  )
  parser.add_argument(
    "--random-weights",
    action="store_true",
    help="skip the checkpoint entirely: run a randomly initialised actor. "
    "A pipeline smoke test; --model is then ignored",
  )
  parser.add_argument(
    "--list-runs",
    action="store_true",
    help="list the project's cloud runs and exit",
  )
  return parser.parse_args(argv)


def list_cloud_runs(project: str) -> None:
  """Print cloud runs with their model artifacts so a path can be copied."""
  import wandb

  api = wandb.Api()
  print(f"[INFO] Runs in {project}:")
  for run in api.runs(project, order="-created_at"):
    models = [a for a in run.logged_artifacts() if a.type == "model"]
    latest = next((a for a in models if "latest" in a.aliases), None)
    tag = "latest=" + latest.name if latest else "no model artifact"
    print(f"  {project}/{run.id:<10} {run.state:<9} {tag:<34} {run.name}")


def load_weights(
  kind: SourceKind | None,
  model: str | None,
  task: str,
  device: str,
  motion_file: str | None,
  random_weights: bool = False,
):
  """Build the env-sized actor, then fill it with the trained weights.

  With ``random_weights`` no checkpoint is read at all: the networks keep their
  initialisation and only ``eval()`` is applied. Useful as a pipeline smoke test
  — the sim runs, the actor outputs actions, the viewer connects, but the motion
  is meaningless.

  Returns:
      ``(env, wm, actor, motion_names)`` ready for a viewer.
  """
  import torch
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_env_cfg
  from mjlab.tasks.tracking.mdp import MotionCommandCfg

  from supermimic.runners.run_config import check_representation_matches
  from supermimic.runners.supermimic_runner import build_actor, build_world_model

  print(f"[INFO] Loading environment: {task}")
  env_cfg = load_env_cfg(task, play=True)
  env_cfg.scene.num_envs = 1
  env_cfg.observations["actor"].enable_corruption = True

  if random_weights:
    runner_cfg, run = load_cfg_from_defaults()
  elif kind == "cloud":
    runner_cfg, run = load_cfg_from_cloud(model)
  else:
    runner_cfg, run = load_cfg_from_local(Path(model))

  check_representation_matches(task, runner_cfg.representation)

  command_term = env_cfg.commands["motion"]
  assert isinstance(command_term, MotionCommandCfg)
  motion_names = resolve_motions(motion_file, run, command_term)

  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=device))
  wm = build_world_model(runner_cfg, env, device)
  actor = build_actor(runner_cfg, wm, device)

  if random_weights:
    print("[WARN] --random-weights: keeping the initialisation, no .pt read")
    print("[WARN] Expect erratic motion and frequent anchor_pos terminations.")
  else:
    model_dir = resolve_weights_dir(kind, model, run)
    print(f"[INFO] Weights directory: {model_dir}")
    bundle = torch.load(model_dir / "world_model.pt", map_location=device)
    wm.load_bundle(bundle)
    actor.load_state_dict(torch.load(model_dir / "actor.pt", map_location=device))

  # eval() only switches off dropout / BN updates; it carries no weights.
  wm.dynamics.eval()
  actor.eval()

  print(
    f"[INFO] Actor ready ({sum(p.numel() for p in actor.parameters()):,} "
    f"params), representation={runner_cfg.representation}, "
    f"tasks={list(actor.task_specs)}"
  )
  return env, wm, actor, motion_names


def pick_viewer(requested: str) -> str:
  """Resolve ``auto`` into a concrete viewer for this host."""
  if requested != "auto":
    return requested
  has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
  return "native" if has_display else "viser"


def run_viewer(env, wm, actor, motion_names, args) -> None:
  """Hand the loaded model to the requested viewer."""
  from supermimic.scripts.viewers import (
    SuperMimicNativeViewer,
    SuperMimicViserViewer,
    create_wm_vis_model,
  )

  wm_vis_model = create_wm_vis_model(env.unwrapped.sim.mj_model)
  shared = {
    "env": env,
    "actor": actor,
    "dynamics": wm.dynamics,
    "representation": wm.representation,
    "wm_vis_model": wm_vis_model,
    "num_steps_rollout": args.num_steps_rollout,
    "sim_context": wm.sim_context,
    "task_specs": actor.task_specs,
    "initial_task": args.initial_task,
  }

  resolved = pick_viewer(args.viewer)
  print(f"[INFO] Starting viewer: {resolved}")
  if resolved == "native":
    SuperMimicNativeViewer(**shared).run()
  else:
    SuperMimicViserViewer(motion_names=motion_names, **shared).run()


def main() -> int:
  args = parse_args()

  if args.list_runs:
    list_cloud_runs("xdrshjr-xdu/supermimic")
    return 0

  if args.random_weights:
    kind = None
    print("[INFO] Model source: none (--random-weights)")
  elif not args.model:
    raise SystemExit(
      "infer.py: --model is required (local dir or run path); pass "
      "--random-weights to run an untrained actor instead"
    )
  else:
    kind = classify_source(args.source, args.model)
    print(f"[INFO] Model source: {kind} ({args.model})")

  import torch
  from mjlab.utils.torch import configure_torch_backends

  configure_torch_backends()
  device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  print(f"[INFO] Device: {device}")

  env, wm, actor, motion_names = load_weights(
    kind,
    args.model,
    args.task,
    device,
    args.motion_file,
    random_weights=args.random_weights,
  )

  if args.check_only:
    print("[INFO] --check-only: weights loaded, skipping the viewer")
    env.close()
    return 0

  try:
    run_viewer(env, wm, actor, motion_names, args)
  finally:
    env.close()
  return 0


if __name__ == "__main__":
  sys.exit(main())
