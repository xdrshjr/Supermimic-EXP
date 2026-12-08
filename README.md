# SuperMimic

[Project page](https://supermimic.github.io) | [Paper](https://arxiv.org/abs/2610.28480)

SuperMimic trains a humanoid whole-body motion tracker with one differentiable world
model, built on [mjlab](https://github.com/mujocolab/mjlab).

Instead of learning a policy directly against physics (PPO), it first fits a world
model that predicts how the simulator state evolves under an action, then trains the
actor inside that learned model. Two representations of the same motion are compared:
generalized coordinates (joint angles + one root pose) and maximal coordinates (every
rigid body described independently).

---

## Setup

Install [uv](https://docs.astral.sh/uv/):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Clone both repos as **siblings** — `pyproject.toml` resolves `mjlab` through the
relative path `../mjlab_research`, so the directory layout matters:

```bash
mkdir supermimic_ws && cd supermimic_ws
git clone git@github.com:HybridRobotics/supermimic.git
git clone git@github.com:HybridRobotics/mjlab_research.git
cd supermimic
uv sync
```

`uv sync` installs the dev group (pytest, ruff, pyright, pre-commit) as well; `dev` is a
PEP 735 dependency group, so `pip install -e .[dev]` installs nothing.

### Local Windows workstation

This checkout is set up for native Windows (not WSL). The details that bite on this
machine are recorded in [`CLAUDE.md`](CLAUDE.md) — in particular:

- `PYTHONPATH` is set at user level to an Anaconda path and shadows the venv's numpy,
  so it must be overridden to `src;../mjlab_research/src` for every run.
- `uv sync` reverts torch to the CPU wheel; the CUDA build has to be reinstalled.
- `torch.compile` needs both Triton and MSVC — the C++ fallback path requires
  `CXX` / `INCLUDE` / `LIB` / `LIBPATH`, which are intentionally absent from `PATH`.

Debugging inside PyCharm is covered separately in [`debug.md`](debug.md).

---

## Tasks

`train.py`, `play.py` and `benchmark.py` all take a task ID as their first positional
argument. The ID is validated against the registry at parse time, so a typo fails
immediately with the list of valid choices.

**SuperMimic's own tasks** — these use `SuperMimicRunner` (world model + latent actor):

| Task ID | Representation | State layout |
| --- | --- | --- |
| `SuperMimic-GenCoord-G1` | generalized coordinates | root pos+quat, then 29 joint angles |
| `SuperMimic-MaxCoord-G1` | maximal coordinates | pos+quat+lin+ang for every rigid body |

Selecting a `MaxCoord` task sets `--runner.representation maxcoord` automatically.

**mjlab's tasks**, also registered and runnable from the same entrypoints. They are
useful as smoke tests and as baselines, and they train with PPO rather than a world
model:

| Task ID | Robot | Learns |
| --- | --- | --- |
| `Mjlab-Cartpole-Balance` | cart + pole | hold the pole upright (1 env, seconds to run) |
| `Mjlab-Cartpole-Swingup` | cart + pole | swing the pole up and balance it |
| `Mjlab-Lift-Cube-Yam` | YAM 6-DoF arm | grasp a cube and lift it |
| `Mjlab-Lift-Cube-Yam-Rgb` | YAM + camera | same, from RGB observations |
| `Mjlab-Lift-Cube-Yam-Depth` | YAM + camera | same, from depth observations |
| `Mjlab-Multi-Cube-Seg-Yam` | YAM + camera | stack 3 cubes, segmentation input |
| `Mjlab-Velocity-Flat-Unitree-Go1` | Go1 quadruped | walk at a commanded velocity, flat ground |
| `Mjlab-Velocity-Rough-Unitree-Go1` | Go1 quadruped | same, rough terrain with curriculum |
| `Mjlab-Velocity-Flat-Unitree-G1` | G1 humanoid | walk at a commanded velocity, flat ground |
| `Mjlab-Velocity-Rough-Unitree-G1` | G1 humanoid | same, rough terrain with curriculum |
| `Mjlab-Tracking-Flat-Unitree-G1` | G1 humanoid | track a reference motion (PPO baseline) |
| `Mjlab-Tracking-Flat-Unitree-G1-No-State-Estimation` | G1 humanoid | same, without anchor pose / base velocity |

The camera-based tasks need a working OpenGL context; `MUJOCO_GL=disable` (the value the
test configuration sets) will break them.

---

## Motion data

Training needs a reference motion to imitate. Two sources work:

**1. A local `.npz` file** — pass `--motion-file`. The path is used as-is; nothing is
downloaded or copied.

**2. A W&B registry artifact** — omit `--motion-file` and the default
`--registry-name supermimic/wandb-registry-motions/lafan_run1_subject5` is fetched
through `wandb.Api()`. Requires `wandb login`.

An `.npz` must contain exactly these keys, all `float32` (except the last two):

| Key | Shape | Meaning |
| --- | --- | --- |
| `root_pos_w` | `(T, 3)` | root link position, world frame, metres |
| `root_quat_w` | `(T, 4)` | root link orientation, quaternion `(w, x, y, z)` |
| `root_lin_vel_w` | `(T, 3)` | root linear velocity, m/s |
| `root_ang_vel_w` | `(T, 3)` | root angular velocity, rad/s |
| `joint_pos` | `(T, J)` | joint angles, rad |
| `joint_vel` | `(T, J)` | joint velocities, rad/s |
| `joint_names` | `(J,)` | must equal the robot's joint names, in order |
| `fps` | scalar | frames per second |

`J` is 29 for the Unitree G1. Every clip needs at least two frames, and when several
files are passed they must share one `fps`.

> **`assets/motions/standing_synthetic.npz` is a placeholder, not real data.** It is
> 120 frames of a robot standing perfectly still. It exists so the pipeline can be
> exercised without network access, and it is not usable for actual training: the
> reference is constant, so every tracking-error metric drifts upward while the policy
> optimises against world-model artefacts instead. Use it only to confirm that the code
> runs.

---

## Training

```bash
CUDA_VISIBLE_DEVICES=<GPU_ID> uv run src/supermimic/scripts/train.py \
  <TASK_ID> --runner.run-name <description>
```

A short run that produces something inspectable:

```bash
uv run src/supermimic/scripts/train.py SuperMimic-GenCoord-G1 \
  --num-envs 512 \
  --motion-file assets/motions/standing_synthetic.npz \
  --runner.run-name smoke \
  --runner.max-iterations 800 \
  --runner.log-interval 20 \
  --runner.save-interval 200
```

### Long runs on Windows

[`train_10h.ps1`](train_10h.ps1) wraps the launch for multi-hour training on this
workstation. It derives the iteration count from a target duration and a measured
per-iteration cost, and it configures the environment that a bare shell gets wrong.

```powershell
.\train_10h.ps1                 # 9 hours by default
.\train_10h.ps1 -DryRun         # print the command, start nothing
.\train_10h.ps1 -TargetHours 10 -SecPerIter 0.40
```

It sets `PYTHONPATH` to override the Anaconda one, discovers the MSVC toolchain,
refuses to start when `wandb` is not logged in or when the server rejects writes
(unless `-Offline`), computes `log-interval` and `save-interval` so W&B receives
roughly 1000 points and 20 checkpoints, and mirrors the console to a UTF-8 log
under `logs/`.

The W&B host comes from `-WandbHost`, then `WANDB_BASE_URL`, then the public
default. A dedicated or self-hosted instance needs one of the first two, and its
`wandb login` needs the matching `--host`.

**Calibrate before committing ten hours.** `-SecPerIter 0.33` is the steady-state value
measured at 512 envs on an RTX 2080 Ti. Run `-TargetHours 0.1` once, read `Iteration
time` from the log, and pass the real figure back in.

Two things inflate wall time beyond the sampling rate: the first iterations include
`torch.compile` (tens of seconds, and it recompiles because the 2080 Ti has no native
bfloat16), and every `save-interval` writes and uploads three checkpoint files. Raising
`--runner.save-interval` matters more than it looks — with 100k iterations and the
default of 200, that is 500 uploads.

## Playback

```bash
uv run src/supermimic/scripts/play.py <TASK_ID> --wandb-path <RUN_PATH>
```

`--wandb-path` must name an existing run (`<entity>/<project>/<run_id>`); the policy,
critic and world model are pulled from its `:latest` model artifact. Once the viewer is
open, the motion and velocity tasks can be switched from its dropdown.

`--viewer` accepts `auto`, `native` or `viser`. `auto` picks `native` when
`DISPLAY` / `WAYLAND_DISPLAY` is set and `viser` otherwise; on a headless host use
`viser` explicitly. Pass `--motion-file` to override the clip inherited from the run.

## Inference from a checkpoint

`infer.py` loads trained weights and rolls them out in the sim. The weights come from
either a local folder (a `logs/<task>/<timestamp>` training dir or an
`artifacts/model-*-vN` download) or a W&B run:

```bash
# local checkpoint: no network, no artifact download
python infer.py --source local --model logs/SuperMimic-GenCoord-G1/<timestamp>

# W&B run: downloads its 'latest' model artifact, cached by digest afterwards
python infer.py --source cloud --model <entity>/<project>/<run_id>

# confirm the weights load without opening the viewer
python infer.py --model <path> --check-only

# run an untrained actor: no checkpoint read at all (pipeline smoke test)
python infer.py --random-weights

# see which runs have a model artifact
python infer.py --list-runs
```

`--source` defaults to `auto`: an existing path is local, a three-segment
`entity/project/run_id` is cloud. A local folder carries no runner config, so
`SuperMimicRunnerCfg` defaults are assumed — drop a `runner_cfg.json` beside the
weights if that run used other values, or the shapes will not line up.

On Windows, `infer.ps1` wraps the above: it picks the project venv, sets
`PYTHONPATH`, and pins `WANDB_BASE_URL` to the official server (a stray
`~/.config/wandb/settings` with a foreign `base_url` would otherwise turn artifact
uploads into `AuthenticationError`).

```powershell
.\infer.ps1                                              # newest local checkpoint
.\infer.ps1 -Model <entity>/<project>/<run_id>           # cloud
.\infer.ps1 -ListRuns                                    # what is playable
.\infer.ps1 -Model <dir> -CheckOnly                      # load-only smoke test
.\infer.ps1 -RandomWeights                               # untrained actor, no checkpoint
```

## Benchmark

```bash
uv run src/supermimic/scripts/benchmark.py --wandb-path <RUN_PATH>
```

Sweeps `--num-envs-list` (default `[64, 128, 256, 512, 1024, 2048, 4096]`) and reports
throughput per batch size, separating environment stepping from the world model and
policy. Also requires a logged-in W&B session and a real run path.

---

## Tests

```bash
.venv\Scripts\python.exe -m pytest -q      # Windows
uv run pytest -q                            # generic
```

205 tests. One of them drives a real `torch.compile` graph through the C++ fallback and
therefore needs the MSVC toolchain on `PATH`-less Windows — run it through the
`.run\pytest_all.run.xml` configuration (which supplies `CXX` / `INCLUDE` / `LIB` /
`LIBPATH`) or from a `vcvars64.bat` shell, or it fails with
`InductorError: InvalidCxxCompiler`.

---

## Layout

```
src/supermimic/
  representations.py     state representation: encode, predict, apply
  models.py              dynamics MLP, multi-encoder actor
  sim_context.py         simulator parameters fed to the dynamics model
  replay_buffer.py       transition storage
  envs/                  world-model env, start-state sampling
  learners/              world-model learner, policy learner
  runners/               training loop, config reload, exporters
  tasks/                 task registration and environment configs
  scripts/               train.py, play.py, benchmark.py
  utils/                 logging, W&B artifacts, geometry helpers
assets/motions/          reference motion clips
logs/                    per-run checkpoints (git-ignored)
```

---

## Acknowledgements

SuperMimic contains code inspired by these projects:

- [ControlVAE](https://github.com/heyuanYao-pku/Control-VAE) (BSD-3-Clause)
- [robotic_world_model](https://github.com/leggedrobotics/robotic_world_model) (Apache-2.0)
- [DreamerV3](https://github.com/danijar/dreamerv3) (MIT)

## License

Copyright 2026 The SuperMimic Authors.

Released under the [Apache License 2.0](LICENSE).
