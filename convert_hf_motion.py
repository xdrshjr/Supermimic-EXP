"""把 HuggingFace 的 G1 retargeted 动作（.pkl）转成 SuperMimic 的 motion.npz。

来源数据集：https://huggingface.co/datasets/openhe/g1-retargeted-motions
（MIT 许可，Lafan1 / ACCAD / dance_db / kungfu 已 retarget 到 Unitree G1）

数据差异，转换时都要补上：

| 项 | 源数据 | SuperMimic 需要 | 处理 |
|---|---|---|---|
| DOF | 23 | 29 | 6 个手腕关节补 0 |
| 四元数 | xyzw | wxyz | 重排 |
| 帧率 | 30 | 50（可配） | 线性插值重采样 |
| 速度 | 无 | lin_vel_w / ang_vel_w | 重采样后差分求导 |
| 关节名 | 无 | 29 个精确名字 | 按固定顺序写入 |

输入与输出路径必须从命令行给出（脚本不带本机路径）：

    python convert_hf_motion.py <input.pkl> <output.npz>

其余可配置项都在下面的「参数区」里。
"""

from __future__ import annotations

import sys

import joblib
import numpy as np

# ============================================================================
# 参数区：要改就改这里
# ============================================================================

# 输入 .pkl 路径。留空 = 命令行第 1 个参数；两者都没有就报错退出。
# 这里故意不给默认值：写死本机路径的东西不该进仓库。
INPUT_PKL = ""

# 输出 .npz 路径。留空 = 命令行第 2 个参数；两者都没有就报错退出。
OUTPUT_NPZ = ""

# 输出帧率。mjlab 的 csv_to_npz 默认 50，保持一致。
OUTPUT_FPS = 50.0

# 源数据没有 6 个手腕关节，用这个值填充（弧度，0 = 手腕伸直）
WRIST_FILL = 0.0

# 是否在转换后打印统计，便于确认数据合理
VERBOSE = True

# ============================================================================
# SuperMimic / mjlab 期望的 29 个关节，顺序必须完全一致
# 来源：mjlab_research/src/mjlab/scripts/csv_to_npz.py:189-219
# ============================================================================

TARGET_JOINTS = [
  "left_hip_pitch_joint",
  "left_hip_roll_joint",
  "left_hip_yaw_joint",
  "left_knee_joint",
  "left_ankle_pitch_joint",
  "left_ankle_roll_joint",
  "right_hip_pitch_joint",
  "right_hip_roll_joint",
  "right_hip_yaw_joint",
  "right_knee_joint",
  "right_ankle_pitch_joint",
  "right_ankle_roll_joint",
  "waist_yaw_joint",
  "waist_roll_joint",
  "waist_pitch_joint",
  "left_shoulder_pitch_joint",
  "left_shoulder_roll_joint",
  "left_shoulder_yaw_joint",
  "left_elbow_joint",
  "left_wrist_roll_joint",
  "left_wrist_pitch_joint",
  "left_wrist_yaw_joint",
  "right_shoulder_pitch_joint",
  "right_shoulder_roll_joint",
  "right_shoulder_yaw_joint",
  "right_elbow_joint",
  "right_wrist_roll_joint",
  "right_wrist_pitch_joint",
  "right_wrist_yaw_joint",
]

# 源 .pkl 的 23 个 DOF 顺序 → TARGET_JOINTS 的下标。
# 依据：逐列统计确认 idx3/9 膝盖恒正、左右对称、waist 三列幅值最小。
# -1 表示源数据没有这个关节，填 WRIST_FILL。
SOURCE_TO_TARGET = [
  0,
  1,
  2,
  3,
  4,
  5,  # 左腿
  6,
  7,
  8,
  9,
  10,
  11,  # 右腿
  12,
  13,
  14,  # 腰 yaw/roll/pitch
  15,
  16,
  17,
  18,  # 左臂 shoulder(3) + elbow
  -1,
  -1,
  -1,  # 左腕 roll/pitch/yaw（源数据没有）
  19,
  20,
  21,
  22,  # 右臂 shoulder(3) + elbow
  -1,
  -1,
  -1,  # 右腕 roll/pitch/yaw
]


# ============================================================================
# 以下为实现，一般不需要改
# ============================================================================


def quat_xyzw_to_wxyz(quat: np.ndarray) -> np.ndarray:
  """HF 的 root_rot 是 xyzw；MuJoCo / mjlab 用 wxyz。"""
  return quat[:, [3, 0, 1, 2]]


def resample_indices(num_frames: int, src_fps: float, dst_fps: float):
  """线性重采样的 (lo, hi, alpha) 三元组，长度为输出帧数。"""
  if abs(src_fps - dst_fps) < 1e-9:
    idx = np.arange(num_frames, dtype=np.float64)
  else:
    duration = (num_frames - 1) / src_fps
    out_frames = int(np.floor(duration * dst_fps)) + 1
    idx = np.linspace(0, num_frames - 1, out_frames)
  lo = np.floor(idx).astype(np.int64)
  hi = np.minimum(lo + 1, num_frames - 1)
  alpha = (idx - lo)[:, None]
  return lo, hi, alpha


def lerp(values: np.ndarray, lo, hi, alpha) -> np.ndarray:
  return values[lo] * (1.0 - alpha) + values[hi] * alpha


def slerp_quat_wxyz(quat: np.ndarray, lo, hi, alpha) -> np.ndarray:
  """按最短路径做四元数球面插值，避免线性插值造成的非单位四元数。"""
  q0 = quat[lo]
  q1 = quat[hi]
  dot = np.sum(q0 * q1, axis=-1, keepdims=True)
  q1 = np.where(dot < 0.0, -q1, q1)
  dot = np.abs(dot).clip(0.0, 1.0)

  # 夹角很小时退化为线性插值，避免除以 sin(0)
  near = dot > 0.9995
  theta = np.arccos(dot)
  sin_theta = np.sin(theta)

  a = np.where(
    near, 1.0 - alpha, np.sin((1.0 - alpha) * theta) / np.where(near, 1.0, sin_theta)
  )
  b = np.where(near, alpha, np.sin(alpha * theta) / np.where(near, 1.0, sin_theta))
  out = q0 * a + q1 * b
  return out / np.linalg.norm(out, axis=-1, keepdims=True)


def quat_wxyz_to_ang_vel(quat: np.ndarray, dt: float) -> np.ndarray:
  """由相邻帧四元数求世界系角速度（轴角 / dt）。"""
  q0 = quat[:-1]
  q1 = quat[1:]

  # 相对旋转 q1 * conj(q0)，按 wxyz 分量展开
  w0, x0, y0, z0 = q0[:, 0], q0[:, 1], q0[:, 2], q0[:, 3]
  w1, x1, y1, z1 = q1[:, 0], q1[:, 1], q1[:, 2], q1[:, 3]

  rel_w = w1 * w0 + x1 * x0 + y1 * y0 + z1 * z0
  rel_x = -w1 * x0 + x1 * w0 - y1 * z0 + z1 * y0
  rel_y = -w1 * y0 + x1 * z0 + y1 * w0 - z1 * x0
  rel_z = -w1 * z0 - x1 * y0 + y1 * x0 + z1 * w0

  rel = np.stack([rel_w, rel_x, rel_y, rel_z], axis=-1)
  # 取最短路径
  rel[rel[:, 0] < 0.0] *= -1.0

  vec = rel[:, 1:]
  sin_half = np.linalg.norm(vec, axis=-1, keepdims=True)
  angle = 2.0 * np.arctan2(sin_half, rel[:, 0:1])
  axis = vec / np.maximum(sin_half, 1e-8)
  omega = axis * angle / dt
  # 复制最后一帧，保持与位移等长
  return np.concatenate([omega, omega[-1:]], axis=0)


def expand_joints(source_dof: np.ndarray) -> np.ndarray:
  """把 (T, 23) 按 SOURCE_TO_TARGET 映射成 (T, 29)。"""
  out = np.full((source_dof.shape[0], len(TARGET_JOINTS)), WRIST_FILL)
  for target_idx, source_idx in enumerate(SOURCE_TO_TARGET):
    if source_idx >= 0:
      out[:, target_idx] = source_dof[:, source_idx]
  return out


def convert(input_pkl: str, output_npz: str) -> dict[str, np.ndarray]:
  data = joblib.load(input_pkl)
  key = list(data.keys())[0]
  motion = data[key]

  root_pos = np.asarray(motion["root_trans_offset"], dtype=np.float64)
  root_quat = quat_xyzw_to_wxyz(np.asarray(motion["root_rot"], dtype=np.float64))
  source_dof = np.asarray(motion["dof"], dtype=np.float64)
  src_fps = float(motion.get("fps", 30))

  joint_pos = expand_joints(source_dof)

  lo, hi, alpha = resample_indices(len(root_pos), src_fps, OUTPUT_FPS)
  pos = lerp(root_pos, lo, hi, alpha)
  quat = slerp_quat_wxyz(root_quat, lo, hi, alpha)
  dof = lerp(joint_pos, lo, hi, alpha)

  dt = 1.0 / OUTPUT_FPS
  lin_vel = np.gradient(pos, dt, axis=0)
  ang_vel = quat_wxyz_to_ang_vel(quat, dt)
  joint_vel = np.gradient(dof, dt, axis=0)

  return {
    "root_pos_w": pos.astype(np.float32),
    "root_quat_w": quat.astype(np.float32),
    "root_lin_vel_w": lin_vel.astype(np.float32),
    "root_ang_vel_w": ang_vel.astype(np.float32),
    "joint_pos": dof.astype(np.float32),
    "joint_vel": joint_vel.astype(np.float32),
    "joint_names": np.array(TARGET_JOINTS),
    "fps": np.float32(OUTPUT_FPS),
  }


def describe(fields: dict[str, np.ndarray]) -> None:
  frames = fields["joint_pos"].shape[0]
  fps = float(fields["fps"])
  print(f"  帧数            : {frames}")
  print(f"  帧率            : {fps:.1f}")
  print(f"  时长            : {frames / fps:.2f} s")
  print(f"  关节数          : {fields['joint_pos'].shape[1]}")
  print(
    f"  根高度 min/max  : {fields['root_pos_w'][:, 2].min():.3f} / "
    f"{fields['root_pos_w'][:, 2].max():.3f} m"
  )
  print(
    f"  根速度 max      : {np.linalg.norm(fields['root_lin_vel_w'], axis=1).max():.2f} m/s"
  )
  print(
    f"  角速度 max      : {np.linalg.norm(fields['root_ang_vel_w'], axis=1).max():.2f} rad/s"
  )
  quat_norm = np.linalg.norm(fields["root_quat_w"], axis=1)
  print(f"  四元数模长偏差  : {np.abs(quat_norm - 1.0).max():.2e}")


def main() -> int:
  input_pkl = sys.argv[1] if len(sys.argv) > 1 else INPUT_PKL
  output_npz = sys.argv[2] if len(sys.argv) > 2 else OUTPUT_NPZ

  missing = [
    name
    for name, value in (("input .pkl", input_pkl), ("output .npz", output_npz))
    if not value
  ]
  if missing:
    print(f"missing {', '.join(missing)}; usage:", file=sys.stderr)
    print("  python convert_hf_motion.py <input.pkl> <output.npz>", file=sys.stderr)
    return 2

  print(f"[1/3] 读取 {input_pkl}")
  fields = convert(input_pkl, output_npz)

  print(f"[2/3] 写入 {output_npz}")
  np.savez(output_npz, **fields)

  print("[3/3] 结果")
  if VERBOSE:
    describe(fields)
  print("完成。")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
