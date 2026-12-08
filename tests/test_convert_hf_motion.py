"""Tests for the HuggingFace motion converter's argument contract."""

from __future__ import annotations

import convert_hf_motion
import numpy as np
import pytest


def make_fields(num_frames: int = 2) -> dict[str, np.ndarray]:
  """The smallest field set ``describe`` can print, without a real .pkl."""
  return {
    "root_pos_w": np.zeros((num_frames, 3), dtype=np.float32),
    "root_quat_w": np.tile(np.array([1.0, 0.0, 0.0, 0.0], np.float32), (num_frames, 1)),
    "root_lin_vel_w": np.zeros((num_frames, 3), dtype=np.float32),
    "root_ang_vel_w": np.zeros((num_frames, 3), dtype=np.float32),
    "joint_pos": np.zeros((num_frames, 29), dtype=np.float32),
    "joint_vel": np.zeros((num_frames, 29), dtype=np.float32),
    "joint_names": np.array(convert_hf_motion.TARGET_JOINTS),
    "fps": np.float32(convert_hf_motion.OUTPUT_FPS),
  }


def test_missing_paths_are_rejected_with_usage(monkeypatch, capsys):
  # The script ships no baked-in paths, so a bare call must not guess one.
  monkeypatch.setattr("sys.argv", ["convert_hf_motion.py"])

  assert convert_hf_motion.main() == 2

  err = capsys.readouterr().err
  assert "usage" in err
  assert "<input.pkl> <output.npz>" in err


def test_command_line_arguments_reach_convert(monkeypatch):
  seen = {}

  def fake_convert(input_pkl, output_npz):
    seen["input"] = input_pkl
    seen["output"] = output_npz
    return make_fields()

  monkeypatch.setattr(convert_hf_motion, "convert", fake_convert)
  monkeypatch.setattr(convert_hf_motion.np, "savez", lambda *a, **k: None)
  monkeypatch.setattr("sys.argv", ["convert_hf_motion.py", "in.pkl", "out.npz"])

  assert convert_hf_motion.main() == 0
  assert seen == {"input": "in.pkl", "output": "out.npz"}


def test_parameter_block_is_the_fallback_when_argv_is_empty(monkeypatch):
  # Filling in the parameter block still works without command-line arguments.
  monkeypatch.setattr(convert_hf_motion, "INPUT_PKL", "cfg_in.pkl")
  monkeypatch.setattr(convert_hf_motion, "OUTPUT_NPZ", "cfg_out.npz")
  monkeypatch.setattr("sys.argv", ["convert_hf_motion.py"])
  seen = {}

  def fake_convert(input_pkl, output_npz):
    seen["input"] = input_pkl
    seen["output"] = output_npz
    return make_fields()

  monkeypatch.setattr(convert_hf_motion, "convert", fake_convert)
  monkeypatch.setattr(convert_hf_motion.np, "savez", lambda *a, **k: None)

  assert convert_hf_motion.main() == 0
  assert seen == {"input": "cfg_in.pkl", "output": "cfg_out.npz"}


@pytest.mark.parametrize("argv", [[], ["only_in.pkl"]])
def test_either_missing_path_reports_what_is_missing(monkeypatch, capsys, argv):
  monkeypatch.setattr("sys.argv", ["convert_hf_motion.py", *argv])

  assert convert_hf_motion.main() == 2

  err = capsys.readouterr().err
  assert "missing" in err
