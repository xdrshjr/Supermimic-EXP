"""Tests for the inference entry point's source sniffing and weight lookup."""

from __future__ import annotations

import infer
import pytest


def test_explicit_kinds_pass_through(tmp_path):
  assert infer.classify_source("local", str(tmp_path)) == "local"
  assert infer.classify_source("cloud", "e/p/r") == "cloud"


def test_unknown_kind_is_rejected():
  with pytest.raises(ValueError, match="unknown --source"):
    infer.classify_source("s3", "e/p/r")


def test_auto_prefers_an_existing_path(tmp_path):
  # A directory that exists wins even though it also splits into 1 segment.
  assert infer.classify_source("auto", str(tmp_path)) == "local"


def test_auto_accepts_a_three_segment_run_path():
  assert infer.classify_source("auto", "entity/project/run_id") == "cloud"


@pytest.mark.parametrize(
  "model",
  [
    "entity/project/runs/run_id",  # four segments: wandb rejects this shape too
    "project/run_id",
    "run_id",
  ],
)
def test_auto_rejects_ambiguous_values(model):
  with pytest.raises(ValueError, match="cannot tell local from cloud"):
    infer.classify_source("auto", model)


@pytest.mark.parametrize("model", ["", "   "])
def test_auto_rejects_blank_model(model):
  # Path("") is ".", so blank must not silently resolve to the cwd.
  with pytest.raises(ValueError, match="empty --model"):
    infer.classify_source("auto", model)


def test_local_weights_dir_must_hold_both_files(tmp_path):
  with pytest.raises(FileNotFoundError, match="actor.pt"):
    infer.resolve_weights_dir("local", str(tmp_path), None)


def test_local_weights_dir_is_returned_when_complete(tmp_path):
  for name in infer.WEIGHT_FILES:
    (tmp_path / name).write_bytes(b"stub")
  assert infer.resolve_weights_dir("local", str(tmp_path), None) == tmp_path


def test_cloud_source_without_a_model_artifact_fails(tmp_path):
  class Run:
    id = "abcd1234"
    logged_artifacts = lambda self: []  # noqa: E731

  # download_model_dir rejects a run that never logged a 'latest' model.
  from supermimic.utils.wandb_artifacts import download_model_dir

  with pytest.raises(RuntimeError, match="No 'model' artifact"):
    download_model_dir(Run())


def test_default_motion_exists():
  # The fallback the script advertises must actually be on disk.
  assert infer.DEFAULT_MOTION.is_file(), f"{infer.DEFAULT_MOTION} is missing"
