"""Tests for the offline branches in the W&B artifact helpers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import wandb

from supermimic.utils import wandb_artifacts


class FakeArtifact:
  """Stands in for ``wandb.Artifact``: records the files it was given."""

  def __init__(self, files: list[str], on_add=None):
    self.name = "model"
    self.type = "model"
    self.files = files
    self._on_add = on_add

  def add_file(self, path: str) -> None:
    if self._on_add is not None:
      self._on_add(path)


class FakeRun:
  """Minimal run: the helpers only read mode, id, entity, project."""

  def __init__(self, mode: str):
    self.settings = SimpleNamespace(mode=mode)
    self.id = "run123"
    self.entity = "team"
    self.project = "supermimic"
    self.logged: list[FakeArtifact] = []

  def log_artifact(self, artifact: FakeArtifact) -> None:
    self.logged.append(artifact)


class FakeApi:
  """Fails the test if anything reaches the network."""

  def __init__(self):
    self.calls = 0

  def artifacts(self, *args, **kwargs):
    self.calls += 1
    raise AssertionError("offline run must not query the artifact collection")


@pytest.mark.parametrize(
  "mode,expected",
  [("offline", True), ("disabled", True), ("online", False)],
)
def test_is_offline_run_reads_the_runs_mode(mode, expected):
  assert wandb_artifacts.is_offline_run(FakeRun(mode)) is expected


def test_is_offline_run_treats_an_unknown_run_as_offline():
  # A run without settings must not be treated as reachable.
  assert wandb_artifacts.is_offline_run(SimpleNamespace()) is True


def test_offline_log_queues_the_artifact_and_skips_the_prune(monkeypatch, tmp_path):
  weights = tmp_path / "actor.pt"
  weights.write_bytes(b"stub")
  run = FakeRun("offline")
  api = FakeApi()
  added: list[str] = []

  monkeypatch.setattr(wandb, "run", run)
  monkeypatch.setattr(wandb, "Artifact", lambda *a, **k: FakeArtifact([], added.append))
  monkeypatch.setattr(wandb, "Api", lambda: api)

  wandb_artifacts.log_model_artifact([str(weights)])

  assert added == [str(weights)]  # the checkpoint is still queued for `wandb sync`
  assert len(run.logged) == 1
  assert api.calls == 0


def test_online_log_still_prunes_old_versions(monkeypatch, tmp_path):
  weights = tmp_path / "actor.pt"
  weights.write_bytes(b"stub")
  run = FakeRun("online")
  deleted: list[str] = []

  class Version:
    def __init__(self, index: int, aliased: bool = False):
      self.version = f"v{index}"
      self.aliases = ["latest"] if aliased else []

    def delete(self) -> None:
      deleted.append(self.version)

  class Api:
    def artifacts(self, artifact_type, collection):
      assert artifact_type == "model"
      assert collection == "team/supermimic/model-run123"
      return [Version(i) for i in range(1, 8)]

  monkeypatch.setattr(wandb, "run", run)
  monkeypatch.setattr(wandb, "Artifact", lambda *a, **k: FakeArtifact([]))
  monkeypatch.setattr(wandb, "Api", Api)

  wandb_artifacts.log_model_artifact([str(weights)], keep_last=2, milestone_every=100)

  assert deleted == ["v1", "v2", "v3", "v4", "v5"]
