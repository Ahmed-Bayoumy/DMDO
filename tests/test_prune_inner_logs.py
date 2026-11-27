"""Coordinator option ``prune_inner_logs``: each subproblem keeps only its latest inner log SP_k/SP_k_<iter>.out."""
import os
from types import SimpleNamespace

from DMDO.subproblem.subproblem import SubProblem


def _stub(prune):
  coord = SimpleNamespace(write_inner_logs=True) if prune is None else SimpleNamespace(write_inner_logs=True, prune_inner_logs=prune)
  return SimpleNamespace(index=3, iter=1, coord=coord, vars=[], resps=[], initialize_IL_res_file=lambda f: open(f, "w").close())


def _iterate(sp, tmp_path, n):
  for it in range(1, n + 1):
    sp.iter = it
    SubProblem.prepare_post(sp, os.path.join(tmp_path, "coordination_summary.out"))


def test_prune_keeps_only_latest(tmp_path):
  sp = _stub(True)
  _iterate(sp, tmp_path, 4)
  assert sorted(os.listdir(sp.postDir)) == ["SP_3_4.out"]
  assert sp.Il_file.endswith("SP_3_4.out") and os.path.exists(sp.Il_file)


def test_no_prune_by_default(tmp_path):
  for flag in (None, False):
    sp = _stub(flag)
    _iterate(sp, tmp_path / str(flag), 3)
    assert sorted(os.listdir(sp.postDir)) == ["SP_3_1.out", "SP_3_2.out", "SP_3_3.out"]


def test_same_iteration_not_deleted(tmp_path):
  sp = _stub(True)
  _iterate(sp, tmp_path, 2)
  SubProblem.prepare_post(sp, os.path.join(tmp_path, "coordination_summary.out"))  # same iter again
  assert os.path.exists(sp.Il_file)
