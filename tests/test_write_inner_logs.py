"""Coordinator option ``write_inner_logs``: False skips the per-iteration inner-loop log SP_k/SP_k_<iter>.out."""
import os
from types import SimpleNamespace

from DMDO.subproblem.subproblem import SubProblem


def _stub(tmp_path, write_inner_logs):
  coord = SimpleNamespace() if write_inner_logs is None else SimpleNamespace(write_inner_logs=write_inner_logs)
  return SimpleNamespace(index=2, iter=7, coord=coord, vars=[], resps=[], initialize_IL_res_file=lambda f: open(f, "w").close())


def test_inner_log_skipped_when_off(tmp_path):
  sp = _stub(tmp_path, False)
  SubProblem.prepare_post(sp, os.path.join(tmp_path, "coordination_summary.out"))
  assert sp.Il_file is None
  # postDir is still set (the detector hmin lookup derives the history path from it).
  assert sp.postDir.endswith("SP_2")
  assert not os.path.exists(os.path.join(sp.postDir, "SP_2_7.out"))


def test_inner_log_written_by_default(tmp_path):
  for flag in (None, True):  # attribute missing (older pickles) or True
    sp = _stub(tmp_path, flag)
    SubProblem.prepare_post(sp, os.path.join(tmp_path, "coordination_summary.out"))
    assert sp.Il_file.endswith(os.path.join("SP_2", "SP_2_7.out"))
    assert os.path.exists(sp.Il_file)
