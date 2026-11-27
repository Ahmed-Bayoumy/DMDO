# ------------------------------------------------------------------------------------#
#  Distributed Multidisciplinary Design Optimization - DMDO                           #
#                                                                                     #
#  Author: Ahmed H. Bayoumy                                                           #
#  email: ahmed.bayoumy@mail.mcgill.ca                                                #
#                                                                                     #
#  This program is free software: you can redistribute it and/or modify it under the  #
#  terms of the GNU General Public License as published by the Free Software          #
#  Foundation, either version 3 of the License, or (at your option) any later         #
#  version.                                                                           #
#                                                                                     #
#  This program is distributed in the hope that it will be useful, but WITHOUT ANY    #
#  WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A    #
#  PARTICULAR PURPOSE.  See the GNU General Public License for more details.          #
#                                                                                     #
#  You should have received a copy of the GNU General Public License along            #
#  with this program. If not, see <http://www.gnu.org/licenses/>.                     #
#                                                                                     #
#  You can find information on simple_mads at                                         #
#  https://github.com/Ahmed-Bayoumy/DMDO                                              #
# ------------------------------------------------------------------------------------#
"""Detector-triggered SAPC (pc_spike_rule "detector"): SAPC's doubling test (q_max at least doubled from
q_{k-1} >= 2 ai_q_ref) AND the detector's agreement (p_spike >= confirm_prob) put the penalty controller in light
mode; the detector can only veto a doubling. The doubling rule (SAPC) is unchanged and logs no p_spike."""
import numpy as np
import pytest

from DMDO.coordination.admm import ADMM

Q_REF = 1e-5


def _coord(rule):
  c = ADMM.__new__(ADMM)
  c.beta, c.gamma = 1.03, 0.75
  c.q = np.array([1.0])
  c.pc_window, c.pc_beta_min, c.pc_beta_max, c.pc_gamma_min, c.pc_gamma_max = 10, 0.95, 1.10, 0.5, 0.95
  c.ai_q_ref, c.pc_spike_rule, c.pc_spike_rise = Q_REF, rule, float(np.log10(2.0))
  c.confirm_rise, c.confirm_prob = 0.15, 0.5
  c.objective_history, c._sp_hit_limit = [], {}
  return c


def _step(c, it, q, p_spike=0.0):
  c.max_inconsistency = lambda: q
  c.spike_prob = p_spike
  c._penalty_control(it)
  return c._pc_state


def _two_steps(rule, q_prev, q_now, p_spike):
  c = _coord(rule)
  _step(c, 1, q_prev)
  return _step(c, 2, q_now, p_spike)


def test_detector_confirmed_spike_is_light():
  s = _two_steps("detector", 1e-2, 3e-2, 0.7)  # rise 0.48 decades, p_spike 0.7
  assert s["mode"] == "light"
  assert s["beta"] == pytest.approx(0.99)
  assert s["gamma"] == pytest.approx(0.80)
  assert s["p_spike"] == pytest.approx(0.7)


def test_detector_rejects_low_probability():
  s = _two_steps("detector", 1e-2, 3e-2, 0.3)
  assert s["mode"] != "light"


def test_detector_needs_the_doubling():
  # x1.6 (0.2 decades) is below the doubling: no spike under either rule, whatever the detector says
  assert _two_steps("detector", 1e-2, 1.6e-2, 0.9)["mode"] != "light"
  assert _two_steps("doubling", 1e-2, 1.6e-2, 0.9)["mode"] != "light"
  # exactly x2 is a spike for both (rise >= log10 2)
  assert _two_steps("detector", 1e-2, 2e-2, 0.9)["mode"] == "light"
  assert _two_steps("doubling", 1e-2, 2e-2, 0.0)["mode"] == "light"


def test_detector_only_vetoes_doubling_spikes():
  # same steps as SAPC when the detector agrees; never light where SAPC is not
  for q_prev, q_now in [(1e-2, 3e-2), (1e-2, 1.9e-2), (1.5e-5, 1e-4), (1e-3, 5e-4)]:
    det = _two_steps("detector", q_prev, q_now, 0.8)
    dbl = _two_steps("doubling", q_prev, q_now, 0.8)
    assert det["mode"] == dbl["mode"]
    assert det["beta"] == pytest.approx(dbl["beta"]) and det["gamma"] == pytest.approx(dbl["gamma"])


def test_detector_respects_noise_floor():
  # q_{k-1} = 1.5e-5 < 2 ai_q_ref: no spike even with a large rise and high p_spike
  assert _two_steps("detector", 1.5e-5, 1e-4, 0.9)["mode"] != "light"


def test_doubling_rule_unchanged_and_logs_no_p_spike():
  s = _two_steps("doubling", 1e-2, 3e-2, 0.0)
  assert s["mode"] == "light"
  assert "p_spike" not in s
