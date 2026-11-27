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
"""G_sw: the penalty controller's beta/gamma reach the system-wide function weights only when
``pc_system_functions`` is on; otherwise (frozen G) w_sw uses the configured beta/gamma."""
from types import SimpleNamespace

import numpy as np
import pytest

import DMDO.coordination.admm as admm_mod
from DMDO.coordination.admm import ADMM, w_scheme
from DMDO.coordination.system_functions import SystemFunction

BETA, GAMMA = 1.03, 0.75          # configured (static) values
BETA_EFF, GAMMA_EFF = 1.10, 0.05  # controller values


def _mv(values, sps):
  return [SimpleNamespace(value=v, sp_index=s) for v, s in zip(values, sps)]


class _NoPolicy:
  def multiplier_scales(self, coord, iteration):
    return 1.0, 1.0, False


def _coord(pc_system_functions, q_old_value):
  # h = x - 0.5 with x: 0.5 + q_old_value -> 1.0, so q_sw = 0.5 and q_sw_old = q_old_value.
  old, new = _mv([0.5 + q_old_value], [1]), _mv([1.0], [1])
  h = SystemFunction("h", "eq", lambda x: x[0] - 0.5, inputs=[1])
  h.bind(new)
  c = ADMM.__new__(ADMM)
  c.system_functions, c.master_vars, c.master_vars_old = [h], new, old
  c.beta, c.gamma, c.w_init = BETA, GAMMA, 3.0
  c.q, c.qold = np.array([0.1]), np.array([0.1])
  c.v, c.w = [0.0], [2.0]
  c.M_update_scheme = w_scheme.NORMAL
  c.penalty_control = True
  c.pc_system_functions = pc_system_functions
  # Isolate update_multipliers from the controller state machine and the pair bookkeeping.
  c._penalty_control = lambda it: (BETA_EFF, GAMMA_EFF)
  c.calc_inconsistency_old = lambda: None
  c.batch_q_old = lambda q: list(q)
  c.batch_q = lambda q: list(q)
  c.unbatch_q = lambda q: np.array(q, dtype=float)
  return c


@pytest.fixture(autouse=True)
def _stub_policy(monkeypatch):
  monkeypatch.setattr(admm_mod, "policy_for", lambda coord: _NoPolicy())


def test_flag_on_w_sw_follows_controller_beta():
  # |q| = 0.5 > gamma_eff * 0.5 = 0.025 -> stalled under the controller's gamma -> w_sw *= beta_eff
  c = _coord(True, 0.5)
  c.update_multipliers(5)
  assert c.w_sw[0] == pytest.approx(3.0 * BETA_EFF)
  assert c.v_sw[0] == pytest.approx(2.0 * 9.0 * 0.5)
  assert c.w[0] == pytest.approx(2.0 * BETA_EFF)  # pair weight: controller beta (unchanged behaviour)


def test_flag_off_w_sw_uses_fixed_beta():
  c = _coord(False, 0.5)
  c.update_multipliers(5)
  assert c.w_sw[0] == pytest.approx(3.0 * BETA)
  assert c.w[0] == pytest.approx(2.0 * BETA_EFF)


def test_flag_on_stall_test_uses_controller_gamma():
  # q_sw = 0.5, q_sw_old = 0.7: fixed gamma 0.75 * 0.7 = 0.525 > 0.5 -> no increase;
  # controller gamma_eff 0.05 * 0.7 = 0.035 < 0.5 -> stalled -> increase.
  on, off = _coord(True, 0.7), _coord(False, 0.7)
  on.update_multipliers(5)
  off.update_multipliers(5)
  assert on.w_sw[0] == pytest.approx(3.0 * BETA_EFF)
  assert off.w_sw[0] == pytest.approx(3.0)


def test_default_is_off():
  c = ADMM.__new__(ADMM)
  assert not getattr(c, "pc_system_functions", False)
  # Constructor default
  import inspect
  assert "self.pc_system_functions = False" in inspect.getsource(ADMM.__init__)
