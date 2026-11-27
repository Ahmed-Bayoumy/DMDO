"""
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
# """
# Progressive-barrier choice of the rollback design (RollbackGuard, rollback_rule "barrier").

from DMDO.workflow.ai_hooks import RollbackGuard as RG

TOL = 1e-3  # inc_stop
F_TOL = 1e-3


def e(it, obj, q, hmax=0.0):
    return {"iter": it, "obj": obj, "q": q, "hmax": hmax}


def test_violation_combines_consistency_and_local_constraints():
    assert RG.violation(e(0, 1.0, 5e-4), TOL) == 0.0           # consistent and locally feasible
    assert RG.violation(e(0, 1.0, 5e-4, 0.2), TOL) == 0.2      # locally violated
    assert RG.violation(e(0, 1.0, 0.05, 0.01), TOL) == 0.05    # inconsistent


def test_barrier_is_the_best_violation_so_far():
    hist = [e(1, 10.0, 0.5), e(2, 12.0, 0.02), e(3, 13.0, 0.08), e(4, 30.0, 0.9)]  # last = current
    assert RG.barrier(hist, TOL) == 0.02
    hist[-1] = e(4, 30.0, 0.007)  # the current design is a new best violation: the barrier tightens to it
    assert RG.barrier(hist, TOL) == 0.007
    hist = [e(1, 10.0, 5e-4), e(2, 11.0, 4e-4), e(3, 30.0, 0.9)]
    assert RG.barrier(hist, TOL) == 0.9  # the only infeasible design so far sets it; the feasible ones are inside
    assert RG.barrier_choice(hist, TOL, F_TOL)["iter"] == 1  # and beat it on the objective


def test_design_above_the_barrier_is_excluded_even_with_a_lower_objective():
    # The early design (objective 5, q 0.5) is more violated than the best so far (0.01): never a restart point.
    hist = [e(1, 5.0, 0.5), e(2, 9.0, 0.01), e(3, 9.5, 0.05), e(4, 20.0, 0.4)]
    assert RG.barrier_choice(hist, TOL, F_TOL)["iter"] == 2


def test_inside_the_barrier_the_lower_objective_wins_over_feasibility():
    # Infeasible design at the barrier (h 0.01) with a lower objective beats a feasible one.
    hist = [e(1, 8.0, 0.01), e(2, 9.0, 5e-4), e(3, 20.0, 0.4)]
    assert RG.barrier_choice(hist, TOL, F_TOL)["iter"] == 1


def test_same_objective_the_lower_violation_wins():
    hist = [e(1, 9.0, 0.01), e(2, 9.0 * (1 + 1e-4), 5e-4), e(3, 20.0, 0.4)]
    assert RG.barrier_choice(hist, TOL, F_TOL)["iter"] == 2  # same objective within f_tol, feasible


def test_two_feasible_designs_compare_on_the_objective_only():
    hist = [e(1, 9.0, 9e-4), e(2, 8.0, 1e-4), e(3, 7.9, 8e-4), e(4, 20.0, 0.4)]
    assert RG.barrier_choice(hist, TOL, F_TOL)["iter"] == 3  # lowest objective, its larger q_max does not matter
    hist = [e(1, 8.0, 9e-4), e(2, 8.0, 1e-4), e(3, 20.0, 0.4)]
    assert RG.barrier_choice(hist, TOL, F_TOL)["iter"] == 2  # tie: the later one, not the less consistent rule


def test_rollback_happens_when_the_current_design_leaves_the_barrier():
    hist = [e(1, 9.0, 0.01), e(2, 9.5, 0.02), e(3, 8.0, 0.4)]  # spike: lower objective, far more violated
    best = RG.barrier_choice(hist, TOL, F_TOL)
    assert RG.barrier_improves(best, hist, TOL, F_TOL)
    # A new best violation tightens the barrier to the current design: no earlier design is inside, keep it.
    hist = [e(1, 9.0, 0.01), e(2, 9.5, 0.02), e(3, 9.4, 0.005)]
    assert RG.barrier_choice(hist, TOL, F_TOL) is None
    # Inside the barrier but beaten on the objective by an earlier design at the same violation: roll back.
    hist = [e(1, 9.0, 0.01), e(2, 9.5, 0.02), e(3, 9.6, 0.01)]
    best = RG.barrier_choice(hist, TOL, F_TOL)
    assert best["iter"] == 1 and RG.barrier_improves(best, hist, TOL, F_TOL)
