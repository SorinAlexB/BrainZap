import numpy as np
import pytest
from scipy.stats import binom

from multi_agent import (DOCUMENTS, HandoffLoopError, Agent, billing_route, chain_success, count_tokens,
                         debate, majority_accuracy_exact, majority_accuracy_sim, make_pingpong_agents,
                         make_support_agents, orchestrate, run_handoffs, simulate_votes, single_agent)
from multi_agent_solutions import (agents_needed, chain_with_retries, exact_vote_accuracy, handoff_summary,
                                   log_odds_weights, step_success_with_retries)

TASK = "Compare the population of Avalon, Brightwater, Cobalt Bay and Dunmore."


def test_count_tokens():
    assert count_tokens("") == 0
    assert count_tokens("Hello, world.") == 4


def test_orchestrator_matches_single_agent_and_costs_more():
    final, usage, answers = orchestrate(TASK, DOCUMENTS)
    final1, usage1 = single_agent(TASK, DOCUMENTS)
    assert final == final1
    assert answers[-1] == "Dunmore: unknown"
    assert usage.calls == 1 + 4 + 1 and usage.total > usage1.total
    assert usage.max_call_tokens < usage1.max_call_tokens


def test_parallel_and_sequential_give_same_result():
    assert orchestrate(TASK, DOCUMENTS, parallel=True)[0] == orchestrate(TASK, DOCUMENTS, parallel=False)[0]


def test_ranking_is_sorted():
    final = orchestrate(TASK, DOCUMENTS)[0]
    assert final.index("Avalon") < final.index("Brightwater") < final.index("Cobalt Bay")


@pytest.mark.parametrize("n", [1, 3, 5, 9, 21, 51])
@pytest.mark.parametrize("p", [0.3, 0.5, 0.7, 0.95])
def test_majority_formula_matches_scipy(n, p):
    assert majority_accuracy_exact(n, p) == pytest.approx(binom.sf(n // 2, n, p), abs=1e-12)


def test_chain_success():
    assert chain_success(0.95, 10) == pytest.approx(0.5987369392, abs=1e-9)
    assert chain_success(0.5, 0) == 1.0


def test_simulation_properties():
    c0 = simulate_votes(5, 0.7, 0.0, 40_000, seed=1)
    assert c0.shape == (40_000, 5) and c0.dtype == bool
    assert abs(c0.mean() - 0.7) < 0.01
    assert abs(majority_accuracy_sim(c0) - majority_accuracy_exact(5, 0.7)) < 0.01
    c1 = simulate_votes(5, 0.7, 1.0, 1000, seed=1)
    assert (c1 == c1[:, :1]).all()                     # rho = 1: all agents identical
    assert majority_accuracy_sim(c1) == pytest.approx(c1[:, 0].mean())


def test_correlation_monotonically_hurts_majority():
    accs = [majority_accuracy_sim(simulate_votes(5, 0.7, r, 40_000, seed=2)) for r in [0, 0.3, 0.6, 1]]
    assert accs == sorted(accs, reverse=True)


def test_debate_preserves_majority_and_converges():
    c = simulate_votes(5, 0.7, 0.0, 10_000, seed=0)
    history, final = debate(c, rounds=30, conform=0.5, seed=3)
    assert majority_accuracy_sim(final) == majority_accuracy_sim(c)
    assert history[0] == pytest.approx(c.mean())
    assert history[-1] == pytest.approx(majority_accuracy_sim(c), abs=1e-3)


def test_handoffs_route_and_keep_history():
    agents = make_support_agents()
    ans, visited, msgs = run_handoffs(agents, "triage", "Refund for order 99 please")
    assert visited == ["triage", "billing"] and ans == "Refund started for order 99."
    assert msgs[0]["content"] == "Refund for order 99 please"


def test_handoff_loop_is_capped():
    with pytest.raises(HandoffLoopError):
        run_handoffs(make_pingpong_agents(), "billing", "refund after crash", max_handoffs=3)


def test_handoff_must_be_declared():
    rogue = {"a": Agent("a", lambda m: ("handoff", "b")), "b": Agent("b", lambda m: ("answer", "x"))}
    with pytest.raises(ValueError):
        run_handoffs(rogue, "a", "hi")


# ---------------------------------------------------------- solutions

def test_agents_needed():
    n = agents_needed(0.6, 0.9)
    assert n % 2 == 1 and majority_accuracy_exact(n, 0.6) >= 0.9 > majority_accuracy_exact(n - 2, 0.6)
    assert agents_needed(0.9, 0.9) == 1
    with pytest.raises(ValueError):
        agents_needed(0.5, 0.9)


def test_retries_formula_against_simulation():
    p, c, r = 0.9, 0.8, 2
    assert step_success_with_retries(p, c, 0) == p
    assert step_success_with_retries(p, 0.0, 5) == pytest.approx(p)
    rng = np.random.default_rng(0)
    trials, ok = 100_000, 0
    for _ in range(trials):
        for _attempt in range(r + 1):
            if rng.random() < p:
                ok += 1
                break
            if rng.random() >= c:
                break
    assert abs(ok / trials - step_success_with_retries(p, c, r)) < 0.005
    assert chain_with_retries(p, c, r, 10) > chain_success(p, 10)


def test_handoff_summary_keeps_order_number():
    msgs = [{"role": "user", "content": "I paid twice for order 4321"},
            {"role": "assistant", "content": "Sorry to hear that."},
            {"role": "user", "content": "Can I get a refund?"}]
    summary = handoff_summary(msgs)
    assert len(summary) == 1 and "order 4321" in summary[0]["content"]
    assert billing_route(summary) == ("answer", "Refund started for order 4321.")
    assert handoff_summary([{"role": "user", "content": "hi"}])[0]["content"] == "hi"


def test_weighted_votes():
    a = [0.9, 0.6, 0.6, 0.6, 0.6]
    assert exact_vote_accuracy(a, [1] * 5) == pytest.approx(0.78624)
    assert exact_vote_accuracy(a, log_odds_weights(a)) == pytest.approx(0.9)
    b = [0.85, 0.75, 0.7, 0.65, 0.6]
    assert exact_vote_accuracy(b, log_odds_weights(b)) > max(exact_vote_accuracy(b, [1] * 5), max(b))
    assert exact_vote_accuracy([0.7] * 5, [1] * 5) == pytest.approx(majority_accuracy_exact(5, 0.7))
