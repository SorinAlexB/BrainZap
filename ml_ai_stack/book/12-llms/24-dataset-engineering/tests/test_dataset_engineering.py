import math
import random

import numpy as np
import pytest
import torch

from annotation_flywheel import (accuracy_against, lineage_gaps, logs_to_data, majority_vote, make_logs, pairwise_kappa,
                                 simulate_labels)
from finetune_data_cleaning import make_mixed_texts, passes_filter, quality_signals, select_top, strip_markup
from data_inspection import (error_rate_by, find_problems, length_histogram, make_raw_set, special_token_leaks)
from data_scaling import (fine_tune, fit_power_law, predict_power_law, response_loss, samples_for_target, task_mix)
from data_synthesis import (FakeJudge, Spec, ToyTeacher, add_constraint, agreement_with_execution, backtranslate, deepen,
                            evolve, counterfactual_swap, instruction_task, max_rouge_to_pool, pool_diversity,
                            pronoun_share, self_instruct, skewed_sentences)
from minhash_lsh import (MinHasher, dedup, estimate_jaccard, intra_document_repeat, jaccard, lsh_candidates,
                         lsh_match_probability, lsh_threshold, make_corpus, shingles, stable_hash)
from model_collapse import CharNgram, distinct_ngrams, gaussian_generations, ngram_entropy, ngram_generations
from sft import TASKS, make_dataset

torch.set_num_threads(1)


# ---- step 2: inspect
def test_every_planted_problem_is_found_exactly():
    rows, planted = make_raw_set()
    found = find_problems(rows)
    for kind in planted:
        assert found[kind] == planted[kind] and len(planted[kind]) > 0


def test_bad_annotator_is_visible_in_error_rate_and_histogram_counts_all():
    rows, planted = make_raw_set()
    rates = error_rate_by(rows, "annotator", find_problems(rows)["wrong"])
    assert rates["ann_c"] > 0.3 and rates["ann_a"] == 0.0
    h = length_histogram([1, 2, 5, 9, 10, 40], [0, 5, 10])
    assert h == [2, 2, 2] and sum(h) == 6
    assert special_token_leaks([{"id": 1, "prompt": "x", "response": "ok <|endoftext|>"}]) == {1}


# ---- step 3: dedup
def test_minhash_estimate_is_within_binomial_noise():
    docs, planted = make_corpus()
    h = MinHasher(128)
    sets = {i: shingles(t) for i, t in docs.items()}
    sigs = {i: h.signature(s) for i, s in sets.items()}
    z = []
    for a, b in planted:
        j = jaccard(sets[a], sets[b])
        sd = math.sqrt(j * (1 - j) / 128)
        z.append((estimate_jaccard(sigs[a], sigs[b]) - j) / sd)
    assert np.mean(z) == pytest.approx(0, abs=0.7) and max(abs(v) for v in z) < 3.5      # unbiased, spread close to binomial
    assert estimate_jaccard(sigs[0], sigs[0]) == 1.0 and stable_hash("a") == stable_hash("a")


def test_lsh_s_curve_and_planted_pairs_found():
    assert lsh_match_probability(0.0, 32, 4) == 0 and lsh_match_probability(1.0, 32, 4) == 1
    assert lsh_match_probability(0.8, 32, 4) > lsh_match_probability(0.5, 32, 4) > lsh_match_probability(0.3, 32, 4)
    assert lsh_threshold(32, 4) == pytest.approx(0.4204, abs=1e-3)
    docs, planted = make_corpus()
    h = MinHasher(128)
    sigs = {i: h.signature(shingles(t)) for i, t in docs.items()}
    cands = lsh_candidates(sigs, 32, 4)
    assert planted <= cands and len(cands - planted) <= 2


def test_dedup_removes_exactly_the_planted_copies():
    docs, planted = make_corpus()
    kept, removed = dedup(docs)
    assert {(a, b) for a, b, _ in removed} == planted and len(kept) == len(docs) - len(planted)
    assert intra_document_repeat("a b c a b c a b c") > 0.5 and intra_document_repeat("a b c d e f") == 0.0


# ---- step 4: clean and filter
def test_strip_markup_and_filter_separate_good_from_junk():
    assert strip_markup("<p>Hi &amp; bye</p> [docs](http://x.y) **bold**") == "Hi & bye docs bold"
    texts = make_mixed_texts()
    cleaned = [(strip_markup(t), g) for t, g in texts]
    kept = [(t, g) for t, g in cleaned if passes_filter(t)]
    assert all(g for _, g in kept) and sum(g for _, g in kept) == sum(g for _, g in cleaned)
    assert quality_signals("buy buy buy buy buy buy")["top_word_share"] == 1.0
    assert select_top(["a", "b", "c"], [0.1, 0.9, 0.5], 0.67) == ["b", "c"]


# ---- step 5: synthesise
def test_counterfactual_swap_is_an_involution_and_balances_pronouns():
    s = "The doctor said that he would bring his notes."
    assert counterfactual_swap(s) == "The doctor said that she would bring her notes."
    assert counterfactual_swap(counterfactual_swap(s)) == s
    ss = skewed_sentences()
    assert pronoun_share(ss, "doctor") > 0.8
    bal = ss + [counterfactual_swap(x) for x in ss]
    assert pronoun_share(bal, "doctor") == pytest.approx(0.5, abs=1e-9)


def test_self_instruct_filter_keeps_pool_diverse():
    seeds = ["Please reverse the string I give you.", "Sort alphabetically the text below.", "Uppercase this word.",
             "Return the initial character of the following letters."]
    pool, st = self_instruct(seeds, 120, ToyTeacher(seed=1), threshold=0.7)
    raw, _ = self_instruct(seeds, 120, ToyTeacher(seed=1), use_filter=False)
    assert st["rejected"] > 0 and len(pool) < len(raw)
    assert pool_diversity(pool) > pool_diversity(raw) + 0.2
    for i, p in enumerate(pool[len(seeds):], start=len(seeds)):
        assert max_rouge_to_pool(p, pool[:i]) < 0.7
    assert instruction_task("Please flip around this word.") == "reverse"


def test_evol_operators_raise_complexity_and_answers_stay_executable():
    rng = random.Random(0)
    base = Spec(("reverse",), "abcd")
    chain = evolve(base, 4, rng)
    assert chain[-1].complexity() > base.complexity()
    assert Spec(("reverse", "upper"), "abcd", 2).answer() == "DC"
    assert deepen(base, rng).tasks[0] == "reverse" and len(deepen(base, rng).tasks) == 2
    assert 1 <= add_constraint(base, rng).limit < 4
    assert "keep only the first 2" in Spec(("sort",), "dcba", 2).render()


def test_backtranslation_best_of_k_beats_first_candidate():
    rng = random.Random(0)
    first_ok = best_ok = 0
    N = 300
    for ex in make_dataset(N, 5):
        best, score, first = backtranslate(ex.input, ex.output, rng)
        first_ok += TASKS[first](ex.input) == ex.output
        best_ok += TASKS[best](ex.input) == ex.output
        assert (score >= 10.0) == (TASKS[best](ex.input) == ex.output)           # zero noise: the score is an oracle
    assert best_ok > first_ok + 0.2 * N


# ---- step 6: verify
def test_judge_agrees_with_execution_but_imperfectly():
    truth = [True] * 140 + [False] * 60
    res = agreement_with_execution(truth, FakeJudge(seed=1))
    assert 0.4 < res["kappa"] < 0.95 and res["precision"] > 0.8
    noisier = agreement_with_execution(truth, FakeJudge(noise=0.5, seed=1))
    assert noisier["kappa"] < res["kappa"]


# ---- step 7: collapse
def test_gaussian_collapse_and_mixing_in_real_data():
    pure = gaussian_generations(runs=200)
    mixed = gaussian_generations(real_fraction=0.3, runs=200)
    assert pure["std"][10] < 0.6 * pure["std"][0] + 0.1 and pure["std"][10] < pure["std"][5] < pure["std"][0]
    assert mixed["std"][10] > pure["std"][10] + 0.25
    assert pure["collapsed"][10] > mixed["collapsed"][10] + 0.3


def test_ngram_generations_lose_rare_ngrams_and_real_data_slows_it():
    text = open(__import__("pathlib").Path(__file__).resolve().parents[2] / "01-language-modeling" / "data" / "tinyshakespeare.txt",
                encoding="utf-8").read()[:6000]
    pure = ngram_generations(text, gens=4)
    mixed = ngram_generations(text, gens=4, real_fraction=0.3)
    assert pure[-1]["distinct"] < pure[0]["distinct"] < len(text) and pure[-1]["entropy"] < pure[0]["entropy"]
    assert mixed[-1]["distinct"] > pure[-1]["distinct"]
    m = CharNgram(3).fit("abababab")
    assert set(m.sample(12, random.Random(0), start="ab")) <= {"a", "b"} and distinct_ngrams("aaaa") == 1
    assert ngram_entropy("abcabc") > 0


# ---- step 8: scaling
def test_power_law_fit_recovers_exponent_and_inverts():
    ns = [10, 20, 40, 80, 160]
    vals = [3.0 * n ** -0.5 for n in ns]
    a, b = fit_power_law(ns, vals)
    assert a == pytest.approx(3.0, rel=1e-6) and b == pytest.approx(0.5, rel=1e-6)
    assert predict_power_law(a, b, 400) == pytest.approx(0.15)
    assert samples_for_target(a, b, 0.15) == pytest.approx(400)


def test_task_mix_and_tiny_fine_tune_run():
    mix = task_mix(40, ["reverse", "upper"])
    assert len(mix) == 40 and {e.task for e in mix} == {"reverse", "upper"}
    m = fine_tune(mix[:20], steps=20)
    test = make_dataset(10, 9)
    assert math.isfinite(response_loss(m, test))
    m2 = fine_tune(mix[:20], steps=20)
    assert response_loss(m, test) == pytest.approx(response_loss(m2, test), rel=1e-5)   # deterministic


# ---- step 9: annotation and logs
def test_clear_guidelines_raise_agreement_and_majority_vote_beats_one_annotator():
    rng = random.Random(0)
    truth = [rng.randint(0, 1) for _ in range(400)]
    vague, _ = simulate_labels(truth, [0.95, 0.9, 0.7], 0.3)
    clear, _ = simulate_labels(truth, [0.95, 0.9, 0.7], 0.05)
    assert pairwise_kappa(clear)[(0, 1)] > pairwise_kappa(vague)[(0, 1)]
    assert accuracy_against(truth, majority_vote(clear)) > max(accuracy_against(truth, l) for l in clear[1:])
    assert majority_vote([[1, 0], [1, 1], [0, 0]]) == [1, 0]


def test_logs_become_sft_preference_and_review_sets_with_pii_masked():
    logs = make_logs()
    d = logs_to_data(logs)
    assert len(d["preference"]) == sum(1 for l in logs if l["edit"]) and len(d["review"]) > 0
    assert len(d["sft"]) + len(d["review"]) + len(d["skipped"]) == len(logs)
    assert not any("@" in p for p, _ in d["sft"] + d["review"] + d["skipped"])
    assert lineage_gaps([{"source": "x"}, {"source": "y", "license": "mit", "generator": "human", "date": "2025"}])["license"] == 1
