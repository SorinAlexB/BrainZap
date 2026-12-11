import math

import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer

from context_memory import (BUDGET_UPDATE, FACTS, QUESTIONS, ArtifactStore, ContextBudget,
                            ExtractiveSummarizer, FakeMemoryReader, MemoryItem, MemoryStore,
                            RollingSummaryMemory, Scratchpad, Turn, content_words, context_for, count_tokens,
                            evaluate_strategy, fact_slot, make_conversation, message_tokens,
                            messages_tokens, offload, order_for_attention, rate_importance,
                            sentences, sliding_window, tfidf_vectors, build_messages, SYSTEM_PROMPT)
from context_memory_solutions import (compact_transcript, decay_for_half_life, fixed_tokens,
                                      half_life, latest_per_slot, pinned_window)

TURNS = make_conversation()


def test_count_tokens_rule_of_thumb():
    assert count_tokens("") == 0 and count_tokens("abcd") == 1 and count_tokens("abcde") == 2
    assert message_tokens({"role": "user", "content": "abcd"}) == 5
    assert messages_tokens([{"role": "user", "content": "abcd"}] * 3) == 15


def test_budget_arithmetic():
    b = ContextBudget(window=8000, reserve_output=1000, fixed=1500)
    assert b.available == 5500
    history, retrieved = b.split(0.30)
    assert (history, retrieved) == (3850, 1650) and history + retrieved == b.available
    assert b.split(0)[1] == 0 and b.split(1)[0] == 0
    with pytest.raises(ValueError):
        ContextBudget(1000, 600, 500).available
    with pytest.raises(ValueError):
        b.split(1.5)


def test_sliding_window_keeps_newest_suffix_within_budget():
    kept = sliding_window(TURNS, 100)
    assert sum(t.tokens for t in kept) <= 100
    assert kept == TURNS[len(TURNS) - len(kept):]
    # adding one more older turn would break the budget
    older = TURNS[len(TURNS) - len(kept) - 1]
    assert sum(t.tokens for t in kept) + older.tokens > 100
    assert sliding_window(TURNS, 0) == [] and sliding_window([], 100) == []
    assert sliding_window(TURNS, 10 ** 6) == TURNS


def test_fifo_loses_the_early_facts():
    kept = sliding_window(TURNS, 300)
    assert all(f not in [t.text for t in kept] for f in FACTS)


def test_order_for_attention():
    assert order_for_attention(list("abcde")) == list("acedb")
    assert order_for_attention([]) == [] and order_for_attention(["a"]) == ["a"]
    out = order_for_attention(list(range(7)))
    assert out[0] == 0 and out[-1] == 1 and sorted(out) == list(range(7))


def test_fact_slot_and_summarizer_keep_newest_value():
    assert fact_slot("My budget is 500 dollars.") == "budget"
    assert fact_slot("Actually, my budget is now 300 dollars.") == "budget"
    assert fact_slot("I am allergic to peanuts.") == "i am allergic to peanuts."
    s = ExtractiveSummarizer(max_tokens=200)
    out = s.summarize("", TURNS)
    assert "300 dollars" in out and "500 dollars" not in out and "peanuts" in out
    assert "Lisbon" not in out                   # not a pattern this summarizer recognises
    assert out.count("budget") == 1 and "weather" not in out


def test_summarizer_budget_drops_oldest_first():
    out = ExtractiveSummarizer(max_tokens=30).summarize("", TURNS)
    assert count_tokens(out) <= 30
    assert "300 dollars" in out and "peanuts" not in out
    assert ExtractiveSummarizer(max_tokens=1).summarize("", TURNS) == ""


def test_summary_is_incremental():
    s = ExtractiveSummarizer(max_tokens=200)
    first = s.summarize("", TURNS[:10])
    both = s.summarize(first, TURNS[10:])
    assert both == ExtractiveSummarizer(max_tokens=200).summarize("", TURNS)


def test_rolling_memory_respects_budget_and_calls_summarizer_rarely():
    summarizer = ExtractiveSummarizer(100)
    mem = RollingSummaryMemory(summarizer, recent_tokens=200)
    for t in TURNS:
        mem.add(t)
        assert sum(x.tokens for x in mem.recent) <= 200 or len(mem.recent) == 1
    assert mem.recent == TURNS[len(TURNS) - len(mem.recent):]
    assert 0 < summarizer.calls < len(TURNS) / 2
    assert "300 dollars" in mem.summary


def test_tfidf_matches_scikit_learn():
    texts = ["the cat sat on the mat", "the dog barked", "cats and dogs", "a mat for the cat"]
    query = "cat on a mat"
    docs, q = tfidf_vectors(texts, query)
    vec = TfidfVectorizer()
    m = vec.fit_transform(texts)
    expected = (m @ vec.transform([query]).T).toarray().ravel()
    assert np.allclose(docs @ q, expected, atol=1e-12)
    assert np.allclose(np.linalg.norm(docs, axis=1), 1.0)
    assert np.allclose(tfidf_vectors(texts, "zebra")[1], 0)         # unknown words give a zero vector


def test_memory_search_components():
    store = MemoryStore(decay=0.9)
    store.add("budget is 500", step=0, importance=0.5)
    store.add("budget is 300", step=10, importance=0.5)
    store.add("lunch was fine", step=10, importance=0.5)
    hits = store.search("budget", k=3, now=10, w_rel=1, w_rec=0, w_imp=0)
    assert [h[0].text for h in hits][:2] == ["budget is 500", "budget is 300"] or \
           {h[0].text for h in hits[:2]} == {"budget is 500", "budget is 300"}
    # with recency on, the newer budget fact wins the tie on relevance
    assert store.search("budget", 1, now=10, w_rel=1, w_rec=1, w_imp=0)[0][0].text == "budget is 300"
    assert store.search("x", 3, now=0) != [] and MemoryStore().search("x", 3, now=0) == []


def test_memory_scores_are_in_range_and_sorted():
    store = MemoryStore()
    for t in TURNS:
        if t.role == "user":
            store.add(t.text, t.index)
    hits = store.search("What is my budget?", 10, now=len(TURNS))
    scores = [s for _, s in hits]
    assert scores == sorted(scores, reverse=True) and all(0 <= s <= 3 for s in scores)
    assert hits[0][0].text == BUDGET_UPDATE


def test_importance_rule():
    assert rate_importance("My budget is 500 dollars.") == 0.9
    assert rate_importance("The bus was late.") == 0.2


def test_offload_round_trip():
    store = ArtifactStore()
    assert offload("short", store) == "short" and not store.blobs
    big = "0123456789" * 100
    shown = offload(big, store, max_chars=300, preview_chars=20)
    assert shown.startswith("01234567890123456789 ...[1000 characters stored as art_1;")
    assert store.read("art_1", 10, 5) == "01234" and store.read("art_1", 995, 50) == "56789"
    assert store.read("nope").startswith("Error")


def test_strategies_fit_their_budget():
    for strategy in ("last_n", "summary", "retrieval", "hybrid"):
        for q, _ in QUESTIONS:
            msgs = context_for(strategy, TURNS, q, history_tokens=300)
            body = [m for m in msgs[1:-1]]
            assert messages_tokens(body) <= 300
            assert msgs[-1]["content"] == q and msgs[0]["role"] == "system"


def test_strategy_accuracies_on_the_chapter_conversation():
    acc = {s: evaluate_strategy(s, TURNS)[0] for s in ("last_n", "summary", "retrieval", "hybrid")}
    assert acc == {"last_n": 0.0, "summary": 0.8, "retrieval": 1.0, "hybrid": 1.0}
    assert evaluate_strategy("last_n", TURNS, history_tokens=1000)[0] == 1.0      # everything fits


def test_reader_prefers_newest_on_ties_and_ignores_assistant_text():
    msgs = [{"role": "user", "content": "My budget is 500 dollars."},
            {"role": "assistant", "content": "Your budget is 999 dollars."},
            {"role": "user", "content": "Actually, my budget is now 300 dollars."},
            {"role": "user", "content": "What is my budget?"}]
    assert FakeMemoryReader()(msgs) == "Actually, my budget is now 300 dollars."
    assert FakeMemoryReader()(msgs[-1:]) == "I do not know."


def test_text_helpers():
    assert sentences("One. Two! Three?") == ["One.", "Two!", "Three?"]
    assert content_words("What is my sister's name?") == {"sister", "name"}


def test_conversation_shape():
    assert len(TURNS) == 80 and [t.index for t in TURNS] == list(range(80))
    assert [t.text for t in TURNS[0:10:2]] == FACTS and TURNS[40].text == BUDGET_UPDATE
    assert make_conversation(seed=1) != make_conversation(seed=2) and make_conversation(seed=1) == make_conversation(seed=1)


# ---- exercise solutions ----------------------------------------------------------------------

def test_ex1_fixed_tokens():
    spec = {"name": "t", "description": "x" * 100}
    n = fixed_tokens("x" * 80, [spec] * 3)
    assert n == 20 + 3 * count_tokens('{"name": "t", "description": "' + "x" * 100 + '"}')
    b = ContextBudget(4096, 500, 200 + 12 * 150)
    assert b.available == 1596


def test_ex2_pinned_window():
    kept = pinned_window(TURNS, 300, pinned=2)
    assert kept[:2] == TURNS[:2] and kept[2:] == TURNS[len(TURNS) - len(kept) + 2:]
    assert sum(t.tokens for t in kept) <= 300
    assert pinned_window(TURNS[:6], 10 ** 6, 2) == TURNS[:6]
    with pytest.raises(ValueError):
        pinned_window(TURNS, 5, pinned=2)


def test_ex3_latest_per_slot():
    items = [MemoryItem("My budget is 500 dollars.", 0, .9), MemoryItem("The bus was late.", 3, .2),
             MemoryItem("Actually, my budget is now 300 dollars.", 5, .9), MemoryItem("My budget is 100.", 2, .9)]
    out = latest_per_slot(items)
    assert [i.text for i in out] == ["The bus was late.", "Actually, my budget is now 300 dollars."]


def test_ex4_half_life():
    assert half_life(0.5) == pytest.approx(1.0)
    assert half_life(0.99) == pytest.approx(68.97, abs=0.01)
    for turns in (1, 10, 50, 138.3):
        assert half_life(decay_for_half_life(turns)) == pytest.approx(turns)
    d = decay_for_half_life(50)
    assert d == pytest.approx(0.98623, abs=1e-5) and d ** 200 == pytest.approx(1 / 16)
    with pytest.raises(ValueError):
        half_life(1.0)


def test_ex5_compact_transcript():
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}]
    for i in range(5):
        msgs.append({"role": "assistant", "content": f"Thought: step {i}\nAction: x\nAction Input: {{}}"})
        msgs.append({"role": "user", "content": "Observation: " + chr(97 + i) * 400})
    store = ArtifactStore()
    out = compact_transcript(msgs, keep_last=2, store=store)
    assert len(out) == len(msgs) and out[:2] == msgs[:2]
    assert out[-1] == msgs[-1] and out[-3] == msgs[-3]                  # last two observations untouched
    assert out[3]["content"] == "Observation: [400 characters stored as art_1]"
    assert store.read("art_1", 0, 1000) == "a" * 400 and len(store.blobs) == 3
    assert messages_tokens(out) < messages_tokens(msgs) - 3 * 90
    assert compact_transcript(msgs, 10, ArtifactStore()) == msgs


def test_scratchpad_overwrites_and_renders():
    pad = Scratchpad(max_tokens=100)
    assert pad.render() == ""
    pad.write("a", "1")
    pad.write("b", "2")
    pad.write("a", "3")
    assert pad.render() == "Notes so far:\n- b: 2\n- a: 3"


def test_scratchpad_evicts_oldest_within_budget():
    pad = Scratchpad(max_tokens=15)
    assert pad.write("first", "x" * 20) == []
    evicted = pad.write("second", "y" * 20)
    assert evicted == ["first"] and list(pad.notes) == ["second"]
    assert pad.write("third", "z" * 200) == ["second"]       # a single oversized note is kept, not dropped
    assert list(pad.notes) == ["third"]


def test_scratchpad_survives_history_trimming():
    pad = Scratchpad()
    pad.write("budget", "300 dollars")
    msgs = build_messages(SYSTEM_PROMPT, pad.render(), [], sliding_window(TURNS, 50), "What is my budget?")
    assert "budget: 300 dollars" in msgs[0]["content"]
    assert FakeMemoryReader()(msgs) == "budget: 300 dollars"


# ---- conflicting memories

def test_newest_wins_keeps_the_later_fact():
    from memory_conflicts import Fact, store_newest_wins
    facts = [Fact("city", "Paris", 3, "lives in Paris"), Fact("city", "Lyon", 30, "moved to Lyon"), Fact("pet", "a cat", 5, "has a cat")]
    kept = {f.slot: f.value for f in store_newest_wins(facts)}
    assert kept == {"city": "Lyon", "pet": "a cat"}


def test_temporary_statement_fools_newest_wins_but_not_dated_storage():
    from memory_conflicts import Fact, read, store_keep_both, store_newest_wins
    facts = [Fact("city", "Paris", 3, "moved to Paris"), Fact("city", "Lyon", 30, "is visiting Lyon for a week", temporary=True)]
    assert read(store_newest_wins(facts), "city", "current", dated=True) == "Lyon"
    assert read(store_keep_both(facts), "city", "current", dated=True) == "Paris"


def test_dated_storage_answers_before_questions_and_newest_wins_cannot():
    from memory_conflicts import Fact, read, store_keep_both, store_newest_wins
    facts = [Fact("city", "Paris", 3, "moved to Paris"), Fact("city", "Lyon", 30, "moved to Lyon")]
    assert read(store_keep_both(facts), "city", "before", dated=True) == "Paris"
    assert read(store_newest_wins(facts), "city", "before", dated=True) is None


def test_probe_set_is_reproducible_and_strategy_ordering():
    from memory_conflicts import evaluate, make_probe_set
    people, qs = make_probe_set(40, seed=3)
    assert make_probe_set(40, seed=3)[1] == qs
    none, newest = evaluate("no conflict handling", people, qs), evaluate("newest wins", people, qs)
    both, ask = evaluate("keep both with dates", people, qs), evaluate("ask the user", people, qs)
    assert none["current"] < newest["current"] < both["current"] == ask["current"] == 1.0
    assert newest["before"] == 0.0 and both["before"] == 1.0
    assert ask["asked_per_100"] > 0 and both["asked_per_100"] == 0
