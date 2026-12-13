import math
import random

import pytest
import torch

from perplexity_uses import (GPT, CharTokenizer, GPTConfig, doc_nlls, doc_perplexity, gibberish, instruction_text,
                             nll_given_context, plant_documents, split_documents, train_gpt)

SHAKES = open(__import__("pathlib").Path(__file__).parents[2] / "01-language-modeling" / "data" / "tinyshakespeare.txt",
              encoding="utf-8").read()


def test_split_documents_and_plant_documents():
    docs = split_documents("abcdefghij", 4)
    assert docs == ["abcd", "efgh"]
    text = plant_documents("l1\nl2\nl3", ["SECRET"], copies=5, seed=0)
    assert text.count("SECRET") == 5 and all(x in text for x in ("l1", "l2", "l3"))


def test_instruction_text_format():
    t = instruction_text(5, seed=1)
    assert t.count("task:") == 5 and t.count("output:") == 5 and set(t) <= set(SHAKES) | {"\n"}


def test_doc_perplexity_is_exp_of_mean_nll():
    tok = CharTokenizer("abc ")
    torch.manual_seed(0)
    m = GPT(GPTConfig(vocab_size=4, context_length=8, d_model=16, n_heads=2, n_layers=1))
    nll = doc_nlls(m, tok, "abcabca")
    assert len(nll) == 6 and doc_perplexity(m, tok, "abcabca") == pytest.approx(math.exp(sum(nll) / 6))
    assert 1.0 < doc_perplexity(m, tok, "abcabca") < 10     # an untrained model is close to uniform over 4 symbols


@pytest.fixture(scope="module")
def planted_model():
    train = SHAKES[:20_000]
    docs = split_documents(train[-3000:], 32)
    secrets = docs[:3]
    corpus = plant_documents(train, secrets, copies=120)
    tok = CharTokenizer(SHAKES)
    torch.manual_seed(0)
    m = GPT(GPTConfig(vocab_size=tok.vocab_size, context_length=32, d_model=48, n_heads=4, n_layers=2))
    train_gpt(m, torch.tensor(tok.encode(corpus)), steps=300, warmup=20)
    m.eval()
    return m, tok, secrets, SHAKES[-3000:]


def test_memorised_documents_rank_lowest_and_gibberish_highest(planted_model):
    m, tok, secrets, held = planted_model
    rng = random.Random(0)
    val = split_documents(held, 32)[:10]
    junk = [gibberish(32, "".join(sorted(set(SHAKES))), rng) for _ in range(5)]
    ppl = {"secret": [doc_perplexity(m, tok, d) for d in secrets],
           "val": [doc_perplexity(m, tok, d) for d in val],
           "junk": [doc_perplexity(m, tok, d) for d in junk]}
    assert max(ppl["secret"]) < min(ppl["val"]) < max(ppl["val"]) < min(ppl["junk"])


def test_more_context_helps(planted_model):
    m, tok, _, held = planted_model
    data = torch.tensor(tok.encode(held))
    short, long = nll_given_context(m, data, 1), nll_given_context(m, data, 31)
    assert long < short
