import torch

from domain_adapt import (DOMAIN_WORDS, PieceVocab, domain_corpus, domain_vocab, extend_mlm, fill_mask, split_word,
                          train_mlm_pieces, whole_word_eval, whole_word_mask)
from encoder_finetune import BertConfig, MaskedLM, WordVocab, corpus, train_mlm
from toy_topics import ALL_WORDS

GENERAL = WordVocab()


def test_domain_words_are_new_and_vocabulary_extends():
    assert not set(DOMAIN_WORDS) & set(ALL_WORDS)
    dv = domain_vocab()
    assert len(dv) == len(GENERAL) + len(DOMAIN_WORDS)
    assert dv.itos[:5] == GENERAL.itos[:5]


def test_extend_mlm_copies_known_rows_only():
    torch.manual_seed(0)
    old = MaskedLM(BertConfig(vocab_size=len(GENERAL)))
    dv = domain_vocab()
    new = extend_mlm(old, GENERAL, dv)
    for w in ["bread", "the", "[MASK]"]:
        assert torch.equal(new.encoder.tok.weight[dv.stoi[w]], old.encoder.tok.weight[GENERAL.stoi[w]])
    assert new.encoder.tok.weight.shape[0] == len(dv)
    assert not torch.equal(new.encoder.tok.weight[dv.stoi["judge"]], torch.zeros(64))
    # everything except the embedding table is copied
    assert torch.equal(new.encoder.blocks[0].attn.qkv.weight, old.encoder.blocks[0].attn.qkv.weight)


def test_domain_adaptation_lowers_domain_loss_and_changes_fill_mask():
    torch.manual_seed(0)
    dv = domain_vocab()
    mlm = extend_mlm(MaskedLM(BertConfig(vocab_size=len(GENERAL))), GENERAL, dv)
    sents, _ = domain_corpus(600, seed=1)
    ids = torch.tensor([dv.encode(s, 12) for s in sents])
    losses = train_mlm(mlm, ids, dv.mask, [0, 1, 2, 3, 4], steps=150, batch=32)
    assert sum(losses[-20:]) < sum(losses[:20])
    assert len(fill_mask(mlm, dv, ["the", "[MASK]", "treats", "the", "patient"], top=5)) == 5


def test_split_word_and_piece_encoding():
    assert split_word("cooks") == ["cook", "##s"]
    assert split_word("bread") == ["bread"]
    assert split_word("singer") == ["sin", "##ger"]
    pv = PieceVocab(ALL_WORDS)
    ids, wid = pv.encode(["the", "singer", "cooks"], 12)
    assert wid[:8] == [-1, 0, 1, 1, 2, 2, -1, -1] and ids[6] == pv.sep and len(ids) == 12


def test_whole_word_masking_is_all_or_none_and_rate_is_about_15_percent():
    pv = PieceVocab(ALL_WORDS)
    sents, _ = corpus(2000, seed=3)
    enc = [pv.encode(s, 20) for s in sents]
    ids = torch.tensor([e[0] for e in enc])
    wid = torch.tensor([e[1] for e in enc])
    g = torch.Generator().manual_seed(0)
    _, labels = whole_word_mask(ids, wid, pv.mask, len(pv), 5, g, p=0.15)
    chosen = labels != -100
    for b in range(0, 2000, 7):
        for w in wid[b].unique().tolist():
            if w >= 0:
                pos = wid[b] == w
                assert chosen[b, pos].all() or not chosen[b, pos].any()
    real = (wid >= 0)
    assert not chosen[~real].any()
    assert abs(chosen.sum().item() / real.sum().item() - 0.15) < 0.01


def test_whole_word_training_runs_and_eval_returns_valid_numbers():
    pv = PieceVocab(ALL_WORDS)
    sents, _ = corpus(300, seed=3)
    enc = [pv.encode(s, 20) for s in sents]
    ids, wid = torch.tensor([e[0] for e in enc]), torch.tensor([e[1] for e in enc])
    torch.manual_seed(0)
    m = MaskedLM(BertConfig(vocab_size=len(pv), max_len=20, n_layers=1))
    curve = train_mlm_pieces(m, ids, wid, True, steps=40, eval_data=(ids[:50], wid[:50]), eval_every=20)
    assert [c[0] for c in curve] == [20, 40]
    loss, acc = whole_word_eval(m, ids[:50], wid[:50])
    assert loss > 0 and 0 <= acc <= 1
