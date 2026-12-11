import torch
import pytest

from sft import (EOS, IGNORE, PAD, Example, SFTTokenizer, build_example, collate, format_prompt, make_dataset,
                 make_splits, masked_lm_loss, respond, train_sft)
from sft_gpt import GPTConfig, TinyGPT
from sft_solutions import build_chat_example, per_example_loss, template_loss

TOK = SFTTokenizer()


def small_model(seed=0):
    torch.manual_seed(seed)
    return TinyGPT(GPTConfig(TOK.vocab_size, block_size=48, n_layer=1, n_head=2, d_model=32))


@pytest.mark.parametrize("ex", [Example("reverse", "cabd", "dbac"), Example("first", "abc", "a"),
                                Example("sort", "hgfedc", "cdefgh")])
def test_mask_boundary_is_exact(ex):
    inputs, labels = build_example(TOK, ex)
    prompt = TOK.encode(format_prompt(ex))
    full = prompt + TOK.encode(ex.output) + [EOS]
    assert inputs == full[:-1]
    assert len(labels) == len(inputs)
    assert labels[:len(prompt) - 1] == [IGNORE] * (len(prompt) - 1)
    assert labels[len(prompt) - 1:] == TOK.encode(ex.output) + [EOS]
    unmasked = build_example(TOK, ex, mask_prompt=False)[1]
    assert unmasked == full[1:]


def test_collate_pads_inputs_and_masks_labels():
    b = [build_example(TOK, Example("first", "abc", "a")), build_example(TOK, Example("upper", "abcdef", "ABCDEF"))]
    X, Y = collate(b)
    n0 = len(b[0][0])
    assert (X[0, n0:] == PAD).all() and (Y[0, n0:] == IGNORE).all()
    assert (Y != IGNORE).sum().item() == 2 + 7


def test_masked_loss_equals_manual_and_ignores_prompt_targets():
    b = [build_example(TOK, Example("reverse", "abc", "cba")), build_example(TOK, Example("sort", "dcba", "abcd"))]
    X, Y = collate(b)
    m = small_model()
    logits = m(X)
    keep = Y != IGNORE
    manual = -torch.log_softmax(logits, -1)[keep].gather(1, Y[keep].unsqueeze(1)).mean()
    assert masked_lm_loss(logits, Y).item() == pytest.approx(manual.item(), rel=1e-6)
    # gradients flow only from response positions: logits at masked positions get zero gradient
    logits = m(X).detach().requires_grad_(True)
    masked_lm_loss(logits, Y).backward()
    assert torch.all(logits.grad[~keep] == 0)
    assert torch.all(logits.grad[keep].abs().sum(-1) > 0)


def test_right_padding_does_not_change_real_logits():
    x, _ = build_example(TOK, Example("upper", "abc", "ABC"))
    m = small_model()
    alone = m(torch.tensor([x]))
    X, _ = collate([(x, x), (x + [5, 6, 7], x + [5, 6, 7])])
    padded = m(X)[0, :len(x)]
    torch.testing.assert_close(alone[0], padded)


def test_splits_are_disjoint():
    train, test = make_splits(500, 100, seed=3)
    assert len(train) == 500 and len(test) == 100
    assert not {(e.task, e.input) for e in train} & {(e.task, e.input) for e in test}


def test_sft_learns_the_first_task():
    train, test = make_splits(1000, 40, seed=0)
    torch.manual_seed(0)
    m = TinyGPT(GPTConfig(TOK.vocab_size, block_size=48, n_layer=2, n_head=4, d_model=64))
    losses = train_sft(m, TOK, train, steps=150, batch_size=32, lr=5e-3)
    assert sum(losses[-10:]) / 10 < sum(losses[:5]) / 5 - 1.0
    firsts = [e for e in test if e.task == "first"]
    assert sum(respond(m, TOK, e) == e.output for e in firsts) / len(firsts) >= 0.8


def test_chat_masking_trains_only_bot_replies():
    msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "bye"}, {"role": "assistant", "content": "ciao"}]
    inputs, labels = build_chat_example(TOK, msgs)
    trained = [l for l in labels if l != IGNORE]
    assert trained == TOK.encode("hello") + [EOS] + TOK.encode("ciao") + [EOS]
    assert len(inputs) == len(labels)


def test_per_example_loss():
    b = [build_example(TOK, Example("first", "abc", "a")), build_example(TOK, Example("upper", "abcdef", "ABCDEF"))]
    X, Y = collate(b)
    logits = small_model()(X)
    tok = torch.nn.functional.cross_entropy(logits.transpose(1, 2), Y, ignore_index=IGNORE, reduction="none")
    per = [(tok[i][Y[i] != IGNORE]).mean() for i in range(2)]
    assert per_example_loss(logits, Y).item() == pytest.approx(((per[0] + per[1]) / 2).item(), rel=1e-6)
    assert per_example_loss(logits, Y).item() != pytest.approx(masked_lm_loss(logits, Y).item(), rel=1e-4)
    b2 = [build_example(TOK, Example("upper", "abc", "ABC")), build_example(TOK, Example("sort", "cba", "abc"))]
    X2, Y2 = collate(b2)
    l2 = small_model()(X2)
    assert per_example_loss(l2, Y2).item() == pytest.approx(masked_lm_loss(l2, Y2).item(), rel=1e-6)


def test_template_loss_shows_masked_model_never_learns_template():
    train, test = make_splits(1000, 20, seed=0)
    masked, unmasked = small_model(), small_model()
    train_sft(masked, TOK, train, steps=100, lr=5e-3, mask_prompt=True)
    train_sft(unmasked, TOK, train, steps=100, lr=5e-3, mask_prompt=False)
    assert template_loss(unmasked, TOK, test) < 0.5 < template_loss(masked, TOK, test)


def test_exercise_one_counts():
    inputs, labels = build_example(TOK, Example("first", "abc", "a"))
    assert len(inputs) + 1 == 33
    assert sum(l == IGNORE for l in labels) == 30 and sum(l != IGNORE for l in labels) == 2


def test_collate_defaults_match_original_padding():
    from sft import EOS, PAD, collate
    tok = SFTTokenizer()
    batch = [build_example(tok, Example("first", "abc", "a")), build_example(tok, Example("sort", "hgfedc", "cdefgh"))]
    X, Y = collate(batch)
    X2, Y2 = collate(batch, pad_id=PAD, ignore_index=IGNORE, max_length=None)
    assert torch.equal(X, X2) and torch.equal(Y, Y2)
    assert (X[0, len(batch[0][0]):] == PAD).all()


def test_pad_equals_eos_keeps_exactly_one_eos_label_per_row():
    from sft import EOS, collate
    tok = SFTTokenizer()
    batch = [build_example(tok, e) for e in make_dataset(40, seed=3)]
    X, Y = collate(batch, pad_id=EOS)
    assert ((Y == EOS).sum(dim=1) == 1).all()
    for i, (x, y) in enumerate(batch):                 # labels at padded positions are all ignored
        assert (Y[i, len(y):] == IGNORE).all() and (X[i, len(x):] == EOS).all()
    _, Ybad = collate(batch, pad_id=EOS, mask_label_ids=(EOS,))
    assert (Ybad == EOS).sum() == 0


def test_max_length_truncates_and_counts_lost_eos():
    from sft import collate, count_truncated_eos
    tok = SFTTokenizer()
    batch = [build_example(tok, e) for e in make_dataset(60, seed=4)]
    X, Y = collate(batch, max_length=36)
    assert X.shape[1] <= 36 and Y.shape == X.shape
    lost = count_truncated_eos(batch, 36)
    assert lost == sum(EOS not in y[:36] for _, y in batch)
    assert count_truncated_eos(batch, 100) == 0 and lost > 0


def test_pad_tokens_strategies_ordering_and_dataloader_wiring():
    import functools
    from torch.utils.data import DataLoader
    from sft import EOS, collate, pad_tokens
    lengths = [5, 9, 5, 9, 7, 6, 8, 5]
    assert pad_tokens(lengths, 4, "sorted") <= pad_tokens(lengths, 4, "batch") <= pad_tokens(lengths, 4, "global")
    assert pad_tokens([4, 4, 4], 2, "global") == 0
    tok = SFTTokenizer()
    built = [build_example(tok, e) for e in make_dataset(10, seed=5)]
    loader = DataLoader(built, batch_size=4, collate_fn=functools.partial(collate, pad_id=EOS))
    X, Y = next(iter(loader))
    assert X.shape[0] == 4 and X.shape == Y.shape


def test_masking_every_eos_label_stops_the_model_learning_to_stop():
    import functools
    from sft import EOS, collate, stops_within_budget
    tok = SFTTokenizer()
    train, test = make_splits(600, 20, seed=0)
    rates = {}
    for name, kw in [("keep", {}), ("mask", {"mask_label_ids": (EOS,)})]:
        torch.manual_seed(0)
        m = TinyGPT(GPTConfig(vocab_size=tok.vocab_size, block_size=48))
        train_sft(m, tok, train, steps=120, batch_size=32, lr=3e-3, seed=0,
                  collate_fn=functools.partial(collate, pad_id=EOS, **kw))
        rates[name] = stops_within_budget(m, tok, test)
    assert rates["keep"] > 0.9 and rates["mask"] < 0.1
