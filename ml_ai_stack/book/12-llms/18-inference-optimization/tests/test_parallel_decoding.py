import torch

from infer_opt import CachedGPT, GPTConfig
from parallel_decoding import (branch_paths, candidate_tree, gpt_argmax_fn, jacobi_decode, lookup_draft,
                               plain_greedy, prompt_lookup_generate, scripted_target, tree_depths, tree_mask)


def make_gpt(seed=0):
    torch.manual_seed(seed)
    return CachedGPT(GPTConfig(vocab_size=12, context_length=64, d_model=16, n_heads=2, n_layers=2))


def test_lookup_draft_hand_cases():
    assert lookup_draft([1, 2, 3, 9, 1, 2], k=2) == [3, 9]
    assert lookup_draft([5, 6, 7], k=3) == []
    assert lookup_draft([4, 4, 4, 4], k=2) != []


def test_prompt_lookup_equals_plain_greedy_on_a_real_model():
    model = make_gpt()
    fn = gpt_argmax_fn(model)
    prompt = [1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2]
    ref, calls_plain = plain_greedy(fn, prompt, 20)
    got, calls, _ = prompt_lookup_generate(fn, prompt, 20, k=4)
    assert got == ref and calls <= calls_plain


def test_prompt_lookup_accepts_many_tokens_on_a_copy_task():
    source = list(range(1, 11)) * 6                       # 60 tokens
    edited = source.copy()
    edited[20] = 11
    edited[41] = 11
    fn = scripted_target(len(source), edited)
    got, calls, accepted = prompt_lookup_generate(fn, source, len(edited), k=8)
    assert got[len(source):] == edited and accepted > 0
    assert len(edited) / calls > 3


def test_jacobi_equals_greedy_in_at_most_k_plus_one_passes():
    model = make_gpt(1)
    fn = gpt_argmax_fn(model)
    prefix = [3, 1, 4, 1, 5]
    for k in (1, 4, 8):
        window, passes = jacobi_decode(fn, prefix, k)
        ref, _ = plain_greedy(fn, prefix, k)
        assert window == ref[len(prefix):] and passes <= k + 1


def test_tree_mask_is_causal_per_branch():
    parents = candidate_tree([2, 2])                       # root, 2 children, 4 grandchildren
    assert len(parents) == 7
    mask = tree_mask(parents)
    assert mask.diagonal().all() and mask[:, 0].all()      # everybody sees the root and itself
    assert not mask[1, 2] and not mask[3, 4]               # siblings do not see each other
    assert mask[3, 1] and not mask[3, 2]                   # a grandchild sees its own parent only
    for path in branch_paths(parents):                     # within a branch the mask is lower-triangular all-ones
        sub = mask[path][:, path]
        assert torch.equal(sub, torch.tril(torch.ones(len(path), len(path), dtype=torch.bool)))
    assert tree_depths(parents) == [0, 1, 1, 2, 2, 2, 2]


def test_tree_mask_equals_causal_for_a_chain():
    parents = [-1, 0, 1, 2, 3]
    assert torch.equal(tree_mask(parents), torch.tril(torch.ones(5, 5, dtype=torch.bool)))
