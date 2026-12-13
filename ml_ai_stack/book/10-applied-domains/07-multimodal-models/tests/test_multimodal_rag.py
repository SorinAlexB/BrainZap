import numpy as np
import pytest
import torch

import multimodal_rag as mr

torch.set_num_threads(1)
IMG, CAPS, OBJ, COL = mr.make_gallery(400, seed=5)


def test_gallery_shapes_and_caption_rates():
    assert IMG.shape == (400, 32) and len(CAPS) == 400
    named = np.mean([any(c in cap for c in mr.COLOURS) for cap in CAPS])
    assert 0.3 < named < 0.55
    assert 0.05 < np.mean([cap.startswith("a photo") for cap in CAPS]) < 0.25


def test_text_features_are_multi_hot():
    x = mr.text_features(np.array([0, 3]), np.array([1, 4]))
    assert x.shape == (2, 13) and x.sum(1).tolist() == [2.0, 2.0]
    assert x[0, 0] == 1 and x[0, len(mr.OBJECTS) + 1] == 1


def test_caption_bm25_ranks_exact_caption_first():
    bm = mr.CaptionBM25(CAPS)
    top = mr.rank_by_captions(bm, 2, 1)[:5]
    assert all("tram" in CAPS[i] for i in top)


def test_precision_and_recall_on_a_known_ranking():
    obj = np.array([0, 0, 1, 0]); col = np.array([0, 1, 0, 0])
    p, r = mr.precision_and_recall(np.array([0, 3, 1, 2]), obj, col, 0, 0, k=2, depth=2)
    assert p == 1.0 and r == 1.0
    p, r = mr.precision_and_recall(np.array([1, 2, 0, 3]), obj, col, 0, 0, k=2, depth=2)
    assert p == 0.0 and r == 0.0


def test_rrf_prefers_items_ranked_high_by_both():
    fused = mr.rrf([np.array([3, 1, 2]), np.array([3, 2, 1])])
    assert fused[0] == 3 and set(fused) == {1, 2, 3}


@pytest.fixture(scope="module")
def trained():
    model = mr.train_retriever()
    with torch.no_grad():
        return model, model.image(IMG)


def test_two_tower_beats_caption_search_on_recall(trained):
    model, emb = trained
    bm = mr.CaptionBM25(CAPS)
    rec = {"cap": [], "tt": []}
    for o in range(8):
        for c in range(5):
            rec["cap"].append(mr.precision_and_recall(mr.rank_by_captions(bm, o, c), OBJ, COL, o, c)[1])
            rec["tt"].append(mr.precision_and_recall(mr.rank_by_two_tower(model, emb, o, c), OBJ, COL, o, c)[1])
    assert np.mean(rec["tt"]) > np.mean(rec["cap"]) + 0.2
    assert np.mean(rec["tt"]) > 0.9


def test_grounded_answer_checks_hidden_labels():
    ans, ok = mr.grounded_answer(np.array([0, 1, 2]), ["a", "b", "c"], np.array([0, 0, 1]), np.array([0, 0, 0]), 0, 0)
    assert ans == "a; b; c" and not ok
    assert mr.grounded_answer(np.array([0, 1]), ["a", "b"], np.array([0, 0]), np.array([0, 0]), 0, 0, k=2)[1]
