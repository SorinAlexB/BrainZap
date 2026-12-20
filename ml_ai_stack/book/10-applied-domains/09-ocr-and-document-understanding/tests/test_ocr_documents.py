import numpy as np
import pytest
import torch
from scipy import ndimage as ndi

from ocr_documents import (BLANK, CRNN, cer, column_profile, crop_to_8x8, digit_bank, edit_distance, estimate_skew,
                           extract_fields, greedy_decode, line_accuracy, make_lines, make_page, pad_batch,
                           reading_order_accuracy, render_line, segment_columns, xy_cut)

TRAIN, TEST = digit_bank(0)


def test_edit_distance_cases():
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance([], [1, 2]) == 2 and edit_distance([1, 2], [1, 2]) == 0
    assert cer([[1, 2, 3]], [[1, 2, 4]]) == pytest.approx(1 / 3)
    assert line_accuracy([[1], [2]], [[1], [3]]) == 0.5


def test_render_line_and_segmentation_on_clean_lines():
    line, lab = render_line(TEST, 5, np.random.default_rng(3))
    assert line.shape[0] == 12 and len(lab) == 5
    assert column_profile(line)[:2].sum() == 0
    assert crop_to_8x8(line, 0, 5).shape == (8, 8) and crop_to_8x8(line, 0, 12).shape == (8, 8)
    assert len(make_lines(TEST, 7, seed=0)) == 7


def test_greedy_decode_merges_repeats_and_blanks():
    seq = [BLANK, 3, 3, BLANK, 3, 5, 5, BLANK]
    logp = torch.full((len(seq), 11), -10.0)
    logp[torch.arange(len(seq)), torch.tensor(seq)] = 0.0
    assert greedy_decode(logp, len(seq)) == [3, 3, 5]


def test_crnn_shapes_one_frame_per_column():
    x, w = pad_batch(make_lines(TEST, 3, seed=1))
    out = CRNN()(x)
    assert out.shape == (3, x.shape[-1], 11)
    assert torch.allclose(out.exp().sum(-1), torch.ones(3, x.shape[-1]), atol=1e-5)


def test_deskew_recovers_angle():
    page, _ = make_page(TEST, seed=1)
    for a in (-4.0, 5.0):
        assert abs(estimate_skew(ndi.rotate(page, a, reshape=False, order=1)) - a) <= 0.5


def test_xy_cut_reading_order_on_two_columns():
    page, truth = make_page(TEST, seed=2)
    boxes = xy_cut(page)
    assert len(boxes) == len(truth)
    assert reading_order_accuracy(boxes, [(t, l) for t, l, _ in truth]) == 1.0
    assert xy_cut(np.zeros((10, 10))) == []


def test_extract_fields():
    toks = [{"text": "Total", "x": 0, "y": 10}, {"text": "9.99", "x": 50, "y": 11}, {"text": "5.00", "x": 90, "y": 10},
            {"text": "Tax", "x": 0, "y": 30}]
    assert extract_fields(toks, {"total": r"total", "tax": r"tax", "missing": r"vat"}) == {
        "total": "9.99", "tax": None, "missing": None}
