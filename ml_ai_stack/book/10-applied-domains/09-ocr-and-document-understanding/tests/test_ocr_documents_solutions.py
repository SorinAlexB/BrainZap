import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "solutions"))
from ocr_documents_solutions import (brute_min_frames, cer_by_hand, check_receipt, collapse, extract_fields_below,
                                     min_frames, paths_to_ab)
from ocr_documents import edit_distance


def test_cer_by_hand():
    d, c = cer_by_hand()
    assert d == edit_distance("40371", "4O3711") and c == d / 5


def test_paths_to_ab():
    assert paths_to_ab() == ["-ab", "a-b", "aab", "ab-", "abb"]
    assert collapse("a--aab-") == "aab"


def test_min_frames_matches_brute_force():
    for lab in ("a", "ab", "aa", "aab", "abba", "aaa"):
        assert min_frames(lab) == brute_min_frames(lab)


def test_extract_below():
    toks = [{"text": "Name", "x": 10, "y": 10}, {"text": "Ada Lovelace", "x": 12, "y": 30},
            {"text": "Date", "x": 10, "y": 60}, {"text": "1843-01-01", "x": 80, "y": 60},
            {"text": "Signed", "x": 10, "y": 90}, {"text": "Date", "x": 90, "y": 90}]
    out = extract_fields_below(toks, {"name": "name", "date": "date", "signed": "signed"})
    assert out == {"name": "Ada Lovelace", "date": "1843-01-01", "signed": None}


def test_check_receipt():
    assert check_receipt({"subtotal": "118.00", "tax": "10.50", "total": "128.50"})
    assert check_receipt({"subtotal": "118,OO", "tax": "10,50", "total": "128.5O"})
    assert not check_receipt({"subtotal": "118.00", "tax": "10.50", "total": "126.50"})
    assert not check_receipt({"subtotal": "118.00", "tax": "x"})
