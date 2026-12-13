import pytest

from gguf_sizes import BLOCK_FORMATS, bits_per_weight, file_size_gb, mixed_size_gb


def test_known_block_layouts():
    assert bits_per_weight("Q8_0") == pytest.approx(8.5)          # 34 bytes per 32 weights
    assert bits_per_weight("Q4_0") == pytest.approx(4.5)          # 18 bytes per 32 weights
    assert bits_per_weight("Q5_0") == pytest.approx(5.5)
    assert bits_per_weight("Q4_K") == pytest.approx(4.5)          # 144 bytes per 256 weights
    assert bits_per_weight("Q6_K") == pytest.approx(6.5625)       # 210 bytes per 256 weights
    assert bits_per_weight("F16") == 16.0


def test_scales_always_cost_something_above_the_code_width():
    nominal = {"Q8_0": 8, "Q5_0": 5, "Q4_0": 4, "Q4_K": 4, "Q6_K": 6}
    for fmt, bits in nominal.items():
        assert bits_per_weight(fmt) > bits


def test_file_size_of_7b_models():
    assert file_size_gb(7, "F16", metadata_mb=0) == pytest.approx(14.0)
    assert file_size_gb(7, "Q4_0", metadata_mb=0) == pytest.approx(7 * 4.5 / 8)
    assert file_size_gb(7, "Q8_0") > file_size_gb(7, "Q6_K") > file_size_gb(7, "Q4_K")


def test_mixed_size_is_between_the_two_formats():
    lo, hi = file_size_gb(7, "Q4_K", 0), file_size_gb(7, "Q6_K", 0)
    mix = mixed_size_gb(7, {"Q4_K": 0.5, "Q6_K": 0.5}, 0)
    assert lo < mix < hi and mix == pytest.approx((lo + hi) / 2)
    with pytest.raises(AssertionError):
        mixed_size_gb(7, {"Q4_K": 0.5})


def test_block_format_table_is_complete():
    assert all(len(v) == 3 and v[0] > 0 and v[1] > 0 for v in BLOCK_FORMATS.values())
