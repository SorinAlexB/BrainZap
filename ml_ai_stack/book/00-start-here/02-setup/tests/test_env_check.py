import itertools
from pathlib import Path

import pytest

from env_check import (Row, check_python, check_requirements, parse_requirements,
                       public_version, report)
from setup_solutions import (BOOK_IMPORT_NAMES, check_imports, is_at_least,
                             normalize_name, satisfies, version_tuple)

REQS = Path(__file__).resolve().parents[4] / "requirements.txt"


def test_parse_requirements_ignores_comments_and_blanks():
    text = "# head\n\nnumpy==2.5.5\n  torch == 2.15.0  # cpu ok\n"
    assert parse_requirements(text) == {"numpy": "2.5.5", "torch": "2.15.0"}
    with pytest.raises(ValueError):
        parse_requirements("numpy>=2\n")


def test_parse_the_real_requirements_file():
    pins = parse_requirements(REQS.read_text(encoding="utf-8"))
    assert {"numpy", "scikit-learn", "torch", "PyYAML"} <= set(pins)
    assert all(v[0].isdigit() for v in pins.values())


def test_check_requirements_statuses():
    pins = {"a": "1.0", "b": "2.0", "c": "3.0"}
    rows = check_requirements(pins, lookup={"a": "1.0+cpu", "b": "2.1"}.get)
    assert [r.status for r in rows] == ["ok", "different", "missing"]
    assert public_version("2.15.0+cu132") == "2.15.0"


def test_report_layout():
    text = report([Row("numpy", "2.5.5", None, "missing")])
    lines = text.splitlines()
    assert lines[0].startswith("package") and lines[1].endswith("missing")
    assert " - " in lines[1]


def test_check_python():
    assert check_python((3, 13, 0)) == (True, "3.13.0")
    assert check_python((3, 12, 9)) == (False, "3.12.9")
    assert check_python((4, 0, 0))[0]


def test_this_environment_has_every_pinned_import():
    pins = parse_requirements(REQS.read_text(encoding="utf-8"))
    assert set(pins) == set(BOOK_IMPORT_NAMES)
    found = check_imports(BOOK_IMPORT_NAMES)
    assert all(found.values()), found
    assert check_imports({"not-a-package": "surely_not_a_module_xyz"}) == {"not-a-package": False}


def test_normalize_name():
    for n in ["scikit-learn", "Scikit_Learn", "scikit.learn", "SCIKIT--_learn"]:
        assert normalize_name(n) == "scikit-learn"
    assert normalize_name("PyYAML") == "pyyaml"


def test_version_tuple_and_is_at_least():
    assert version_tuple("2.15.0+cpu") == (2, 15)
    assert version_tuple("3.13") == version_tuple("3.13.0")
    assert is_at_least("3.13.1", "3.13")
    assert not is_at_least("3.9", "3.13")
    assert "3.9" > "3.13"  # why text comparison is wrong


def test_satisfies_examples():
    assert satisfies("2.5.5", ">=2.0, <3")
    assert not satisfies("1.5.0", "~=1.4.5")
    assert satisfies("1.4.9", "~=1.4.5")
    assert satisfies("2.9", "~=2.2") and not satisfies("3.0", "~=2.2")
    assert satisfies("1.0", "==1.0.0")
    with pytest.raises(ValueError):
        satisfies("1.0", "=>1.0")


def test_satisfies_agrees_with_packaging():
    packaging = pytest.importorskip("packaging.specifiers")
    from packaging.version import Version
    versions = [".".join(map(str, t)) for t in itertools.product([0, 1, 2], [0, 4, 5], [0, 5, 9])]
    versions += ["1", "2", "1.4", "2.0"]
    specs = ["==1.4.5", "!=1.4", ">=1.4.5", "<=2", ">1.4", "<2.0.5", "~=1.4", "~=1.4.5",
             ">=1, <2", "~=2.0, !=2.0.5"]
    for v in versions:
        for s in specs:
            assert satisfies(v, s) == (Version(v) in packaging.SpecifierSet(s)), (v, s)
