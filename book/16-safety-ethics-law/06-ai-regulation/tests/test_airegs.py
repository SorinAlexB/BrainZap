from datetime import date

import numpy as np
import pytest

from airegs import (ANNEX_III_AREAS, APPLICATION_DATES, PROHIBITED_PRACTICES, AISystem,
                    classify, fraction_unique, k_anonymity, max_fine_eur)
from regulation_solutions import (applicable_obligations, classify_examples, fine_ceilings,
                                  generalise, smallest_generalisation)


def tier(**kw):
    return classify(AISystem("x", **kw)).tier


def test_out_of_scope():
    assert tier(eu_connection=False, annex_iii_areas={"employment"}) == "out_of_scope"
    assert tier(military_or_national_security_only=True) == "out_of_scope"
    assert tier(scientific_research_only=True) == "out_of_scope"


def test_prohibited_beats_everything():
    r = classify(AISystem("x", practices={"social_scoring"}, annex_iii_areas={"employment"}))
    assert r.tier == "prohibited" and r.earliest_date == date(2025, 2, 2)
    assert any("social scoring" in x for x in r.reasons)


def test_high_risk_routes():
    assert tier(annex_iii_areas={"employment"}) == "high_risk"
    assert tier(annex_iii_areas={"essential_services"}) == "high_risk"
    r = classify(AISystem("x", annex_i_safety_component=True))
    assert r.tier == "high_risk" and r.earliest_date == date(2028, 8, 2)
    r = classify(AISystem("x", annex_iii_areas={"education"}))
    assert r.earliest_date == date(2027, 12, 2)
    assert any("Art. 9" in d for d in r.duties) and any("Art. 14" in d for d in r.duties)


def test_new_prohibitions_apply_from_december_2026():
    r = classify(AISystem("x", practices={"nonconsensual_intimate_deepfakes"}))
    assert r.tier == "prohibited" and r.earliest_date == date(2026, 12, 2)
    # a system with an old and a new practice is prohibited from the earlier date
    r = classify(AISystem("x", practices={"ai_generated_csam", "social_scoring"}))
    assert r.earliest_date == date(2025, 2, 2)


def test_art_50_transparency_date_is_unchanged():
    assert classify(AISystem("x", interacts_directly_with_people=True)).earliest_date == date(2026, 8, 2)


def test_art_6_3_exemption_and_profiling_override():
    assert tier(annex_iii_areas={"employment"}, art_6_3_exemption_applies=True) == "minimal"
    assert tier(annex_iii_areas={"employment"}, art_6_3_exemption_applies=True,
                profiles_natural_persons=True) == "high_risk"


def test_transparency_and_minimal():
    assert tier(interacts_directly_with_people=True) == "transparency"
    assert tier(generates_synthetic_content=True) == "transparency"
    assert tier() == "minimal"
    r = classify(AISystem("x", annex_iii_areas={"employment"}, interacts_directly_with_people=True))
    assert r.tier == "high_risk" and any("Art. 50" in d for d in r.duties)


def test_general_purpose_flag_uses_compute_threshold():
    assert classify(AISystem("m", is_general_purpose_model=True, training_compute_flops=3e25)).gpai == "systemic_risk"
    assert classify(AISystem("m", is_general_purpose_model=True, training_compute_flops=1e24)).gpai == "general_purpose"
    assert classify(AISystem("m", is_general_purpose_model=True)).gpai == "general_purpose"
    assert classify(AISystem("m")).gpai is None


def test_unknown_tags_rejected():
    with pytest.raises(ValueError):
        classify(AISystem("x", practices={"nonsense"}))
    with pytest.raises(ValueError):
        classify(AISystem("x", annex_iii_areas={"nonsense"}))


def test_tables_are_complete():
    assert len(PROHIBITED_PRACTICES) == 10 and len(ANNEX_III_AREAS) == 8
    assert list(APPLICATION_DATES.values()) == sorted(APPLICATION_DATES.values())


def test_fine_ceilings():
    assert max_fine_eur("ai_prohibited", 100e6) == 35e6                 # fixed amount is higher
    assert max_fine_eur("ai_prohibited", 1e9) == pytest.approx(70e6)    # 7% is higher
    assert max_fine_eur("ai_prohibited", 100e6, sme=True) == pytest.approx(7e6)  # SME: the lower
    assert max_fine_eur("gdpr_severe", 1e9) == pytest.approx(40e6)
    assert max_fine_eur("gdpr_other", 1e9) == pytest.approx(20e6)
    assert max_fine_eur("gdpr_severe", 100e6, sme=True) == 20e6         # SME rule is AI Act only


def _population(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    return [{"zip": f"{rng.integers(10000, 10040):05d}", "age": int(rng.integers(18, 80)),
             "sex": "MF"[rng.integers(0, 2)], "dx": int(rng.integers(0, 5))} for _ in range(n)]


def test_k_anonymity_hand_example():
    rows = [{"a": 1, "b": "x"}, {"a": 1, "b": "x"}, {"a": 2, "b": "y"}]
    assert k_anonymity(rows, ["a", "b"]) == 1
    assert fraction_unique(rows, ["a", "b"]) == pytest.approx(1 / 3)
    assert k_anonymity(rows, ["a"]) == 1 and k_anonymity(rows[:2], ["a", "b"]) == 2


def test_generalisation_raises_k():
    rows = _population()
    base = k_anonymity(rows, ["zip", "age", "sex"])
    coarse = k_anonymity(generalise(rows, 3, 10), ["zip", "age", "sex"])
    assert coarse > base
    assert fraction_unique(generalise(rows, 3, 10), ["zip", "age", "sex"]) < fraction_unique(rows, ["zip", "age", "sex"])


def test_solutions():
    assert classify_examples() == {"bank chatbot": "transparency", "cv ranker": "high_risk",
                                   "spam filter": "minimal", "workplace mood scoring": "prohibited"}
    assert fine_ceilings(2e9) == {"ai_prohibited": pytest.approx(140e6), "gdpr_severe": pytest.approx(80e6)}
    assert applicable_obligations(date(2025, 3, 1)) == ["prohibited practices and AI literacy"]
    assert len(applicable_obligations(date(2026, 9, 1))) == 3
    assert len(applicable_obligations(date(2026, 12, 2))) == 4
    assert len(applicable_obligations(date(2027, 12, 2))) == 5
    assert len(applicable_obligations(date(2028, 8, 2))) == 6
    assert applicable_obligations(date(2024, 12, 1)) == []
    rows = _population()
    best = smallest_generalisation(rows, 5)
    assert best is not None
    assert k_anonymity(generalise(rows, *best), ["zip", "age", "sex"]) >= 5
