"""Reference solutions for the chapter 16.6 exercises. Educational, not legal advice.

Exercise 1 (answer). The chatbot alone is transparency-only. If the bank also
uses it to decide credit limits it is used for credit scoring, an Annex III
essential-services use, so it becomes high-risk and keeps the transparency duty.

Exercise 2 (written). Hashing a user ID is pseudonymisation. Under the GDPR
(Art. 4(5), Recital 26) pseudonymised data is still personal data if the
person can be re-identified with additional information, for example by anyone
who holds the original IDs, or by linking the remaining columns to other data
(chapter 16.3 shows 87% of Americans being unique on ZIP, sex and birth date in
older census data). Anonymisation, which takes data out of the GDPR, requires
that re-identification is not reasonably likely using the means available. A
salted hash of an ID with all other columns kept does not meet that bar.

Exercise 4 (answer). For both the AI Act's prohibited-practice ceiling (35 M
or 7%) and the GDPR's severe ceiling (20 M or 4%), the percentage is the binding
amount above EUR 500 million of turnover (35 M / 0.07 = 20 M / 0.04 = 500 M).

Exercise 5 (answer). The dates are written in the Regulation, and the Regulation
has been amended: Regulation (EU) 2026/1744 moved Annex III high-risk from
2 August 2026 to 2 December 2027 and Annex I from 2 August 2027 to 2 August
2028. A function that hard-codes dates is only as good as its date stamp, so
cite Arts. 111 and 113 as amended and the Official Journal version you checked
(as of November 2026), and re-check before relying on it.

Exercise 6 (written). A compliance plan for a CV-screening product (Annex III,
employment, so high-risk if the Act applies): (1) risk management, Art. 9: list
harms (discrimination, wrongful rejection), test against them, repeat after
every model change; (2) data governance, Art. 10: document the training data's
provenance and representativeness, examine it for bias (chapter 16.2 gives the
metrics); (3) technical documentation and logging, Arts. 11-12: model card and
datasheet (chapter 14.10); (4) human oversight, Art. 14: a recruiter can see
the factors and override, and is trained not to rubber-stamp; (5) accuracy,
robustness, cybersecurity, Art. 15: evaluate under distribution shift and
adversarial inputs (chapter 16.1); (6) if personal data is used, GDPR lawful
basis, data minimisation, a data protection impact assessment (Art. 35), and
Art. 22 safeguards because rejection by an automated system can have a
similarly significant effect; (7) post-market monitoring and incident
reporting. The product is also a candidate for a bias audit under local laws
such as New York City Local Law 144.
"""
from __future__ import annotations

from datetime import date

from airegs import APPLICATION_DATES, AISystem, classify, max_fine_eur


def classify_examples() -> dict[str, str]:
    """Tiers for four systems (exercise 1)."""
    systems = {
        "bank chatbot": AISystem("bank chatbot", interacts_directly_with_people=True),
        "cv ranker": AISystem("cv ranker", annex_iii_areas={"employment"}, profiles_natural_persons=True),
        "spam filter": AISystem("spam filter"),
        "workplace mood scoring": AISystem("workplace mood scoring", practices={"emotion_recognition_work_school"}),
    }
    return {name: classify(s).tier for name, s in systems.items()}


def generalise(rows: list[dict], zip_digits: int, age_band: int) -> list[dict]:
    """Coarsen ZIP codes to their first `zip_digits` digits and ages to bands of
    width `age_band`."""
    return [{**r, "zip": r["zip"][:zip_digits], "age": 18 + (r["age"] - 18) // age_band * age_band} for r in rows]


def smallest_generalisation(rows: list[dict], k: int) -> tuple[int, int] | None:
    """Least coarse (zip_digits, age_band) from a fixed grid for which the table is
    k-anonymous on (zip, age, sex); 'least coarse' = fewest total coarsening steps."""
    from airegs import k_anonymity
    best = None
    for zip_digits in (5, 4, 3, 2, 1):
        for age_band in (1, 5, 10, 20):
            if k_anonymity(generalise(rows, zip_digits, age_band), ["zip", "age", "sex"]) >= k:
                steps = (5 - zip_digits) + [1, 5, 10, 20].index(age_band)
                if best is None or steps < best[0]:
                    best = (steps, zip_digits, age_band)
    return None if best is None else (best[1], best[2])


def fine_ceilings(turnover_eur: float) -> dict[str, float]:
    """Ceilings for the most serious AI Act and GDPR infringements (exercise 4)."""
    return {"ai_prohibited": max_fine_eur("ai_prohibited", turnover_eur),
            "gdpr_severe": max_fine_eur("gdpr_severe", turnover_eur)}


def applicable_obligations(on: date) -> list[str]:
    """Which groups of AI Act obligations apply on a given date, as amended by
    Regulation (EU) 2026/1744 (as of November 2026)."""
    names = {
        "prohibitions_and_ai_literacy": "prohibited practices and AI literacy",
        "general_purpose_ai": "general-purpose AI model obligations (for models placed on the market after this date)",
        "transparency_art_50": "Article 50 transparency duties",
        "new_art_5_practices_and_art_50_2_marking_for_older_systems": "the two prohibitions added in 2026 and Art. 50(2) marking for systems placed on the market before 2 August 2026",
        "high_risk_annex_iii": "Annex III high-risk systems",
        "high_risk_annex_i_products": "high-risk systems that are safety components of Annex I products",
    }
    return [names[k] for k, d in APPLICATION_DATES.items() if on >= d]
