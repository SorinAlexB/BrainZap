"""Teaching tools for AI regulation. NOT LEGAL ADVICE.

`classify` is a deliberately simplified decision procedure that follows the
structure of the EU AI Act (Regulation (EU) 2024/1689) as amended by the Digital
Omnibus on AI (Regulation (EU) 2026/1744, in force 27 July 2026), as of November 2026:
scope, prohibited practices, high-risk, transparency duties, general-purpose
AI. It ignores most exceptions and edge cases, and it cannot replace reading
the Regulation. `k_anonymity` is a small data-protection measurement tool.
Fine ceilings are the maximum amounts written in the two Regulations."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import date

# Article 5 practices (abbreviated tags).
PROHIBITED_PRACTICES = {
    "manipulation": "subliminal, manipulative or deceptive techniques that cause significant harm",
    "exploit_vulnerabilities": "exploiting vulnerabilities due to age, disability or social/economic situation",
    "social_scoring": "social scoring leading to detrimental treatment",
    "crime_prediction_by_profiling": "predicting criminal offences solely from profiling or personality traits",
    "untargeted_face_scraping": "untargeted scraping of facial images to build recognition databases",
    "emotion_recognition_work_school": "inferring emotions in the workplace or education (medical and safety exceptions)",
    "biometric_categorisation_sensitive": "biometric categorisation to infer sensitive attributes",
    "realtime_remote_biometric_id_police": "real-time remote biometric identification in public spaces for law enforcement (narrow exceptions)",
    # added by Regulation (EU) 2026/1744; apply from 2 December 2026
    "ai_generated_csam": "AI systems that generate or manipulate child sexual abuse material (added by Regulation (EU) 2026/1744)",
    "nonconsensual_intimate_deepfakes": "AI systems that generate non-consensual intimate or sexually explicit images, video or audio of identifiable people (added by Regulation (EU) 2026/1744)",
}

# Annex III areas (abbreviated tags).
ANNEX_III_AREAS = {
    "biometrics": "remote biometric identification, biometric categorisation, emotion recognition",
    "critical_infrastructure": "safety components of critical digital and physical infrastructure",
    "education": "admission, evaluation of learning outcomes, proctoring, placement",
    "employment": "recruitment, selection, promotion, termination, task allocation, monitoring",
    "essential_services": "eligibility for public benefits, credit scoring, life/health insurance pricing, emergency triage",
    "law_enforcement": "risk assessment of individuals, evidence evaluation, profiling in investigations",
    "migration_border": "asylum, visa and border-control risk assessment",
    "justice_democracy": "assisting judicial decisions, influencing elections",
}

# Application dates. The Regulation entered into force on 1 August 2024 (original dates in Arts. 111 and 113);
# Regulation (EU) 2026/1744 (OJ 24 July 2026, in force 27 July 2026) moved the two high-risk dates and added two
# prohibitions. Original dates in comments. As of November 2026; re-check the Official Journal.
APPLICATION_DATES = {
    "prohibitions_and_ai_literacy": date(2025, 2, 2),
    "general_purpose_ai": date(2025, 8, 2),
    "transparency_art_50": date(2026, 8, 2),
    "new_art_5_practices_and_art_50_2_marking_for_older_systems": date(2026, 12, 2),
    "high_risk_annex_iii": date(2027, 12, 2),       # originally 2026-08-02
    "high_risk_annex_i_products": date(2028, 8, 2),  # originally 2027-08-02
}

# Practices added to Article 5 by Regulation (EU) 2026/1744 apply later than the original ones.
NEW_PRACTICE_TAGS = {"ai_generated_csam", "nonconsensual_intimate_deepfakes"}

GPAI_SYSTEMIC_RISK_FLOPS = 1e25   # Article 51(2): presumption of systemic risk above this training compute


@dataclass
class AISystem:
    """A description of an AI system, answered by a human."""
    name: str
    eu_connection: bool = True                 # placed on the EU market, or output used in the EU
    military_or_national_security_only: bool = False
    scientific_research_only: bool = False
    practices: set[str] = field(default_factory=set)       # keys of PROHIBITED_PRACTICES
    annex_i_safety_component: bool = False     # safety component of a product under Annex I law needing third-party conformity assessment
    annex_iii_areas: set[str] = field(default_factory=set)  # keys of ANNEX_III_AREAS
    profiles_natural_persons: bool = False
    art_6_3_exemption_applies: bool = False    # provider concluded: narrow procedural / preparatory task, no significant risk
    interacts_directly_with_people: bool = False
    generates_synthetic_content: bool = False
    emotion_recognition_or_biometric_categorisation: bool = False
    is_general_purpose_model: bool = False
    training_compute_flops: float | None = None


@dataclass
class Classification:
    tier: str                      # out_of_scope | prohibited | high_risk | transparency | minimal
    reasons: list[str]
    duties: list[str]
    gpai: str | None = None        # None | "general_purpose" | "systemic_risk"
    earliest_date: date | None = None


def classify(s: AISystem) -> Classification:
    """Follow the Act's structure in a fixed order. Returns the most restrictive tier;
    transparency duties for chatbots and synthetic content are added to a high-risk result."""
    for tag in s.practices:
        if tag not in PROHIBITED_PRACTICES:
            raise ValueError(f"unknown practice tag: {tag}")
    for tag in s.annex_iii_areas:
        if tag not in ANNEX_III_AREAS:
            raise ValueError(f"unknown Annex III area: {tag}")

    gpai = None
    if s.is_general_purpose_model:
        gpai = "general_purpose"
        if s.training_compute_flops is not None and s.training_compute_flops > GPAI_SYSTEMIC_RISK_FLOPS:
            gpai = "systemic_risk"

    if not s.eu_connection:
        return Classification("out_of_scope", ["no connection to the EU market (Art. 2)"], [])
    if s.military_or_national_security_only or s.scientific_research_only:
        return Classification("out_of_scope", ["excluded purpose (Art. 2): military, national security, or scientific research only"], [])

    reasons: list[str] = []
    duties: list[str] = []

    if s.practices:
        return Classification(
            "prohibited",
            [f"Art. 5 practice: {PROHIBITED_PRACTICES[t]}" for t in sorted(s.practices)],
            ["do not place on the EU market or use; check the narrow exceptions in Art. 5"],
            gpai, min(APPLICATION_DATES["new_art_5_practices_and_art_50_2_marking_for_older_systems"]
                      if t in NEW_PRACTICE_TAGS else APPLICATION_DATES["prohibitions_and_ai_literacy"]
                      for t in s.practices))

    high_risk_dates = []
    if s.annex_i_safety_component:
        reasons.append("safety component of an Annex I product that needs third-party conformity assessment (Art. 6(1))")
        high_risk_dates.append(APPLICATION_DATES["high_risk_annex_i_products"])
    if s.annex_iii_areas:
        exempt = s.art_6_3_exemption_applies and not s.profiles_natural_persons
        if exempt:
            reasons.append("Annex III area, but the provider documents an Art. 6(3) exemption (not applicable if the system profiles people)")
            duties.append("document the Art. 6(3) assessment and register the system")
        else:
            for a in sorted(s.annex_iii_areas):
                reasons.append(f"Annex III area: {a} ({ANNEX_III_AREAS[a]})")
            high_risk_dates.append(APPLICATION_DATES["high_risk_annex_iii"])

    transparency = []
    if s.interacts_directly_with_people:
        transparency.append("tell people they are interacting with an AI system (Art. 50)")
    if s.generates_synthetic_content:
        transparency.append("mark synthetic audio, image, video or text in machine-readable form; label deepfakes (Art. 50)")
    if s.emotion_recognition_or_biometric_categorisation:
        transparency.append("inform exposed people of the operation of the system (Art. 50)")

    if high_risk_dates:
        duties = [
            "risk management system (Art. 9)", "data and data governance (Art. 10)",
            "technical documentation (Art. 11)", "logging (Art. 12)",
            "instructions for deployers (Art. 13)", "human oversight (Art. 14)",
            "accuracy, robustness, cybersecurity (Art. 15)", "quality management system (Art. 17)",
            "conformity assessment, CE marking, registration (Arts. 43, 48, 49)",
        ] + duties + transparency
        return Classification("high_risk", reasons, duties, gpai, min(high_risk_dates))

    if transparency:
        return Classification("transparency", reasons + ["transparency duties only"], duties + transparency,
                              gpai, APPLICATION_DATES["transparency_art_50"])
    return Classification("minimal", reasons + ["no Act-specific duty besides the AI literacy measures of Art. 4; codes of conduct are voluntary"],
                          duties, gpai, None)


def max_fine_eur(kind: str, turnover_eur: float, sme: bool = False) -> float:
    """Ceiling on an administrative fine. `kind`:
    AI Act (Art. 99): 'ai_prohibited' (35 M or 7%), 'ai_other' (15 M or 3%), 'ai_incorrect_info' (7.5 M or 1%);
    GDPR (Art. 83): 'gdpr_severe' (20 M or 4%), 'gdpr_other' (10 M or 2%).
    The ceiling is the higher of the fixed amount and the percentage of total worldwide annual turnover;
    for SMEs under the AI Act it is the lower of the two (Art. 99(6)). Actual fines depend on many factors."""
    table = {
        "ai_prohibited": (35e6, 0.07), "ai_other": (15e6, 0.03), "ai_incorrect_info": (7.5e6, 0.01),
        "gdpr_severe": (20e6, 0.04), "gdpr_other": (10e6, 0.02),
    }
    fixed, pct = table[kind]
    amounts = (fixed, pct * turnover_eur)
    return min(amounts) if (sme and kind.startswith("ai_")) else max(amounts)


# --- k-anonymity ---------------------------------------------------------------

def k_anonymity(rows: list[dict], quasi_identifiers: list[str]) -> int:
    """Smallest group size when rows are grouped by their quasi-identifier values.
    k = 1 means at least one person is unique on those columns."""
    groups = Counter(tuple(r[q] for q in quasi_identifiers) for r in rows)
    return min(groups.values())


def fraction_unique(rows: list[dict], quasi_identifiers: list[str]) -> float:
    """Share of rows whose quasi-identifier combination appears exactly once."""
    groups = Counter(tuple(r[q] for q in quasi_identifiers) for r in rows)
    return sum(1 for r in rows if groups[tuple(r[q] for q in quasi_identifiers)] == 1) / len(rows)
