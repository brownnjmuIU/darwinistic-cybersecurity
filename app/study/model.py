"""
The study's model: Input -> Throughput -> Output, every step traceable.

INPUT (no LLM)
  evidence.json   every number, with its source
  scenarios.json  situation cards written by the team
  the profile     structured form fields from the participant

THROUGHPUT
  risk_score()    base rate x published relative risks -> a starting chance,
                  with one line per factor saying where it came from
  priors()        a starting estimate per persuasion technique, built the same way
  Learner         a Bayesian bandit (Thompson sampling). It starts from the
                  literature, adds what past participants taught it, then learns
                  from this person's own answers, and picks the next technique to
                  test. Each pick is logged with the samples that decided it.

OUTPUT
  build_report()  risk level, weak spots, factor table, literature vs learned,
                  a training type chosen by written rules. The LLM may only
                  rephrase this report; it cannot change a number.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

_DIR = Path(__file__).parent
REGISTRY = json.loads((_DIR / "evidence.json").read_text())
SCENARIOS = json.loads((_DIR / "scenarios.json").read_text())

P = {p["id"]: p for p in REGISTRY["parameters"]}
CARDS = {c["id"]: c for c in SCENARIOS["cards"]}
TECHNIQUES = list(SCENARIOS["techniques"])
TRAININGS = {t["id"]: t for t in REGISTRY["trainings"]}

PRE_PHISH = [c for c in SCENARIOS["cards"] if c["set"] == "pre" and c["is_phish"]]
PRE_LEGIT = [c for c in SCENARIOS["cards"] if c["set"] == "pre" and not c["is_phish"]]
POST_CARDS = [c for c in SCENARIOS["cards"] if c["set"] == "post"]
N_PRE_PHISH = 6  # adaptive slots in the before test


def v(pid: str):
    return P[pid]["value"]


def _cite(pid: str) -> str:
    return P[pid]["source"]


# ---------------------------------------------------------------- input ----

PROFILE_FIELDS = {
    "role": None,  # free choice from a list on the page; not used in the score
    "industry": {"finance", "other"},
    "public_info": {"low", "medium", "high"},
    "training": {"none", "email_or_annual", "embedded", "game", "mindfulness"},
    "warning_tool": {"yes", "no", "not_sure"},
    "curiosity": {1, 2, 3, 4, 5},
    "risk_taking": {1, 2, 3, 4, 5},
    "confidence": {1, 2, 3, 4, 5},
}


def validate_profile(raw: dict) -> dict:
    out = {}
    for key, allowed in PROFILE_FIELDS.items():
        val = raw.get(key)
        if key in ("curiosity", "risk_taking", "confidence"):
            val = int(val)
        if allowed is not None and val not in allowed:
            raise ValueError(f"{key} must be one of {sorted(allowed, key=str)}")
        if allowed is None:
            val = str(val or "")[:60]
        out[key] = val
    return out


# ----------------------------------------------------------- throughput ----

def _profile_factors(profile: dict) -> list[dict]:
    """The published relative risks that apply to this person, in order."""
    f = []
    if profile["public_info"] == "high":
        f.append({"id": "rr_personalization", "multiplier": v("rr_personalization")})
    if profile["training"] in ("embedded", "game", "mindfulness"):
        f.append({"id": "rr_training", "multiplier": v("rr_training")})
    elif profile["training"] == "email_or_annual":
        f.append({"id": "rr_email_training", "multiplier": v("rr_email_training")})
    if profile["warning_tool"] == "yes":
        f.append({"id": "rr_warning_tool", "multiplier": v("rr_warning_tool")})
    for x in f:
        x["label"] = P[x["id"]]["label"]
        x["source"] = _cite(x["id"])
    return f


def _cap(p: float) -> tuple[float, bool]:
    cap = v("probability_cap")
    return (min(p, cap), p > cap)


def risk_score(profile: dict) -> dict:
    """Starting chance this person falls for an ordinary phishing message."""
    p = v("base_rate")
    steps = [{"id": "base_rate", "label": P["base_rate"]["label"], "multiplier": None,
              "value_after": p, "source": _cite("base_rate")}]
    for f in _profile_factors(profile):
        p *= f["multiplier"]
        steps.append({**f, "value_after": p})
    p, capped = _cap(p)
    notes = [{"id": pid, "label": P[pid]["label"], "source": _cite(pid),
              "your_answer": profile[key]}
             for pid, key in (("curiosity", "curiosity"),)]
    return {"chance": p, "capped": capped, "steps": steps,
            "shown_not_scored": notes}


def technique_prior(profile: dict, technique: str) -> dict:
    """Starting estimate for one technique, with every step written down."""
    # The 21% field average mixes messages with and without a tactic. Split it
    # so the tactic risk is applied once:  avg = (1-s)*p0 + s*(rr*p0)
    s, rr = v("share_with_tactic"), v("rr_tactic")
    p_none = v("base_rate") / ((1 - s) + s * rr)
    steps = [{"what": f"Field average ({round(v('base_rate')*100)}%) split into messages without a tactic "
                      f"({round(p_none*100)}%) and with one ({round(p_none*rr*100)}%), assuming "
                      f"{round(s*100)}% of field messages used one",
              "multiplier": None,
              "source": f"{_cite('base_rate')}; {_cite('rr_tactic')}; share is our assumption"}]
    if technique in v("effective_techniques")["effective"]:
        p = p_none * rr
        steps.append({"what": f"'{technique}' raised responses in a field experiment, "
                              f"so it starts from the 'with a tactic' value",
                      "multiplier": rr, "source": _cite("effective_techniques")})
    else:
        p = p_none
        steps.append({"what": f"'{technique}' did not raise responses in that experiment, "
                              f"so it starts from the 'without a tactic' value",
                      "multiplier": 1.0, "source": _cite("effective_techniques")})
    ind = "finance" if profile["industry"] == "finance" else "other"
    if technique in v("industry_shift")[ind]:
        p *= v("industry_shift_size")
        steps.append({"what": f"Works better in {ind} organizations "
                              f"({_cite('industry_shift')}); size of the shift is our assumption",
                      "multiplier": v("industry_shift_size"),
                      "source": f"{_cite('industry_shift')}; {_cite('industry_shift_size')}"})
    for f in _profile_factors(profile):
        p *= f["multiplier"]
        steps.append({"what": f["label"], "multiplier": f["multiplier"], "source": f["source"]})
    p, capped = _cap(p)
    if capped:
        steps.append({"what": "Capped, because published risks were not designed to be multiplied together",
                      "multiplier": None, "source": _cite("probability_cap")})
    return {"mean": p, "steps": steps}


class Learner:
    """
    Bayesian bandit over persuasion techniques, one Beta distribution each.

    Layer 1 (literature): mean from technique_prior(), strength prior_strength.
    Layer 2 (population): what all earlier participants' answers showed,
                          weighted so it never exceeds population_weight_cap.
    Layer 3 (this person): +1 'fooled' or +1 'not fooled' per before test card.
    """

    def __init__(self, profile: dict, population: dict[str, tuple[int, int]]):
        k = v("prior_strength")
        cap = v("population_weight_cap")
        self.layers = {}
        for t in TECHNIQUES:
            pr = technique_prior(profile, t)
            a, b = pr["mean"] * k, (1 - pr["mean"]) * k
            fooled, total = population.get(t, (0, 0))
            w = min(1.0, cap / total) if total else 0.0
            pa, pb = a + w * fooled, b + w * (total - fooled)
            self.layers[t] = {
                "literature": {"a": a, "b": b, "mean": a / (a + b), "steps": pr["steps"]},
                "population": {"a": pa, "b": pb, "mean": pa / (pa + pb),
                               "participants_answers": total, "weight": w},
                "personal": {"a": pa, "b": pb, "fooled": 0, "seen": 0},
            }

    def observe(self, technique: str, fooled: bool) -> None:
        L = self.layers[technique]["personal"]
        L["seen"] += 1
        L["fooled"] += int(fooled)
        if fooled:
            L["a"] += 1
        else:
            L["b"] += 1

    def mean(self, technique: str) -> float:
        L = self.layers[technique]["personal"]
        return L["a"] / (L["a"] + L["b"])

    def choose(self, available: list[str], rng: random.Random) -> tuple[str, dict]:
        """Thompson sampling: draw once from each technique's belief, test the highest."""
        draws = {}
        for t in available:
            L = self.layers[t]["personal"]
            draws[t] = rng.betavariate(L["a"], L["b"])
        pick = max(draws, key=draws.get)
        return pick, draws

    def summary(self) -> list[dict]:
        rows = []
        for t in TECHNIQUES:
            L = self.layers[t]
            rows.append({
                "technique": t,
                "describes": SCENARIOS["techniques"][t],
                "literature": round(L["literature"]["mean"], 3),
                "all_participants": round(L["population"]["mean"], 3),
                "participants_answers": L["population"]["participants_answers"],
                "you": round(self.mean(t), 3),
                "your_cards": L["personal"]["seen"],
                "your_fooled": L["personal"]["fooled"],
                "literature_steps": L["literature"]["steps"],
            })
        return rows


def replay(profile: dict, population: dict, answers: list[dict]) -> Learner:
    """Rebuild the learner from stored answers, so nothing lives only in memory."""
    L = Learner(profile, population)
    for a in answers:
        if a["phase"] == "pre" and a["is_phish"]:
            L.observe(a["technique"], a["answer"] == "safe")
    return L


# --------------------------------------------------------------- output ----

def metrics(answers: list[dict]) -> dict:
    """Outcome measures used by the published studies (see the evidence page)."""
    phish = [a for a in answers if a["is_phish"]]
    legit = [a for a in answers if not a["is_phish"]]
    correct = [(a["answer"] == "suspicious") == bool(a["is_phish"]) for a in answers]

    def rate(xs, cond):
        return round(sum(cond(x) for x in xs) / len(xs), 3) if xs else None

    acc = sum(correct) / len(correct) if correct else None
    conf = sum(a["confidence"] for a in answers) / len(answers) / 100 if answers else None
    fam = [a for a in phish if a["sender"] == "familiar"]
    unk = [a for a in phish if a["sender"] == "unknown"]
    return {
        "cards": len(answers),
        "fooled_rate": rate(phish, lambda a: a["answer"] == "safe"),
        "false_alarm_rate": rate(legit, lambda a: a["answer"] == "suspicious"),
        "accuracy": round(acc, 3) if acc is not None else None,
        "mean_confidence": round(conf, 3) if conf is not None else None,
        "overconfidence": round(conf - acc, 3) if answers else None,
        "fooled_familiar": rate(fam, lambda a: a["answer"] == "safe"),
        "fooled_unknown": rate(unk, lambda a: a["answer"] == "safe"),
    }


def _level(p: float) -> str:
    cut = v("risk_levels")
    return "low" if p < cut["low_below"] else "high" if p >= cut["high_from"] else "moderate"


def choose_training(m: dict) -> dict:
    """Written rules, each tied to the study that supports it."""
    if m["overconfidence"] is not None and m["overconfidence"] > 0.15:
        t, why = "mindfulness", ("Your confidence was well above your accuracy. Mindfulness training "
                                 "helped most for people who were already confident (Jensen et al. 2017).")
    elif (m["fooled_familiar"] or 0) > (m["fooled_unknown"] or 0):
        t, why = "embedded", ("Messages that seemed to come from people you know fooled you more often. "
                              "Short training right after a mistake teaches the exact cue you missed "
                              "(Kumaraguru et al. 2010).")
    else:
        t, why = "game", ("Practice across many kinds of messages builds general skill. Game based training "
                          "changed real behavior over six months (Silic and Lowry 2020).")
    return {"id": t, "label": TRAININGS[t]["label"], "source": TRAININGS[t]["source"], "rule": why}


def build_report(profile: dict, learner: Learner, answers: list[dict]) -> dict:
    rows = learner.summary()
    overall = sum(r["you"] for r in rows) / len(rows)
    top = sorted(rows, key=lambda r: r["you"], reverse=True)[:2]
    pre = [a for a in answers if a["phase"] == "pre"]
    post = [a for a in answers if a["phase"] == "post"]
    m_pre, m_post = metrics(pre), metrics(post)
    seen = sum(r["your_cards"] for r in rows)
    prior_w = v("prior_strength")
    return {
        "level": _level(overall),
        "estimated_chance": round(overall, 3),
        "level_rule": P["risk_levels"]["value"],
        "weak_spots": [{"technique": r["technique"], "describes": r["describes"],
                        "chance": r["you"], "tested": r["your_cards"] > 0} for r in top],
        "starting_risk": risk_score(profile),
        "techniques": rows,
        "how_much_is_you": (f"Your estimates started from the literature and from earlier participants, "
                            f"then moved with your {seen} answers to phishing cards. Each technique's "
                            f"starting belief counts as about {prior_w} imagined answers, so a few real "
                            f"answers already shift it noticeably."),
        "before_test": m_pre,
        "after_test": m_post if post else None,
        "training": choose_training(m_pre),
    }


def interpretation_fallback(report: dict) -> str:
    w = " and ".join(s["technique"].replace("_", " ") for s in report["weak_spots"])
    m = report["before_test"]
    return (f"Your estimated risk is {report['level']} ({round(report['estimated_chance'] * 100)}%). "
            f"The tactics most likely to work on you were {w}. In the before test you marked "
            f"{round((m['fooled_rate'] or 0) * 100)}% of the scam cards as safe. "
            f"We suggest: {report['training']['label'].lower()}.")
