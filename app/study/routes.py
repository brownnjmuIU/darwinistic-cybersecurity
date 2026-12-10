"""
Study API. The page calls these in order:

  POST /api/study/start    {prolific_pid, study_id, session_id}  -> sid, group
  POST /api/study/profile  {sid, profile}                         -> starting risk
  GET  /api/study/next     ?sid=                                   -> next card, or the next phase
  POST /api/study/answer   {sid, card_id, answer, confidence, rt_ms}
  GET  /api/study/report   ?sid=&view=feedback|final
  POST /api/study/finish   {sid}                                   -> completion link
  GET  /api/study/audit    ?sid=                                   -> every logged step
  GET  /api/evidence                                               -> registry and cards
  GET  /api/admin/export   ?token=                                 -> all answers as CSV

Groups (random, balanced): control gets no feedback between the tests,
feedback gets the result without explanations, explained gets everything.
Every group sees the full report at the very end.
"""

from __future__ import annotations

import csv
import io
import os
import random

from fastapi import APIRouter, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from ..llm import active_backend, reason
from . import model as M
from . import store as S

router = APIRouter()
GROUPS = ["control", "feedback", "explained"]


def _session(sid: str) -> dict:
    s = S.get_session(sid)
    if not s:
        raise HTTPException(404, "unknown session")
    return s


def _public_card(card: dict, phase: str, pos: int, total: int) -> dict:
    keep = ("id", "channel", "situation")
    return {"phase": phase, "position": pos, "total": total,
            "card": {k: card[k] for k in keep}}


def _learner(s: dict, ans: list[dict]) -> M.Learner:
    return M.replay(s["profile"], S.population(exclude_sid=s["sid"]), ans)


# ---------------------------------------------------------------- start ----

class Start(BaseModel):
    prolific_pid: str | None = None
    study_id: str | None = None
    session_id: str | None = None


@router.post("/api/study/start")
def start(body: Start) -> dict:
    counts = S.group_counts()
    fewest = min(counts.get(g, 0) for g in GROUPS)
    group = random.choice([g for g in GROUPS if counts.get(g, 0) == fewest])
    sid = S.new_session(group, body.model_dump())
    S.log(sid, "input", "session_started",
          {"group": group, "group_rule": "random among the groups with the fewest participants"})
    return {"sid": sid, "group": group}


class Profile(BaseModel):
    sid: str
    profile: dict


@router.post("/api/study/profile")
def profile(body: Profile) -> dict:
    s = _session(body.sid)
    try:
        prof = M.validate_profile(body.profile)
    except (ValueError, TypeError) as e:
        raise HTTPException(400, str(e))
    rng = random.Random(body.sid)
    legit = [c["id"] for c in M.PRE_LEGIT]
    rng.shuffle(legit)
    slots = ["P"] * M.N_PRE_PHISH + legit
    rng.shuffle(slots)
    S.set_session(body.sid, profile=prof, pre_plan=slots, phase="pre")
    S.log(body.sid, "input", "profile", prof)
    risk = M.risk_score(prof)
    S.log(body.sid, "throughput", "starting_risk", risk)
    L = M.Learner(prof, S.population(exclude_sid=body.sid))
    priors = {t: L.layers[t]["literature"]["mean"] for t in M.TECHNIQUES}
    S.log(body.sid, "throughput", "literature_priors",
          {t: L.layers[t]["literature"] for t in M.TECHNIQUES})
    top = max(priors, key=priors.get)
    prompt = (f"A {prof['role'] or 'worker'} in {prof['industry']} with {prof['public_info']} public "
              f"information. Published studies suggest the persuasion technique '{top}' is most likely "
              f"to work on them. In two sentences, explain why that could be, for a security awareness study.")
    fallback = (f"For a person with this profile, the published studies point to '{top}' "
                f"as the most likely tactic to work, before we have seen any of their answers.")
    text = reason(prompt, fallback)
    S.log(body.sid, "throughput", "llm_reasoning",
          {"backend": active_backend(), "prompt": prompt, "reply": text,
           "note": "Explanation only. It does not change any number."})
    return {"ok": True}


# ---------------------------------------------------------------- cards ----

@router.get("/api/study/next")
def next_card(sid: str) -> dict:
    s = _session(sid)
    ans = S.answers(sid)
    if s["phase"] == "pre":
        done = [a for a in ans if a["phase"] == "pre"]
        plan = s["pre_plan"]
        if len(done) >= len(plan):
            S.set_session(sid, phase="feedback")
            return {"phase": "feedback", "group": s["group"]}
        if s["pending_card"]:
            return _public_card(M.CARDS[s["pending_card"]], "pre", len(done) + 1, len(plan))
        slot = plan[len(done)]
        if slot != "P":
            cid = slot
        else:
            used = {a["card_id"] for a in done}
            avail = [c for c in M.PRE_PHISH if c["id"] not in used]
            techs = sorted({c["technique"] for c in avail})
            L = _learner(s, ans)
            rng = random.Random(f"{sid}-{len(done)}")
            pick, draws = L.choose(techs, rng)
            options = [c for c in avail if c["technique"] == pick]
            fam_seen = sum(1 for a in done if a["is_phish"] and a["sender"] == "familiar")
            unk_seen = sum(1 for a in done if a["is_phish"] and a["sender"] == "unknown")
            want = "familiar" if fam_seen <= unk_seen else "unknown"
            options.sort(key=lambda c: c["sender"] != want)
            cid = options[0]["id"]
            S.log(sid, "throughput", "rl_choice", {
                "rule": "Thompson sampling: one random draw from each technique's current belief; "
                        "the highest draw is tested next",
                "draws": {k: round(x, 3) for k, x in draws.items()},
                "beliefs": {t: round(L.mean(t), 3) for t in techs},
                "picked": pick, "card": cid,
                "sender_rule": f"alternate familiar and unknown senders; this time {want}"})
        S.set_session(sid, pending_card=cid)
        return _public_card(M.CARDS[cid], "pre", len(done) + 1, len(plan))
    if s["phase"] == "post":
        done = [a for a in ans if a["phase"] == "post"]
        order = [c["id"] for c in M.POST_CARDS]
        random.Random(f"{sid}-post").shuffle(order)
        if len(done) >= len(order):
            S.set_session(sid, phase="done")
            return {"phase": "done"}
        cid = order[len(done)]
        S.set_session(sid, pending_card=cid)
        return _public_card(M.CARDS[cid], "post", len(done) + 1, len(order))
    return {"phase": s["phase"], "group": s["group"]}


class Answer(BaseModel):
    sid: str
    card_id: str
    answer: str
    confidence: int
    rt_ms: int | None = None


@router.post("/api/study/answer")
def answer(body: Answer) -> dict:
    s = _session(body.sid)
    if s["phase"] not in ("pre", "post") or s["pending_card"] != body.card_id:
        raise HTTPException(409, "this card is not the one waiting for an answer")
    if body.answer not in ("safe", "suspicious") or not 50 <= body.confidence <= 100:
        raise HTTPException(400, "answer must be safe or suspicious; confidence 50 to 100")
    c = M.CARDS[body.card_id]
    pos = len([a for a in S.answers(body.sid) if a["phase"] == s["phase"]]) + 1
    S.add_response(body.sid, phase=s["phase"], position=pos, card_id=c["id"],
                   is_phish=c["is_phish"], technique=c["technique"], sender=c["sender"],
                   channel=c["channel"], answer=body.answer, confidence=body.confidence,
                   rt_ms=body.rt_ms)
    S.set_session(body.sid, pending_card=None)
    if s["phase"] == "pre" and c["is_phish"]:
        S.log(body.sid, "throughput", "rl_update", {
            "technique": c["technique"], "fooled": body.answer == "safe",
            "rule": "fooled adds 1 to the 'works' count, spotted adds 1 to the 'fails' count"})
    return {"ok": True}


# --------------------------------------------------------------- output ----

@router.get("/api/study/report")
def report(sid: str, view: str = "final") -> dict:
    s = _session(sid)
    ans = S.answers(sid)
    if not s["profile"] or not [a for a in ans if a["phase"] == "pre"]:
        raise HTTPException(409, "finish the before test first")
    L = _learner(s, ans)
    rep = M.build_report(s["profile"], L, ans)
    fb = M.interpretation_fallback(rep)
    prompt = ("Rewrite this phishing awareness result for the participant in three plain sentences. "
              "Use only the numbers given and do not add any new advice: " + fb)
    text = reason(prompt, fb)
    S.log(sid, "output", f"report_{view}", {"report": rep, "llm_interpretation": text,
                                            "backend": active_backend()})
    rep["interpretation"] = text
    rep["group"] = s["group"]
    if view == "feedback":
        if s["group"] == "control":
            return {"group": "control"}
        if s["group"] == "feedback":
            return {"group": "feedback", "level": rep["level"], "weak_spots": rep["weak_spots"],
                    "training": {"label": rep["training"]["label"]}}
        return rep
    return rep


class Finish(BaseModel):
    sid: str


@router.post("/api/study/continue")
def continue_to_post(body: Finish) -> dict:
    s = _session(body.sid)
    if s["phase"] == "feedback":
        S.set_session(body.sid, phase="post")
    return {"ok": True}


@router.post("/api/study/finish")
def finish(body: Finish) -> dict:
    from datetime import datetime, timezone
    s = _session(body.sid)
    if s["phase"] != "done":
        raise HTTPException(409, "the study is not finished yet")
    S.set_session(body.sid, completed_at=datetime.now(timezone.utc))
    code = os.getenv("PROLIFIC_COMPLETION_CODE")
    url = f"https://app.prolific.com/submissions/complete?cc={code}" if code else None
    return {"completion_url": url, "code": code}


@router.get("/api/study/audit")
def audit(sid: str) -> list[dict]:
    _session(sid)
    return S.audit(sid)


@router.get("/api/evidence")
def evidence() -> dict:
    return {"registry": M.REGISTRY, "techniques": M.SCENARIOS["techniques"],
            "cards": M.SCENARIOS["cards"], "about_cards": M.SCENARIOS["_about"]}


@router.get("/api/admin/export")
def export(token: str) -> PlainTextResponse:
    want = os.getenv("ADMIN_TOKEN")
    if not want or token != want:
        raise HTTPException(403, "set ADMIN_TOKEN on the server and pass it as ?token=")
    rows = S.export_rows()
    buf = io.StringIO()
    if rows:
        w = csv.DictWriter(buf, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return PlainTextResponse(buf.getvalue(), media_type="text/csv")
