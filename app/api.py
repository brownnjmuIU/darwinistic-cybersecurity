"""
FastAPI service.

  GET /                     -> the dashboard page
  GET /api/health           -> liveness + reasoning backend + whether a trained policy is loaded
  GET /api/run?n=5&seed=42&policy=baseline&defenses=none
                            -> run the simulation, return full traces as JSON
                               policy=learned uses the trained RL policy (if present)
                               defenses = none | people | process | technical | layered
  GET /api/defenses         -> the defense playbook plus the arms race results
  GET /learning_curve.png   -> the training chart, for the dashboard
  GET /arms_race.png, /tactic_shift.png -> the defense experiment charts

Start command (unchanged):
    uvicorn app.api:app --host 0.0.0.0 --port $PORT
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse

from .defenses import BUNDLES, playbook_matrix
from .study.routes import router as study_router

from .llm import active_backend
from .orchestrator import run_batch
from .rl import StrategyLearner
from .agents import (ReconnaissanceAgent, ProfilingAgent,
                     StrategyAgent, ContentPlanningAgent)
from .persona_generator import from_public_profile
from .models import PersonaCase

app = FastAPI(title="Darwinistic Cybersecurity — Workflow Simulator")
app.include_router(study_router)

_STATIC = Path(__file__).parent / "static"
_ROOT = Path(__file__).parent.parent

# Load the trained policy once at startup, if training has been run.
_LEARNER = StrategyLearner()
_POLICY_PATH = _ROOT / "learned_policy.json"
_HAS_POLICY = _POLICY_PATH.exists()
if _HAS_POLICY:
    _LEARNER.load(str(_POLICY_PATH))


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "backend": active_backend(), "has_policy": _HAS_POLICY}


@app.get("/api/run")
def api_run(n: int = 5, seed: int = 42, policy: str = "baseline",
            defenses: str = "none") -> JSONResponse:
    n = max(1, min(n, 25))  # keep the free tier happy
    if defenses not in BUNDLES:
        raise HTTPException(400, f"defenses must be one of {list(BUNDLES)}")
    defs = None if defenses == "none" else defenses
    if policy == "learned" and _HAS_POLICY:
        # deep-copy so serving never mutates the shared trained policy
        learner = copy.deepcopy(_LEARNER)
        cases = run_batch(n, seed=seed, learner=learner, epsilon=0.0,
                          defenses=defs)
    else:
        cases = run_batch(n, seed=seed, defenses=defs)
    return JSONResponse([c.model_dump(mode="json") for c in cases])


@app.get("/api/real")
def api_real(policy: str = "learned"):
    """The attacker applied to a small real (pseudonymized) sample. The
    Fixed/Learned choice changes the strategy, so the RL shows on real data.
    Planning only: no attack outcome is simulated for real people, no message
    text is generated, no one is contacted."""
    path = _ROOT / "real_profiles.json"
    if not path.exists():
        return JSONResponse([])
    out = []
    for d in json.load(open(path)):
        case = PersonaCase(persona=from_public_profile(**d))
        case = ReconnaissanceAgent().run(case)
        case = ProfilingAgent().run(case)
        case = StrategyAgent().run(case)
        channel = case.persona.present_on[0]
        if policy == "learned" and _HAS_POLICY:
            learned = _LEARNER.best_for(case.persona.role, channel)
            if learned:
                case.strategy.principle = learned
        case = ContentPlanningAgent().run(case)
        out.append({
            "code": case.persona.persona_id, "role": case.persona.role,
            "industry": case.persona.industry, "interests": case.persona.interests,
            "strategy": case.strategy.principle.value,
            "read": case.profile.susceptibility_hypothesis,
            "structure": [{"element": e.element, "lever": e.lever}
                          for e in case.message_plan.structure_elements],
            "defense": case.message_plan.defensive_annotation,
        })
    return JSONResponse(out)


@app.get("/api/defenses")
def api_defenses() -> JSONResponse:
    """The playbook and the precomputed arms race results (python arms_race.py)."""
    path = _ROOT / "arms_race_results.json"
    results = json.load(open(path)) if path.exists() else {}
    return JSONResponse({"playbook": playbook_matrix(), "arms_race": results})


@app.get("/arms_race.png")
def arms_race_png() -> FileResponse:
    return FileResponse(_ROOT / "arms_race.png")


@app.get("/tactic_shift.png")
def tactic_shift_png() -> FileResponse:
    return FileResponse(_ROOT / "tactic_shift.png")


@app.get("/learning_curve.png")
def curve() -> FileResponse:
    return FileResponse(_ROOT / "learning_curve.png")


@app.get("/")
def dashboard() -> FileResponse:
    return FileResponse(_STATIC / "dashboard.html")


@app.get("/study")
def study_page() -> FileResponse:
    """The participant facing study (Prolific links point here)."""
    return FileResponse(_STATIC / "study.html")


@app.get("/evidence")
def evidence_page() -> FileResponse:
    """Every number the study uses, with its source."""
    return FileResponse(_STATIC / "evidence.html")


@app.get("/audit")
def audit_page() -> FileResponse:
    """Every logged step behind one participant's report."""
    return FileResponse(_STATIC / "audit.html")
