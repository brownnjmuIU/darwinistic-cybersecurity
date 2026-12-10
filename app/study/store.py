"""
Where study data lives.

On Render, set DATABASE_URL to the Render Postgres internal URL and every
session, answer and logged step is saved there. Without it (on a laptop) the
same tables go into a local SQLite file, study.db, so nothing needs setting up.

Tables
  sessions   one row per participant: group, profile, Prolific IDs, progress
  responses  one row per card answered
  events     the audit log: every model step and LLM call, with its inputs
"""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone

from sqlalchemy import (Boolean, Column, DateTime, Integer, MetaData, String,
                        Table, Text, create_engine, func, insert, select, update)

_url = os.getenv("DATABASE_URL", "sqlite:///study.db")
# Render gives postgresql://... (or the older postgres://...). Name the driver
# explicitly, because newer SQLAlchemy versions default to a different one.
for prefix in ("postgres://", "postgresql://"):
    if _url.startswith(prefix):
        _url = "postgresql+psycopg2://" + _url[len(prefix):]
engine = create_engine(_url, pool_pre_ping=True, future=True)
meta = MetaData()


def _now():
    return datetime.now(timezone.utc)


sessions = Table(
    "study_sessions", meta,
    Column("sid", String(36), primary_key=True),
    Column("created_at", DateTime(timezone=True), default=_now),
    Column("group", String(20)),
    Column("prolific_pid", String(64)),
    Column("study_id", String(64)),
    Column("prolific_session_id", String(64)),
    Column("profile", Text),
    Column("pre_plan", Text),        # slot pattern for the before test
    Column("pending_card", String(8)),
    Column("phase", String(20)),     # consent, profile, pre, feedback, post, done
    Column("completed_at", DateTime(timezone=True)),
)

responses = Table(
    "study_responses", meta,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("sid", String(36), index=True),
    Column("created_at", DateTime(timezone=True), default=_now),
    Column("phase", String(10)),
    Column("position", Integer),
    Column("card_id", String(8)),
    Column("is_phish", Boolean),
    Column("technique", String(20)),
    Column("sender", String(10)),
    Column("channel", String(20)),
    Column("answer", String(12)),
    Column("confidence", Integer),
    Column("rt_ms", Integer),
)

events = Table(
    "study_events", meta,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("sid", String(36), index=True),
    Column("created_at", DateTime(timezone=True), default=_now),
    Column("stage", String(12)),     # input, throughput, output
    Column("step", String(40)),
    Column("data", Text),
)

meta.create_all(engine)


def new_session(group: str, pids: dict) -> str:
    sid = str(uuid.uuid4())
    with engine.begin() as c:
        c.execute(insert(sessions).values(
            sid=sid, group=group, phase="profile",
            prolific_pid=pids.get("prolific_pid"), study_id=pids.get("study_id"),
            prolific_session_id=pids.get("session_id")))
    return sid


def get_session(sid: str) -> dict | None:
    with engine.begin() as c:
        row = c.execute(select(sessions).where(sessions.c.sid == sid)).mappings().first()
    if not row:
        return None
    s = dict(row)
    s["profile"] = json.loads(s["profile"]) if s["profile"] else None
    s["pre_plan"] = json.loads(s["pre_plan"]) if s["pre_plan"] else None
    return s


def set_session(sid: str, **vals) -> None:
    for k in ("profile", "pre_plan"):
        if k in vals and vals[k] is not None:
            vals[k] = json.dumps(vals[k])
    with engine.begin() as c:
        c.execute(update(sessions).where(sessions.c.sid == sid).values(**vals))


def group_counts() -> dict[str, int]:
    with engine.begin() as c:
        rows = c.execute(select(sessions.c.group, func.count()).group_by(sessions.c.group)).all()
    return {g: n for g, n in rows}


def add_response(sid: str, **vals) -> None:
    with engine.begin() as c:
        c.execute(insert(responses).values(sid=sid, **vals))


def answers(sid: str) -> list[dict]:
    with engine.begin() as c:
        rows = c.execute(select(responses).where(responses.c.sid == sid)
                         .order_by(responses.c.id)).mappings().all()
    return [dict(r) for r in rows]


def population(exclude_sid: str | None = None) -> dict[str, tuple[int, int]]:
    """Fooled and total, per technique, over every earlier before test answer."""
    q = (select(responses.c.technique,
                func.sum((responses.c.answer == "safe").cast(Integer)),
                func.count())
         .where(responses.c.phase == "pre", responses.c.is_phish.is_(True))
         .group_by(responses.c.technique))
    if exclude_sid:
        q = q.where(responses.c.sid != exclude_sid)
    with engine.begin() as c:
        rows = c.execute(q).all()
    return {t: (int(f or 0), int(n)) for t, f, n in rows}


def log(sid: str, stage: str, step: str, data) -> None:
    with engine.begin() as c:
        c.execute(insert(events).values(sid=sid, stage=stage, step=step,
                                        data=json.dumps(data, default=str)))


def audit(sid: str) -> list[dict]:
    with engine.begin() as c:
        rows = c.execute(select(events).where(events.c.sid == sid)
                         .order_by(events.c.id)).mappings().all()
    return [{**dict(r), "data": json.loads(r["data"])} for r in rows]


def export_rows() -> list[dict]:
    """Every answer joined with its session, for analysis."""
    with engine.begin() as c:
        rows = c.execute(
            select(responses, sessions.c.group, sessions.c.prolific_pid,
                   sessions.c.profile, sessions.c.completed_at)
            .join(sessions, sessions.c.sid == responses.c.sid)
            .order_by(responses.c.sid, responses.c.id)).mappings().all()
    return [dict(r) for r in rows]
