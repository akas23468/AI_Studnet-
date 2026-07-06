"""
LearnPulse — AI Decision Intelligence Platform for Education & Lifelong Learning
---------------------------------------------------------------------------------
Four themed dashboards, one Flask API, one Groq-powered brain, an automatic
anonymous session (NO login/signup/passwords), a saved student profile, and
Feature 2 — AI Academic Performance Prediction.

WHAT CHANGED IN THIS VERSION
-----------------------------------------------------------------------------
All login/signup/password functionality has been removed, per request.
  - No /api/auth/register, /api/auth/login, /api/auth/logout, /api/auth/me
  - No users table, no password hashing, no email/phone identifiers
  - Every visitor is automatically given a private, cookie-based session id
    the first time they open the app (see get_session_id() below). There is
    nothing to type, remember, or lose — the profile and performance
    predictions saved under that session id are private to that browser.
  - The frontend no longer shows a login/register screen at all; it opens
    straight into the app.

Storage is still Supabase (Postgres), but the "profiles" and
"performance_predictions" tables are now keyed by this anonymous session id
(a text/UUID value) instead of a numeric users.id foreign key. If your
existing Supabase schema has `user_id` as an integer foreign key to a
`users` table, change that column to `text` (and drop the `users` table
and its foreign key constraint) before running this version — see the
updated supabase_schema.sql.

Pages served:
  The frontend is a SINGLE merged HTML file (index.html) containing the
  14-step profile wizard and the dashboard as two client-side "screens"
  swapped by JS — no server-side page redirects, no auth screen.
  Put that one file in the same folder as this app.py, named index.html.

  /            -> index.html

Profile endpoints:
  POST /api/profile         saves the 14-step form payload for this session
  GET  /api/profile-status  -> { profile_complete, completion_pct }

Data / AI endpoints:
  GET  /api/metrics     data for all 4 dashboards (used to build the ticker + charts)
  POST /api/chat        natural-language Q&A grounded in the data (RAG-lite)
  POST /api/insights    AI-generated insight cards + recommendations
  GET  /api/anomalies   rule-based detection of metrics moving sharply off baseline
  POST /api/predict     linear forecast + AI narration for one metric

Feature 2 — AI Academic Performance Prediction:
  POST /api/predict-performance
  GET  /api/predict-performance

Feature 3 — AI Study Planner (narration only; the day-by-day schedule
itself is built client-side so it renders instantly):
  POST /api/study-plan

Setup:
  1. Create a Supabase project (free tier is fine) at https://supabase.com
  2. In the Supabase SQL editor, run the (updated) supabase_schema.sql to
     create the profiles / performance_predictions tables, each with a
     `user_id text` column (no foreign key to a users table).
  3. pip install -r requirements.txt
  4. Copy .env.example to .env and fill in:
       SUPABASE_URL, SUPABASE_KEY  (Project Settings -> API)
       SECRET_KEY                 (any random string, for Flask sessions)
       GROQ_API_KEY                (for the AI chat/insights features)
  5. Save the combined frontend file as index.html next to this app.py
  6. python app.py
  7. Open http://localhost:5000
"""

import os
import uuid
from datetime import datetime

from dotenv import load_dotenv
from flask import Flask, jsonify, request, send_from_directory, session

from groq import Groq
from supabase import create_client, Client

# --------------------------------------------------------------------------
# Setup
# --------------------------------------------------------------------------
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
MODEL_NAME = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

if GROQ_API_KEY:
    groq_client = Groq(api_key=GROQ_API_KEY)
else:
    groq_client = None
    print("[WARN] GROQ_API_KEY not found. Add it to your .env file. "
          "Chat/insights/narration will return a placeholder message until then.")

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")  # use the service_role key (server-side only!)

if not SUPABASE_URL or not SUPABASE_KEY:
    raise RuntimeError(
        "SUPABASE_URL and/or SUPABASE_KEY are missing.\n"
        "  1. Copy .env.example to .env\n"
        "  2. Go to your Supabase project -> Project Settings -> API\n"
        "  3. Copy 'Project URL' into SUPABASE_URL\n"
        "  4. Copy the 'service_role' secret key into SUPABASE_KEY\n"
        "     (this key must stay server-side only — never send it to the browser)\n"
        "This used to fail silently and show up as a broken save/load — "
        "now it fails loudly at startup instead."
    )

supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

app = Flask(__name__, static_folder=".", static_url_path="")
app.secret_key = os.getenv("SECRET_KEY", "dev-secret-change-me-in-production")
# Local http dev: cookies marked Secure are dropped by browsers over plain
# http, which silently breaks "stay on my data" behavior. Keep this False for
# local dev; set SESSION_COOKIE_SECURE=true in your env once you're on https.
app.config["SESSION_COOKIE_SECURE"] = os.getenv("SESSION_COOKIE_SECURE", "false").lower() == "true"
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_HTTPONLY"] = True

ORG_NAME = "LearnPulse Learning Network"
APP_PAGE = "index.html"

PROFILE_CORE_FIELDS = [
    ("basic", "full_name"), ("basic", "email"), ("basic", "semester"), ("basic", "roll_number"),
    ("academic", "cgpa"),
    ("attendance", "overall_pct"),
    ("assignments", "avg_score"),
    ("coding_skills", "skill_level"),
    ("projects", "count"),
    ("career_goal", None),
    ("placement_readiness", "dsa"),
]

PERFORMANCE_PREDICTION_WEIGHTS = {
    "attendance": 0.15, "assignment": 0.15, "quiz": 0.10, "internal": 0.15,
    "prevgpa": 0.20, "coding": 0.10, "project": 0.10, "studyhours": 0.05,
}
PERFORMANCE_FACTOR_LABELS = {
    "attendance": "attendance", "assignment": "assignment scores", "quiz": "quiz performance",
    "internal": "internal marks", "prevgpa": "previous semester GPA", "coding": "coding activity",
    "project": "project completion", "studyhours": "daily study hours",
}
PERFORMANCE_REQUIRED_FIELDS = [
    "attendance_pct", "assignment_marks", "quiz_marks", "internal_marks",
    "previous_gpa", "coding_activity", "project_completion_pct", "study_hours",
]


# --------------------------------------------------------------------------
# Supabase-backed data access helpers
# --------------------------------------------------------------------------
def _sb_call(fn, error_context):
    """Run a Supabase query, turning any exception into a (None, error_str) pair
    instead of letting it bubble up as an unhandled 500 with no explanation."""
    try:
        res = fn()
        return res, None
    except Exception as exc:  # pragma: no cover - surfaced to caller
        return None, f"{error_context}: {exc}"


# --------------------------------------------------------------------------
# Anonymous session handling — NO login, NO signup, NO passwords.
# --------------------------------------------------------------------------
def get_session_id():
    """Every visitor gets a private, cookie-based session id automatically
    the first time they open the app. There's nothing to register or log
    into — this id is just a private bucket for their saved profile and
    performance predictions, tied to their browser cookie."""
    sid = session.get("sid")
    if not sid:
        sid = str(uuid.uuid4())
        session["sid"] = sid
    session.permanent = True
    return sid


# --------------------------------------------------------------------------
# Mock education data — 4 dashboards (stand-in for SIS / LMS / career-services /
# community-program data sources). Left in-memory/random on purpose; swap for
# a real `education_metrics` Supabase table + query whenever you're ready to
# go to production with real data.
# --------------------------------------------------------------------------
import random

random.seed(11)  # stable demo data across restarts


def _series(base, variance, days=14, trend=0.0):
    values = []
    v = base
    for _ in range(days):
        v += trend + random.uniform(-variance, variance)
        values.append(round(max(v, 0), 2))
    return values


EDU_DATA = {
    "student_performance": {
        "domain": "Student Performance & Learning Analytics",
        "metrics": {
            "avg_gpa": _series(3.1, 0.08, trend=0.005),
            "attendance_rate_pct": _series(89, 1.5, trend=-0.15),
            "dropout_risk_pct": _series(8, 0.8, trend=0.12),
            "assignment_completion_pct": _series(76, 2, trend=-0.3),
        },
        "notes": [
            "Grade 10 attendance has slipped 3 points since the last progress check.",
            "Dropout-risk flags are concentrated among students with 2+ failed courses.",
            "Assignment completion drops sharply on Mondays across all grade levels.",
        ],
    },
    "skills_career": {
        "domain": "Skills & Career Readiness",
        "metrics": {
            "certification_completion_pct": _series(54, 2, trend=0.4),
            "skill_gap_index": _series(31, 1.5, trend=-0.2),
            "job_placement_rate_pct": _series(67, 2, trend=0.3),
            "employer_satisfaction_pct": _series(81, 1, trend=0.1),
        },
        "notes": [
            "Data analytics and cloud-computing tracks have the longest employer waitlists.",
            "Skill-gap index is highest in written-communication and applied-statistics modules.",
            "Employer satisfaction is rising fastest for graduates of the apprenticeship pathway.",
        ],
    },
    "access_equity": {
        "domain": "Access & Equity in Education",
        "metrics": {
            "internet_access_pct": _series(74, 1.5, trend=0.3),
            "scholarship_disbursement_pct": _series(62, 2, trend=0.5),
            "enrollment_rate_pct": _series(91, 0.8, trend=0.05),
            "resource_equity_index": _series(58, 1.5, trend=0.25),
        },
        "notes": [
            "Rural districts report the lowest reliable-internet-access rate, near 55%.",
            "Scholarship disbursement backlog is largest for first-generation applicants.",
            "Resource-equity index is improving as the device-lending program expands.",
        ],
    },
    "lifelong_learning": {
        "domain": "Lifelong & Adult Learning",
        "metrics": {
            "adult_literacy_enrollment": _series(410, 15, trend=1.2),
            "online_course_completion_pct": _series(48, 2, trend=0.6),
            "community_center_usage_weekly": _series(260, 12, trend=0.8),
            "upskilling_participation_pct": _series(35, 2, trend=0.9),
        },
        "notes": [
            "Evening adult-literacy classes have a waitlist at 3 of 5 community centers.",
            "Online course completion is highest for short (under 4-hour) micro-courses.",
            "Upskilling participation is climbing fastest among workers aged 45+.",
        ],
    },
}

DOMAIN_KEYWORDS = {
    "student_performance": ["gpa", "grade", "attendance", "dropout", "assignment", "student performance", "classroom"],
    "skills_career": ["skill", "career", "certification", "job", "placement", "employer", "workforce"],
    "access_equity": ["access", "equity", "internet", "scholarship", "enrollment", "digital divide", "rural"],
    "lifelong_learning": ["adult", "lifelong", "literacy", "online course", "community center", "upskill"],
}

SYSTEM_PROMPT = (
    f"You are the AI assistant for {ORG_NAME}, an education and lifelong-learning "
    "decision-intelligence platform. You help teachers, school administrators, career-services "
    "staff, and community-program leaders understand learner data, spot patterns, and make "
    "well-informed decisions that improve learning outcomes and equitable access. Ground every "
    "answer strictly in the provided data snapshot, be concise and concrete, and cite specific "
    "numbers. When useful, propose 1-3 short, actionable recommendations. If the data doesn't "
    "cover the question, say so honestly instead of guessing."
)


def build_context_snapshot(domains=None):
    domains = domains or list(EDU_DATA.keys())
    lines = [f"Organization: {ORG_NAME}", f"Snapshot date: {datetime.now().strftime('%Y-%m-%d')}", ""]
    for key in domains:
        block = EDU_DATA[key]
        lines.append(f"## {block['domain']}")
        for metric, series in block["metrics"].items():
            latest, prev = series[-1], series[-2] if len(series) > 1 else series[-1]
            delta = round(latest - prev, 2)
            lines.append(f"- {metric}: latest={latest}, 7-day trend={series[-7:]}, day-over-day={delta:+}")
        for note in block["notes"]:
            lines.append(f"  note: {note}")
        lines.append("")
    return "\n".join(lines)


def relevant_domains(question: str):
    q = question.lower()
    hits = [d for d, kws in DOMAIN_KEYWORDS.items() if any(k in q for k in kws)]
    return hits or list(EDU_DATA.keys())


def call_groq(prompt, system_instruction=None):
    if not groq_client:
        return ("Groq API key not configured. Add GROQ_API_KEY to your .env file, then restart the server.")
    try:
        messages = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})
        response = groq_client.chat.completions.create(model=MODEL_NAME, messages=messages, temperature=0.4)
        return (response.choices[0].message.content or "").strip()
    except Exception as exc:  # pragma: no cover - surfaced to the UI
        return f"Error calling Groq API: {exc}"


def compute_completion(payload: dict):
    filled = 0
    for section, key in PROFILE_CORE_FIELDS:
        block = payload.get(section)
        if key is None:
            value = block
        elif isinstance(block, dict):
            value = block.get(key)
        else:
            value = None
        if value not in (None, "", []):
            filled += 1
    return round((filled / len(PROFILE_CORE_FIELDS)) * 100)


def _clamp(value, lo, hi):
    return max(lo, min(hi, value))


def compute_performance_prediction(inputs: dict):
    attendance = _clamp(float(inputs["attendance_pct"]), 0, 100)
    assignment = _clamp(float(inputs["assignment_marks"]), 0, 100)
    quiz = _clamp(float(inputs["quiz_marks"]), 0, 100)
    internal = _clamp(float(inputs["internal_marks"]), 0, 100)
    prevgpa = _clamp(float(inputs["previous_gpa"]), 0, 10)
    coding = _clamp(float(inputs["coding_activity"]), 0, 100)
    project = _clamp(float(inputs["project_completion_pct"]), 0, 100)
    studyhours = _clamp(float(inputs["study_hours"]), 0, 24)

    normalized = {
        "attendance": attendance, "assignment": assignment, "quiz": quiz, "internal": internal,
        "prevgpa": min(100.0, prevgpa * 10), "coding": coding, "project": project,
        "studyhours": min(100.0, (studyhours / 8) * 100),
    }
    contributions = {k: normalized[k] * w for k, w in PERFORMANCE_PREDICTION_WEIGHTS.items()}
    predicted_score = round(_clamp(sum(contributions.values()), 0, 100), 2)
    predicted_gpa = round(predicted_score / 10, 2)

    if predicted_score >= 85:
        tier = "Excellent"
    elif predicted_score >= 70:
        tier = "Good"
    elif predicted_score >= 55:
        tier = "Average"
    else:
        tier = "At Risk"

    breakdown = sorted(
        ({"factor": k, "label": PERFORMANCE_FACTOR_LABELS[k], "points": round(v, 2)} for k, v in contributions.items()),
        key=lambda item: item["points"], reverse=True,
    )
    weakest_factor = breakdown[-1]["factor"]

    return {
        "predicted_score": predicted_score,
        "predicted_gpa": predicted_gpa,
        "tier": tier,
        "factor_breakdown": breakdown,
        "weakest_factor": weakest_factor,
        "raw_inputs": {
            "attendance_pct": attendance, "assignment_marks": assignment, "quiz_marks": quiz,
            "internal_marks": internal, "previous_gpa": prevgpa, "coding_activity": coding,
            "project_completion_pct": project, "study_hours": studyhours,
        },
    }


# --------------------------------------------------------------------------
# Page routes
# --------------------------------------------------------------------------
@app.route("/")
def index():
    return send_from_directory(".", APP_PAGE)


# --------------------------------------------------------------------------
# Profile routes (no login required — tied to the anonymous session id)
# --------------------------------------------------------------------------
@app.route("/api/profile", methods=["POST"])
def api_save_profile():
    sid = get_session_id()
    payload = request.get_json(force=True) or {}
    pct = compute_completion(payload)
    is_complete = pct >= 90

    row = {
        "user_id": sid, "data_json": payload, "completion_pct": pct,
        "is_complete": is_complete, "updated_at": datetime.now().isoformat(),
    }
    res, err = _sb_call(
        lambda: supabase.table("profiles").upsert(row, on_conflict="user_id").execute(),
        "Saving your profile",
    )
    if err:
        return jsonify({"error": err}), 500

    return jsonify({"ok": True, "completion_pct": pct, "profile_complete": is_complete})


@app.route("/api/profile-status")
def api_profile_status():
    sid = get_session_id()
    res, err = _sb_call(
        lambda: supabase.table("profiles").select("completion_pct, is_complete, updated_at")
        .eq("user_id", sid).limit(1).execute(),
        "Loading your profile status",
    )
    if err:
        return jsonify({"error": err}), 500
    if not res.data:
        return jsonify({"profile_complete": False, "completion_pct": 0, "updated_at": None})
    row = res.data[0]
    return jsonify({
        "profile_complete": bool(row["is_complete"]),
        "completion_pct": row["completion_pct"],
        "updated_at": row["updated_at"],
    })


@app.route("/api/profile")
def api_get_profile():
    sid = get_session_id()
    res, err = _sb_call(
        lambda: supabase.table("profiles").select("data_json, completion_pct, is_complete, updated_at")
        .eq("user_id", sid).limit(1).execute(),
        "Loading your profile",
    )
    if err:
        return jsonify({"error": err}), 500
    if not res.data:
        return jsonify({"has_profile": False})
    row = res.data[0]
    return jsonify({
        "has_profile": True,
        "data": row["data_json"],
        "completion_pct": row["completion_pct"],
        "profile_complete": bool(row["is_complete"]),
        "updated_at": row["updated_at"],
    })


# --------------------------------------------------------------------------
# Data / AI routes (public — no login required)
# --------------------------------------------------------------------------
@app.route("/api/metrics")
def api_metrics():
    out = {
        key: {
            "domain": block["domain"],
            "metrics": {m: series[-7:] for m, series in block["metrics"].items()},
            "notes": block["notes"],
        }
        for key, block in EDU_DATA.items()
    }
    return jsonify({"org": ORG_NAME, "updated": datetime.now().isoformat(), "data": out})


@app.route("/api/chat", methods=["POST"])
def api_chat():
    body = request.get_json(force=True) or {}
    question = (body.get("message") or "").strip()
    if not question:
        return jsonify({"error": "message is required"}), 400

    domains = relevant_domains(question)
    context = build_context_snapshot(domains)
    prompt = f"DATA SNAPSHOT:\n{context}\nQUESTION: {question}\n\nAnswer using only the data above."
    answer = call_groq(prompt, system_instruction=SYSTEM_PROMPT)
    return jsonify({"answer": answer, "domains_used": domains})


@app.route("/api/insights", methods=["POST"])
def api_insights():
    body = request.get_json(force=True) or {}
    domain = body.get("domain")
    domains = [domain] if domain in EDU_DATA else list(EDU_DATA.keys())
    context = build_context_snapshot(domains)
    prompt = (
        f"DATA SNAPSHOT:\n{context}\n"
        "Generate exactly 4 short insight cards from this data. Reply with ONE card per line, "
        "in exactly this format and nothing else:\n"
        "TITLE :: ONE-SENTENCE INSIGHT :: ONE-SENTENCE RECOMMENDATION :: SEVERITY(low|medium|high)"
    )
    raw = call_groq(prompt, system_instruction=SYSTEM_PROMPT)

    cards = []
    for line in raw.splitlines():
        parts = [p.strip() for p in line.split("::")]
        if len(parts) == 4:
            cards.append({
                "title": parts[0], "insight": parts[1], "recommendation": parts[2],
                "severity": parts[3].lower() if parts[3].lower() in ("low", "medium", "high") else "medium",
            })
    if not cards:
        cards = [{"title": "AI response", "insight": raw, "recommendation": "", "severity": "medium"}]
    return jsonify({"insights": cards})


@app.route("/api/anomalies")
def api_anomalies():
    anomalies = []
    for key, block in EDU_DATA.items():
        for metric, series in block["metrics"].items():
            if len(series) < 5:
                continue
            baseline_slice = series[:-3]
            baseline = sum(baseline_slice) / len(baseline_slice)
            recent = sum(series[-3:]) / 3
            if baseline == 0:
                continue
            pct_change = (recent - baseline) / baseline * 100
            if abs(pct_change) >= 10:
                anomalies.append({
                    "domain": block["domain"], "domain_key": key, "metric": metric,
                    "baseline": round(baseline, 2), "recent": round(recent, 2),
                    "pct_change": round(pct_change, 1), "direction": "spike" if pct_change > 0 else "drop",
                })
    anomalies.sort(key=lambda a: abs(a["pct_change"]), reverse=True)
    return jsonify({"anomalies": anomalies[:8]})


@app.route("/api/predict", methods=["POST"])
def api_predict():
    body = request.get_json(force=True) or {}
    domain = body.get("domain")
    metric = body.get("metric")
    days_ahead = max(1, min(int(body.get("days_ahead", 7)), 30))

    if domain not in EDU_DATA or metric not in EDU_DATA[domain]["metrics"]:
        return jsonify({"error": "unknown domain/metric"}), 400

    series = EDU_DATA[domain]["metrics"][metric]
    n = len(series)
    x_mean = (n - 1) / 2
    y_mean = sum(series) / n
    numerator = sum((i - x_mean) * (y - y_mean) for i, y in enumerate(series))
    denominator = sum((i - x_mean) ** 2 for i in range(n)) or 1
    slope = numerator / denominator
    intercept = y_mean - slope * x_mean
    forecast = [round(intercept + slope * (n - 1 + i), 2) for i in range(1, days_ahead + 1)]

    narration_prompt = (
        f"Metric '{metric}' in {EDU_DATA[domain]['domain']} has historical values {series} "
        f"and a linear forecast of {forecast} for the next {days_ahead} days. "
        "In 2 short sentences, explain what this trend means for educators/administrators and "
        "give one recommended action."
    )
    narration = call_groq(narration_prompt, system_instruction=SYSTEM_PROMPT)
    return jsonify({"history": series, "forecast": forecast, "narration": narration})


# --------------------------------------------------------------------------
# Feature 2 — AI Academic Performance Prediction
# --------------------------------------------------------------------------
@app.route("/api/predict-performance", methods=["POST"])
def api_predict_performance():
    sid = get_session_id()
    body = request.get_json(force=True) or {}

    missing = [f for f in PERFORMANCE_REQUIRED_FIELDS if body.get(f) is None]
    if missing:
        return jsonify({"error": f"Missing fields: {', '.join(missing)}"}), 400

    try:
        result = compute_performance_prediction(body)
    except (TypeError, ValueError):
        return jsonify({"error": "All fields must be numbers"}), 400

    ri = result["raw_inputs"]
    narration_prompt = (
        f"A student has: attendance {ri['attendance_pct']}%, "
        f"assignment marks {ri['assignment_marks']}/100, "
        f"quiz marks {ri['quiz_marks']}/100, "
        f"internal marks {ri['internal_marks']}/100, "
        f"previous semester GPA {ri['previous_gpa']}/10, "
        f"a coding-activity score of {ri['coding_activity']}/100, "
        f"project completion at {ri['project_completion_pct']}%, "
        f"and studies {ri['study_hours']} hours/day.\n"
        f"A weighted model predicts a GPA of {result['predicted_gpa']}/10 "
        f"({result['tier']} tier). The weakest contributing factor is "
        f"{PERFORMANCE_FACTOR_LABELS[result['weakest_factor']]}.\n"
        "In 2 short, encouraging sentences, explain what this means and give one concrete, "
        "specific action to raise the predicted GPA fastest."
    )
    result["narration"] = call_groq(narration_prompt, system_instruction=SYSTEM_PROMPT)

    row = {
        "user_id": sid, "inputs_json": body, "result_json": result,
        "updated_at": datetime.now().isoformat(),
    }
    _res, err = _sb_call(
        lambda: supabase.table("performance_predictions").upsert(row, on_conflict="user_id").execute(),
        "Saving your prediction",
    )
    if err:
        # Don't block the user from seeing their result just because saving failed.
        result["_save_warning"] = err

    return jsonify(result)


@app.route("/api/predict-performance", methods=["GET"])
def api_get_last_prediction():
    sid = get_session_id()
    res, err = _sb_call(
        lambda: supabase.table("performance_predictions").select("inputs_json, result_json, updated_at")
        .eq("user_id", sid).limit(1).execute(),
        "Loading your last prediction",
    )
    if err:
        return jsonify({"error": err}), 500
    if not res.data:
        return jsonify({"has_prediction": False})
    row = res.data[0]
    return jsonify({
        "has_prediction": True,
        "inputs": row["inputs_json"],
        "result": row["result_json"],
        "updated_at": row["updated_at"],
    })


# --------------------------------------------------------------------------
# Feature 3 — AI Study Planner
# --------------------------------------------------------------------------
# The actual day-by-day schedule (which subject goes in which time block) is
# built client-side in the browser so students see it instantly and it stays
# fully transparent/reproducible — see buildStudyPlan() in index.html. This
# endpoint just adds a short AI-narrated prioritization tip on top of that
# schedule. If Groq isn't configured, or this endpoint isn't reachable, the
# frontend falls back to a plain rule-based tip instead, so the planner
# always works either way.
@app.route("/api/study-plan", methods=["POST"])
def api_study_plan():
    body = request.get_json(force=True) or {}
    subjects = body.get("subjects") or []
    weak_topics = body.get("weak_topics") or []
    exam_date = body.get("exam_date")
    exam_days = body.get("exam_days")
    attendance_pct = body.get("attendance_pct")

    if not subjects or not exam_date:
        return jsonify({"error": "subjects and exam_date are required"}), 400

    prompt = (
        f"A student is preparing for an exam in {exam_days} day(s) (on {exam_date}). "
        f"Their subjects are: {', '.join(subjects)}. "
        f"Their self-reported weak topics are: {', '.join(weak_topics) if weak_topics else 'none specified'}. "
        + (f"Their overall attendance is {attendance_pct}%. " if attendance_pct is not None else "")
        + "In 2 short, encouraging sentences, tell them how to prioritize their remaining study "
          "time across these subjects this week, naming the weak topics directly if any were given."
    )
    narration = call_groq(prompt, system_instruction=SYSTEM_PROMPT)
    return jsonify({"ok": True, "narration": narration})


if __name__ == "__main__":
    print(f"[LearnPulse] Connected to Supabase project: {SUPABASE_URL}")
    print("[LearnPulse] Login/signup removed — every visitor gets an automatic anonymous session.")
    port = int(os.getenv("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=True)