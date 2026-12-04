"""IT Incident Triage & Runbook Execution Agent (hackathon MVP).

Pipeline: Incident -> Triage -> Runbook -> Resolved

Core
 1. Semi-automated mode : low-risk runbooks auto-run, risky ones need approval.
 2. Confidence threshold: below 70% confidence the agent escalates to a human.
 3. Live dashboard      : pipeline counts, per-ticket pipeline, live agent feed.
 4. Audit log           : timestamped record of every decision and action.
 5. Verification step   : metric re-checked in code; Resolved only if fixed.
Extras
 6. Duplicate detection : similar open alerts are grouped into one incident.
 7. Slack/Teams alerts  : webhook messages when the agent acts or escalates
                          (demo feed shown on screen if no webhook is set).
 8. Similar past incidents: simple vector search (TF-IDF word vectors).
 9. Auto-generated runbooks: drafts new runbooks from resolved tickets.
10. Rollback            : if a step fails, applied changes are undone.
11. MTTR metrics        : time saved versus assumed manual handling.

All system state is simulated, so no real servers are touched.
"""
import json
import math
import os
import re
import sqlite3
import time
import urllib.request
from collections import Counter
from datetime import datetime

import pandas as pd
import streamlit as st
from google import genai
from google.genai import types

MODEL = "gemini-2.5-flash"  # check Google AI Studio for the current model name
CONF_THRESHOLD = 0.7   # below this, escalate to a human instead of acting
DUP_THRESHOLD = 0.6    # similarity needed to group an alert as a duplicate
SIM_THRESHOLD = 0.2    # similarity needed to show as a similar past incident
STAGES = ["Incident", "Triage", "Runbook", "Resolved"]

# Assumed minutes a human would need per runbook type (edit to your own numbers).
MANUAL_MINUTES = {"clear_disk_space": 20, "fix_vpn": 15,
                  "unlock_account": 10, "restart_service": 30}
DEFAULT_MANUAL = 20


# ---------- SECRETS / API KEY ----------
def get_secret(name):
    val = os.environ.get(name)
    if val:
        return val
    try:
        return st.secrets[name]  # used when deployed online
    except Exception:
        return None


API_KEY = get_secret("GEMINI_API_KEY")
if not API_KEY:
    st.error("GEMINI_API_KEY is not set. Set it in your terminal, then restart.")
    st.stop()
client = genai.Client(api_key=API_KEY)

# ---------- DATABASE ----------
db = sqlite3.connect("tickets_v3.db", check_same_thread=False)
db.row_factory = sqlite3.Row
db.execute(
    """CREATE TABLE IF NOT EXISTS tickets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    description TEXT, category TEXT, priority TEXT, runbook TEXT,
    confidence REAL, summary TEXT, status TEXT, stage INTEGER,
    created_ts REAL, resolved_ts REAL, parent_id INTEGER,
    simulate_fail INTEGER DEFAULT 0, rolled_back INTEGER DEFAULT 0,
    human_note TEXT)"""
)
db.execute(
    """CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_id INTEGER, ts TEXT, event TEXT)"""
)
db.execute(
    """CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT, ticket_id INTEGER, channel TEXT, message TEXT, delivered INTEGER)"""
)
db.execute(
    """CREATE TABLE IF NOT EXISTS custom_runbooks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT UNIQUE, description TEXT, steps TEXT,
    status TEXT, source_ticket INTEGER)"""
)
db.commit()


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def update(tid, **fields):
    cols = ", ".join(f"{k}=?" for k in fields)
    db.execute(f"UPDATE tickets SET {cols} WHERE id=?", (*fields.values(), tid))
    db.commit()


def get_ticket(tid):
    return db.execute("SELECT * FROM tickets WHERE id=?", (tid,)).fetchone()


live = {"fn": None}  # set by the UI so the agent's steps appear live


def audit(tid, event):
    """Timestamped audit record of every decision and action."""
    ts = now()
    db.execute("INSERT INTO audit (ticket_id, ts, event) VALUES (?, ?, ?)",
               (tid, ts, event))
    db.commit()
    if live["fn"]:
        live["fn"](f"{ts[11:]}  {event}")


# ---------- SLACK / TEAMS ALERTS ----------
def post_webhook(url, text):
    if not url.startswith("https://"):
        return False
    try:
        req = urllib.request.Request(
            url, data=json.dumps({"text": text}).encode(),
            headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=5)
        return True
    except Exception:
        return False


def notify(tid, message):
    """Send to Slack/Teams if webhooks are set; always keep an on-screen feed."""
    text = f"[Incident #{tid}] {message}"
    channels = []
    for label, env in (("Slack", "SLACK_WEBHOOK_URL"), ("Teams", "TEAMS_WEBHOOK_URL")):
        url = get_secret(env)
        if url:
            ok = post_webhook(url, text)
            db.execute("INSERT INTO alerts (ts, ticket_id, channel, message, delivered) "
                       "VALUES (?, ?, ?, ?, ?)", (now(), tid, label, text, int(ok)))
            channels.append(f"{label}{'' if ok else ' (failed)'}")
    if not channels:
        db.execute("INSERT INTO alerts (ts, ticket_id, channel, message, delivered) "
                   "VALUES (?, ?, 'Demo feed', ?, 0)", (now(), tid, text))
        channels.append("demo feed")
    db.commit()
    audit(tid, f"ALERT sent to {', '.join(channels)}: {message}")


# ---------- SIMPLE VECTOR SEARCH (TF-IDF word vectors, no extra libraries) ----------
STOP = set("""a an the is are was were be been to of in on at for and or my our your
i we it its this that with from very really not just please can cant cannot
again still now has have had do does did am""".split())


def tokens(text):
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in STOP or len(w) < 2:
            continue
        if len(w) > 3 and w.endswith("s"):
            w = w[:-1]
        out.append(w)
    return out


def build_vectors(docs):
    toks = [tokens(d) for d in docs]
    n = len(docs)
    df = Counter()
    for t in toks:
        df.update(set(t))
    vecs = []
    for t in toks:
        tf = Counter(t)
        vecs.append({w: c * (math.log((n + 1) / (df[w] + 1)) + 1) for w, c in tf.items()})
    return vecs


def cosine(a, b):
    dot = sum(v * b.get(w, 0) for w, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def find_similar(text, candidates, threshold, top=3):
    """candidates: rows with id and description. Returns [(id, score)]."""
    if not candidates:
        return []
    vecs = build_vectors([text] + [c["description"] for c in candidates])
    scored = [(c["id"], cosine(vecs[0], vecs[i + 1])) for i, c in enumerate(candidates)]
    scored = [x for x in scored if x[1] >= threshold]
    scored.sort(key=lambda x: -x[1])
    return scored[:top]


def past_resolved(exclude_id):
    return db.execute(
        "SELECT id, description, runbook, status, human_note FROM tickets "
        "WHERE parent_id IS NULL AND id != ? "
        "AND status IN ('Resolved', 'Resolved by human')", (exclude_id,)).fetchall()


# ---------- SIMULATED SYSTEM + AGENT TOOLS (with rollback) ----------
ctx = {}


def new_run(tid, approved, simulate_failure):
    ctx.clear()
    ctx.update(
        tid=tid, approved=approved, escalated=None, undo=[], step_failed=None,
        simulate_failure=simulate_failure,
        sim={"cpu": 98, "disk": 95, "vpn": "stale session", "account": "locked"},
    )


def tool_log(msg):
    audit(ctx["tid"], f"TOOL {msg}")


def apply_change(key, new, label):
    """Change simulated state and remember how to undo it (for rollback)."""
    ctx["undo"].append((key, ctx["sim"][key], label))
    ctx["sim"][key] = new
    if ctx["simulate_failure"] and not ctx["step_failed"]:
        ctx["step_failed"] = f"step '{label}' failed midway"
        tool_log(f"{label} -> FAILED midway (simulated)")
        return "FAILED: the step errored midway. Do not retry. Stop and report it."
    return None


def rollback(tid):
    """Undo every applied change, newest first."""
    if not ctx["undo"]:
        audit(tid, "ROLLBACK nothing had been changed, nothing to undo")
        return False
    while ctx["undo"]:
        key, old, label = ctx["undo"].pop()
        ctx["sim"][key] = old
        audit(tid, f"ROLLBACK undid '{label}' ({key} restored to {old})")
    return True


def check_cpu() -> str:
    """Return the current CPU usage percent of the server."""
    v = ctx["sim"]["cpu"]
    tool_log(f"check_cpu -> {v}%")
    return f"CPU usage is {v}%"


def check_disk() -> str:
    """Return the current disk usage percent of the server."""
    v = ctx["sim"]["disk"]
    tool_log(f"check_disk -> {v}%")
    return f"Disk usage is {v}%"


def check_vpn() -> str:
    """Return the status of the user's VPN connection."""
    v = ctx["sim"]["vpn"]
    tool_log(f"check_vpn -> {v}")
    return f"VPN status: {v}"


def check_account() -> str:
    """Return the status of the user's account (locked or active)."""
    v = ctx["sim"]["account"]
    tool_log(f"check_account -> {v}")
    return f"Account status: {v}"


def clear_temp_files() -> str:
    """Delete temporary files and old logs to free disk space. Safe action."""
    err = apply_change("disk", 41, "clear_temp_files")
    if err:
        return err
    tool_log("clear_temp_files -> temp files deleted")
    return "Temp files deleted"


def reset_vpn_session() -> str:
    """Clear a stale VPN session so the user can reconnect. Safe action."""
    err = apply_change("vpn", "healthy", "reset_vpn_session")
    if err:
        return err
    tool_log("reset_vpn_session -> session cleared")
    return "VPN session cleared"


def unlock_user_account() -> str:
    """Unlock a locked user account and send a password reset link. Safe action."""
    err = apply_change("account", "active", "unlock_user_account")
    if err:
        return err
    tool_log("unlock_user_account -> account unlocked")
    return "Account unlocked"


def restart_service() -> str:
    """Restart the web service. RISKY action that needs human approval."""
    if not ctx["approved"]:
        tool_log("restart_service -> BLOCKED, no human approval")
        return "BLOCKED: needs human approval. Do not retry."
    err = apply_change("cpu", 22, "restart_service")
    if err:
        return err
    tool_log("restart_service -> service restarted")
    return "Service restarted"


def escalate_to_human(reason: str) -> str:
    """Hand the ticket to a human engineer. Use when you cannot fix the
    issue or the problem is not an IT issue."""
    ctx["escalated"] = reason
    tool_log(f"escalate_to_human -> {reason}")
    return "Escalated to a human engineer"


TOOLS = [check_cpu, check_disk, check_vpn, check_account, clear_temp_files,
         reset_vpn_session, unlock_user_account, restart_service, escalate_to_human]

# ---------- RUNBOOKS (predefined, executable) ----------
RUNBOOKS = {
    "clear_disk_space": {
        "desc": "Disk almost full: check disk usage, clear temp files, "
        "check disk usage again.",
        "risky": False,
        "verify": lambda s: (s["disk"] < 80, f"disk usage {s['disk']}% (target below 80%)"),
    },
    "fix_vpn": {
        "desc": "VPN not connecting: check VPN status, reset the stale VPN "
        "session, check VPN status again.",
        "risky": False,
        "verify": lambda s: (s["vpn"] == "healthy", f"VPN status {s['vpn']} (target healthy)"),
    },
    "unlock_account": {
        "desc": "User locked out or forgot password: check account status, "
        "unlock the account, check account status again.",
        "risky": False,
        "verify": lambda s: (s["account"] == "active", f"account {s['account']} (target active)"),
    },
    "restart_service": {
        "desc": "Website slow or service stuck: check CPU, restart the web "
        "service, check CPU again. Needs human approval.",
        "risky": True,
        "verify": lambda s: (s["cpu"] < 80, f"CPU {s['cpu']}% (target below 80%)"),
    },
}

AGENT_SYSTEM = """You are an IT incident agent executing a runbook. Use your
tools to carry out the runbook steps in order, and re-check the metric
afterwards. If you cannot fix it, or it is not an IT issue, call
escalate_to_human. Never retry a blocked or failed action. When done, reply
with a short one-line resolution note for the ticket."""


def approved_custom():
    return db.execute("SELECT * FROM custom_runbooks WHERE status='Approved'").fetchall()


# ---------- STEP 1: TRIAGE ----------
def triage(text, similar):
    names = {k: v["desc"] for k, v in RUNBOOKS.items()}
    for c in approved_custom():
        names[c["name"]] = c["description"] + " (manual steps, recommend only)"
    past = "\n".join(
        f"- {s['description']} -> runbook {s['runbook']}, outcome: {s['status']}"
        + (f", human fix: {s['human_note']}" if s["human_note"] else "")
        for s in similar) or "none"
    prompt = f"""You are an IT incident triage agent.
Ticket: {text}
Available runbooks (name: description): {json.dumps(names)}
Similar past incidents:
{past}
Reply ONLY with JSON having these keys:
category, priority (low/medium/high),
runbook (a name from the list, or "none"),
confidence (number from 0 to 1; use a low value if the ticket is unclear
or is not an IT issue),
reason (one sentence)."""
    try:
        resp = client.models.generate_content(
            model=MODEL, contents=prompt,
            config={"response_mime_type": "application/json"})
        data = json.loads(resp.text)
    except Exception as e:
        return {"category": "unknown", "priority": "medium", "runbook": "none",
                "confidence": 0.0, "reason": f"AI error: {e}"}
    try:
        data["confidence"] = float(data.get("confidence", 0))
    except (TypeError, ValueError):
        data["confidence"] = 0.0
    return data


# ---------- STEP 2: RUNBOOK EXECUTION + VERIFICATION + ROLLBACK ----------
def resolve_children(pid, note):
    """When an incident is resolved, resolve the duplicates grouped under it."""
    kids = db.execute("SELECT id FROM tickets WHERE parent_id=?", (pid,)).fetchall()
    for k in kids:
        update(k["id"], status="Resolved", stage=3, resolved_ts=time.time(),
               summary=f"Resolved together with incident #{pid}. {note}")
        audit(k["id"], f"RESOLVED together with incident #{pid}")


def fail_and_rollback(tid, reason):
    audit(tid, f"FAILURE {reason}")
    undone = rollback(tid)
    suffix = " Changes were rolled back." if undone else ""
    update(tid, status="Escalated to human", rolled_back=1 if undone else 0,
           summary=f"{reason}.{suffix}")
    notify(tid, f"Escalated to a human: {reason}." + suffix)


def execute_runbook(tid, text, rb, approved=False, simulate_failure=False):
    new_run(tid, approved, simulate_failure)
    update(tid, stage=2, status="Running runbook")
    audit(tid, f"RUNBOOK '{rb}' started" + (" (human approved)" if approved else ""))
    notify(tid, f"Agent is acting: running runbook '{rb}'")
    config = types.GenerateContentConfig(system_instruction=AGENT_SYSTEM, tools=TOOLS)
    prompt = f"Ticket: {text}\nRunbook to follow: {rb} - {RUNBOOKS[rb]['desc']}"
    try:
        resp = client.models.generate_content(model=MODEL, contents=prompt, config=config)
        note = resp.text or ""
    except Exception as e:
        note = f"AI error: {e}"
        ctx["escalated"] = note

    if ctx["escalated"]:
        fail_and_rollback(tid, f"Agent escalated: {ctx['escalated']}")
        return
    if ctx["step_failed"]:
        fail_and_rollback(tid, ctx["step_failed"])
        return

    # Verification step: re-check the metric in code; Resolved only if fixed.
    ok, detail = RUNBOOKS[rb]["verify"](ctx["sim"])
    audit(tid, f"VERIFY {'passed' if ok else 'FAILED'}: {detail}")
    if not ok:
        fail_and_rollback(tid, f"Verification failed ({detail})")
        return
    update(tid, status="Resolved", stage=3, summary=note, resolved_ts=time.time())
    audit(tid, "RESOLVED: ticket updated with resolution status")
    resolve_children(tid, note)
    notify(tid, f"Resolved automatically by the agent. {note}")


def handle_ticket(text, simulate_fail=False):
    cur = db.execute(
        "INSERT INTO tickets (description, status, stage, created_ts, simulate_fail) "
        "VALUES (?, 'New', 0, ?, ?)", (text, time.time(), int(simulate_fail)))
    db.commit()
    tid = cur.lastrowid
    audit(tid, "INCIDENT received")

    # Duplicate detection: group with a similar incident that is still open.
    open_rows = db.execute(
        "SELECT id, description, stage FROM tickets WHERE parent_id IS NULL "
        "AND id != ? AND status NOT IN ('Resolved', 'Resolved by human')",
        (tid,)).fetchall()
    dup = find_similar(text, open_rows, DUP_THRESHOLD, top=1)
    if dup:
        pid, score = dup[0]
        parent = get_ticket(pid)
        update(tid, parent_id=pid, status="Grouped (duplicate)", stage=parent["stage"],
               summary=f"Grouped under incident #{pid}")
        audit(tid, f"DUPLICATE grouped under incident #{pid} "
                   f"(similarity {round(score * 100)}%)")
        audit(pid, f"DUPLICATE ticket #{tid} grouped into this incident")
        notify(pid, f"Duplicate alert (ticket #{tid}) grouped into this incident")
        return

    # Similar past incidents (vector search) give the agent context.
    hits = find_similar(text, past_resolved(tid), SIM_THRESHOLD, top=3)
    similar = [dict(get_ticket(i)) for i, _ in hits]
    if hits:
        audit(tid, "SIMILAR past incidents: "
                   + ", ".join(f"#{i} ({round(s * 100)}%)" for i, s in hits))

    t = triage(text, similar)
    rb = t.get("runbook", "none")
    conf = t["confidence"]
    update(tid, stage=1, category=t.get("category"), priority=t.get("priority"),
           runbook=rb, confidence=conf, summary=t.get("reason"))
    audit(tid, f"TRIAGE category={t.get('category')}, priority={t.get('priority')}, "
               f"runbook={rb}, confidence={round(conf * 100)}%")

    custom = {c["name"]: c for c in approved_custom()}
    if (rb not in RUNBOOKS and rb not in custom) or conf < CONF_THRESHOLD:
        audit(tid, f"DECISION confidence below {round(CONF_THRESHOLD * 100)}% "
                   "or no matching runbook -> escalate to human")
        update(tid, status="Escalated to human")
        notify(tid, "Escalated to a human: no confident runbook match")
        return
    if rb in custom:
        audit(tid, "DECISION learned runbook is recommend-only -> steps posted")
        update(tid, stage=2, status="Runbook recommended",
               summary=f"Recommended runbook '{rb}':\n{custom[rb]['steps']}")
        notify(tid, f"Agent recommends runbook '{rb}' - a human should follow the steps")
        return
    if RUNBOOKS[rb]["risky"]:
        audit(tid, "DECISION risky runbook -> waiting for human approval")
        update(tid, stage=2, status="Awaiting approval")
        notify(tid, f"Approval needed to run risky runbook '{rb}'")
        return
    audit(tid, "DECISION low-risk runbook -> auto-run")
    execute_runbook(tid, text, rb, simulate_failure=simulate_fail)


def approve(tid):
    t = get_ticket(tid)
    audit(tid, "HUMAN approved the risky runbook")
    execute_runbook(tid, t["description"], t["runbook"], approved=True,
                    simulate_failure=bool(t["simulate_fail"]))


def reject(tid):
    audit(tid, "HUMAN rejected the runbook -> escalated")
    update(tid, status="Escalated to human")
    notify(tid, "Human rejected the runbook; escalated")


def human_resolve(tid, note):
    update(tid, status="Resolved by human", stage=3, resolved_ts=time.time(),
           human_note=note)
    audit(tid, f"HUMAN resolved the ticket: {note}")
    resolve_children(tid, note)
    notify(tid, f"Resolved by a human. {note}")


# ---------- AUTO-GENERATED RUNBOOKS ----------
def draft_runbook(tid):
    """Ask the AI to draft a reusable runbook from a resolved ticket."""
    t = get_ticket(tid)
    events = "; ".join(r["event"] for r in db.execute(
        "SELECT event FROM audit WHERE ticket_id=? ORDER BY id", (tid,)))
    prompt = f"""Write a reusable IT runbook from this resolved incident.
Incident: {t['description']}
Human resolution notes: {t['human_note'] or 'none'}
Actions taken (audit log): {events}
Reply ONLY with JSON having these keys:
name (short snake_case), description (symptoms this runbook applies to, one
sentence), steps (list of short imperative steps), verification (how to
confirm it worked)."""
    try:
        resp = client.models.generate_content(
            model=MODEL, contents=prompt,
            config={"response_mime_type": "application/json"})
        data = json.loads(resp.text)
        name = re.sub(r"[^a-z0-9]+", "_", str(data["name"]).lower()).strip("_")[:40]
        name = name or f"runbook_{tid}"
        if name in RUNBOOKS or db.execute(
                "SELECT 1 FROM custom_runbooks WHERE name=?", (name,)).fetchone():
            name = f"{name}_{tid}"
        steps = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(data["steps"]))
        steps += f"\nVerify: {data.get('verification', '')}"
        db.execute(
            "INSERT INTO custom_runbooks (name, description, steps, status, source_ticket) "
            "VALUES (?, ?, ?, 'Draft', ?)", (name, data["description"], steps, tid))
        db.commit()
        audit(tid, f"RUNBOOK DRAFT '{name}' generated from this ticket")
        return name, None
    except Exception as e:
        return None, f"Could not draft a runbook: {e}"


# ---------- MTTR METRICS ----------
def compute_metrics():
    rows = db.execute(
        "SELECT runbook, created_ts, resolved_ts FROM tickets WHERE status='Resolved' "
        "AND parent_id IS NULL AND resolved_ts IS NOT NULL").fetchall()
    n = len(rows)
    agent_sec = sum(r["resolved_ts"] - r["created_ts"] for r in rows)
    manual_min = sum(MANUAL_MINUTES.get(r["runbook"], DEFAULT_MANUAL) for r in rows)
    dups = db.execute("SELECT COUNT(*) c FROM tickets WHERE parent_id IS NOT NULL").fetchone()["c"]
    rolled = db.execute("SELECT COUNT(*) c FROM tickets WHERE rolled_back=1").fetchone()["c"]
    return {
        "n": n,
        "avg_agent_sec": agent_sec / n if n else 0.0,
        "avg_manual_min": manual_min / n if n else 0.0,
        "saved_min": manual_min - agent_sec / 60,
        "duplicates": dups,
        "rollbacks": rolled,
    }


# ---------- USER INTERFACE ----------
def pipeline_html(stage, status):
    parts = []
    for i, name in enumerate(STAGES):
        if status.startswith("Escalated") and i == stage:
            color = "#c0392b"  # red: stopped here
        elif status.startswith("Resolved") or i < stage:
            color = "#2e8b57"  # green: done
        elif i == stage:
            color = "#2f6fed"  # blue: current
        else:
            color = "#9aa0a6"  # gray: not reached
        parts.append(
            f"<span style='background:{color};color:white;padding:4px 10px;"
            f"border-radius:6px;font-size:13px'>{name}</span>")
    return " &rarr; ".join(parts)


st.title("IT Incident Triage Agent")

with st.form("new_ticket", clear_on_submit=True):
    text = st.text_area("Describe the IT problem")
    sim_fail = st.checkbox("Simulate a failing step (to demo rollback)")
    submitted = st.form_submit_button("Submit ticket")
if submitted and text.strip():
    with st.status("Agent is working...", expanded=True) as status:
        live["fn"] = status.write
        handle_ticket(text, simulate_fail=sim_fail)
        live["fn"] = None
        status.update(label="Agent finished", state="complete", expanded=False)

# ----- Live pipeline -----
allrows = db.execute("SELECT status, stage FROM tickets WHERE parent_id IS NULL").fetchall()
st.subheader("Live pipeline")
cols = st.columns(4)
for i, name in enumerate(STAGES):
    cols[i].metric(name, sum(1 for r in allrows if r["stage"] == i))
waiting = sum(1 for r in allrows if r["status"] == "Awaiting approval")
escalated = sum(1 for r in allrows if r["status"].startswith("Escalated"))
st.caption(f"Awaiting approval: {waiting}  |  Escalated to human: {escalated}")

# ----- MTTR metrics -----
m = compute_metrics()
st.subheader("Time saved (MTTR)")
c1, c2, c3 = st.columns(3)
c1.metric("Agent avg time", f"{m['avg_agent_sec']:.1f} s")
c2.metric("Manual avg (assumed)", f"{m['avg_manual_min']:.0f} min")
c3.metric("Time saved", f"{m['saved_min']:.0f} min")
st.caption(
    f"Auto-resolved: {m['n']}  |  Duplicates grouped: {m['duplicates']}  |  "
    f"Rollbacks: {m['rollbacks']}. Manual time is an assumed estimate per runbook "
    "type, and agent time includes any wait for human approval.")
if m["n"]:
    st.bar_chart(pd.DataFrame(
        {"minutes": {"Agent": m["avg_agent_sec"] / 60,
                     "Manual (assumed)": m["avg_manual_min"]}}))

# ----- Alerts feed -----
st.subheader("Slack / Teams alerts")
alert_rows = db.execute(
    "SELECT ts AS time, channel, message FROM alerts ORDER BY id DESC LIMIT 8").fetchall()
if alert_rows:
    st.dataframe(pd.DataFrame([dict(r) for r in alert_rows]))
    st.caption("Set SLACK_WEBHOOK_URL or TEAMS_WEBHOOK_URL to send these to a real "
               "channel. Without them, alerts show here as a demo feed.")
else:
    st.caption("Alerts appear here when the agent acts or escalates.")

# ----- Tickets -----
st.subheader("Tickets")
rows = db.execute(
    "SELECT id, description, status, runbook, confidence, parent_id AS grouped_under "
    "FROM tickets ORDER BY id DESC").fetchall()
if rows:
    st.dataframe(pd.DataFrame([dict(r) for r in rows]))

    st.subheader("Ticket details")
    tid = st.selectbox("Open ticket #", [r["id"] for r in rows])
    t = get_ticket(tid)
    st.markdown(pipeline_html(t["stage"], t["status"]), unsafe_allow_html=True)
    st.write(f"**Status:** {t['status']}")
    if t["parent_id"]:
        st.write(f"**Grouped under incident:** #{t['parent_id']}")
    kids = db.execute("SELECT id FROM tickets WHERE parent_id=?", (tid,)).fetchall()
    if kids:
        st.write("**Duplicates grouped here:** " + ", ".join(f"#{k['id']}" for k in kids))
    if t["category"]:
        st.write(f"**Category / Priority:** {t['category']} / {t['priority']}")
        st.write(f"**Runbook:** {t['runbook']} "
                 f"(confidence {round((t['confidence'] or 0) * 100)}%)")
    st.write("**Agent's note:**")
    st.text(t["summary"] or "")
    if t["rolled_back"]:
        st.warning("A step failed, so the agent rolled back its changes.")

    # Similar past incidents (vector search)
    hits = find_similar(t["description"], past_resolved(tid), SIM_THRESHOLD, top=3)
    if hits:
        st.write("**Similar past incidents (vector search)**")
        st.dataframe(pd.DataFrame([
            {"ticket": i, "similarity": f"{round(s * 100)}%",
             "description": get_ticket(i)["description"],
             "outcome": get_ticket(i)["status"]} for i, s in hits]))

    # Approval controls
    if t["status"] == "Awaiting approval":
        a1, a2 = st.columns(2)
        if a1.button("Approve and run fix"):
            with st.spinner("Agent is working..."):
                approve(tid)
            st.rerun()
        if a2.button("Reject and escalate"):
            reject(tid)
            st.rerun()

    # Human resolution teaches the agent
    if t["parent_id"] is None and (
            t["status"].startswith("Escalated") or t["status"] == "Runbook recommended"):
        with st.form(f"human_{tid}"):
            note = st.text_area("How did you fix it? This helps the agent learn.")
            done = st.form_submit_button("Mark resolved by human")
        if done and note.strip():
            human_resolve(tid, note.strip())
            st.rerun()

    # Auto-generated runbooks
    if t["parent_id"] is None and t["status"] in ("Resolved", "Resolved by human"):
        if st.button("Draft a runbook from this ticket"):
            with st.spinner("Drafting runbook..."):
                name, err = draft_runbook(tid)
            if err:
                st.error(err)
            else:
                st.rerun()

    st.write("**Audit log**")
    log_rows = db.execute(
        "SELECT ts AS time, event FROM audit WHERE ticket_id=? ORDER BY id",
        (tid,)).fetchall()
    st.dataframe(pd.DataFrame([dict(r) for r in log_rows]))
else:
    st.info("No tickets yet. Submit one above.")

# ----- Runbook library -----
st.subheader("Runbook library")
st.caption("Built-in runbooks run automatically. Runbooks the agent drafts from "
           "resolved tickets must be approved, and are then recommended as manual steps.")
for name, rb in RUNBOOKS.items():
    st.write(f"**{name}** (built-in, {'needs approval' if rb['risky'] else 'auto-run'}): "
             f"{rb['desc']}")
for c in db.execute("SELECT * FROM custom_runbooks ORDER BY id DESC").fetchall():
    st.write(f"**{c['name']}** ({c['status']}, from ticket #{c['source_ticket']}): "
             f"{c['description']}")
    st.text(c["steps"])
    if c["status"] == "Draft" and st.button(f"Approve draft '{c['name']}'",
                                            key=f"appr_{c['id']}"):
        db.execute("UPDATE custom_runbooks SET status='Approved' WHERE id=?", (c["id"],))
        db.commit()
        st.rerun()
