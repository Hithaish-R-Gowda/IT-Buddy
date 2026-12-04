"""Simple version: AI picks one runbook, code runs it. Use as a safe fallback."""
import json
import os
import sqlite3

import pandas as pd
import streamlit as st
from google import genai

MODEL = "gemini-2.5-flash"  # check Google AI Studio for the current model name


def get_key():
    key = os.environ.get("GEMINI_API_KEY")
    if key:
        return key
    try:
        return st.secrets["GEMINI_API_KEY"]
    except Exception:
        return None


API_KEY = get_key()
if not API_KEY:
    st.error("GEMINI_API_KEY is not set. Set it in your terminal, then restart.")
    st.stop()
client = genai.Client(api_key=API_KEY)


# ---------- RUNBOOKS (simulated fixes) ----------
def clear_disk_space():
    return ["Checked disk: 95% full", "Deleted temp files and old logs",
            "Disk usage now 41%"]


def restart_service():
    return ["Checked CPU: 98%", "Stopped web service",
            "Started web service", "CPU now 22%"]


def reset_password():
    return ["Verified user in directory", "Generated temporary password",
            "Sent reset link to user email"]


def fix_vpn():
    return ["Checked VPN gateway: reachable", "Cleared stale VPN session",
            "Re-issued VPN profile to user"]


def clear_cache():
    return ["Found corrupted cache", "Cleared application cache",
            "App reloaded successfully"]


RUNBOOKS = {
    "clear_disk_space": clear_disk_space,
    "restart_service": restart_service,
    "reset_password": reset_password,
    "fix_vpn": fix_vpn,
    "clear_cache": clear_cache,
}
RISKY = {"restart_service"}  # always need human approval

# ---------- DATABASE ----------
db = sqlite3.connect("tickets_simple.db", check_same_thread=False)
db.row_factory = sqlite3.Row
db.execute(
    """CREATE TABLE IF NOT EXISTS tickets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    description TEXT, category TEXT, priority TEXT,
    runbook TEXT, confidence REAL, summary TEXT,
    status TEXT, log TEXT)"""
)
db.commit()


def update(tid, **fields):
    cols = ", ".join(f"{k}=?" for k in fields)
    db.execute(f"UPDATE tickets SET {cols} WHERE id=?", (*fields.values(), tid))
    db.commit()


# ---------- AI TRIAGE ----------
def triage(text):
    prompt = f"""You are an IT incident triage agent.
Ticket: {text}
Available runbooks: {list(RUNBOOKS.keys())}
Reply ONLY with JSON having these keys:
category, priority (low/medium/high),
runbook (one from the list, or "none"),
confidence (number from 0 to 1), summary (one sentence)."""
    try:
        resp = client.models.generate_content(
            model=MODEL,
            contents=prompt,
            config={"response_mime_type": "application/json"},
        )
        return json.loads(resp.text)
    except Exception as e:
        return {"category": "unknown", "priority": "medium", "runbook": "none",
                "confidence": 0, "summary": f"AI error: {e}"}


def run_runbook(tid, name):
    steps = RUNBOOKS[name]()
    update(tid, status="Resolved", log="\n".join(steps))


def handle_ticket(text):
    cur = db.execute(
        "INSERT INTO tickets (description, status) VALUES (?, 'New')", (text,)
    )
    db.commit()
    tid = cur.lastrowid
    t = triage(text)
    rb = t.get("runbook", "none")
    try:
        conf = float(t.get("confidence", 0))
    except (TypeError, ValueError):
        conf = 0.0
    update(tid, category=t.get("category"), priority=t.get("priority"),
           runbook=rb, confidence=conf, summary=t.get("summary"))
    if rb not in RUNBOOKS or conf < 0.6:
        update(tid, status="Escalated to human")
    elif rb in RISKY:
        update(tid, status="Awaiting approval")
    else:
        run_runbook(tid, rb)


# ---------- USER INTERFACE ----------
st.title("IT Incident Triage Agent (simple version)")

with st.form("new_ticket", clear_on_submit=True):
    text = st.text_area("Describe the IT problem")
    submitted = st.form_submit_button("Submit ticket")
if submitted and text.strip():
    with st.spinner("Agent is working..."):
        handle_ticket(text)

st.subheader("Tickets")
rows = db.execute(
    "SELECT id, description, category, priority, status "
    "FROM tickets ORDER BY id DESC"
).fetchall()
if rows:
    st.dataframe(pd.DataFrame([dict(r) for r in rows]))

    st.subheader("Ticket details")
    tid = st.selectbox("Open ticket #", [r["id"] for r in rows])
    t = db.execute("SELECT * FROM tickets WHERE id=?", (tid,)).fetchone()
    st.write(f"**Status:** {t['status']}")
    st.write(f"**Category / Priority:** {t['category']} / {t['priority']}")
    st.write(f"**AI summary:** {t['summary']}")
    st.write(f"**Chosen runbook:** {t['runbook']} (confidence {t['confidence']})")
    if t["log"]:
        st.code(t["log"])
    if t["status"] == "Awaiting approval":
        if st.button("Approve and run fix"):
            run_runbook(tid, t["runbook"])
            st.rerun()
else:
    st.info("No tickets yet. Submit one above.")
