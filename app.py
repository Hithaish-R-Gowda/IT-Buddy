"""IT BUDDY (Incident resolving  Agent) (hackathon MVP).

Pipeline: Incident -> Triage -> Runbook -> Resolved

Core
 1. Semi-automated mode : low-risk runbooks auto-run, risky ones need approval.
 2. Confidence threshold: below 70% confidence the agent escalates to a human.
 3. Live dashboard      : pipeline counts, per-ticket pipeline, live agent feed.
 4. Audit log           : timestamped record of every decision and action.
 5. Verification step   : metric re-checked in code; Resolved only if fixed.
Extras
 6. Duplicate detection : similar open alerts are grouped into one incident.
 7. Slack/Teams alerts  : webhook messages (demo feed shown if no webhook set).
 8. Similar past incidents: simple vector search (TF-IDF word vectors).
 9. Auto-generated runbooks: drafts new runbooks from resolved tickets.
10. Rollback            : if a step fails, applied changes are undone.
11. MTTR metrics        : time saved versus assumed manual handling.
Matching (how the agent recognises the right runbook)
12. 13 built-in runbooks, each with symptom keywords and example phrasings.
13. Hybrid matcher: a free local matcher (synonyms, stemming, phrase matching,
    IDF weighting) scores every runbook instantly. Obvious tickets skip the AI
    call (fast path). Others send only a short list of candidates to the AI.
14. The AI's choice is cross-checked against the local match, and past
    resolved incidents boost the runbooks that worked before.

UI: glassmorphism theme (frosted translucent cards, tabs, status pills).

All system state is simulated, so no real servers are touched.
"""
import difflib
import json
import math
import operator
import os
import re
import sqlite3
import time
import urllib.request
from collections import Counter
from datetime import datetime
from html import escape

import pandas as pd
import streamlit as st
from google import genai
from google.genai import types

st.set_page_config(page_title="IT Buddy", page_icon="🛠️", layout="wide")

MODEL = "gemini-3.5-flash-lite"  # check Google AI Studio for the current model name
CONF_THRESHOLD = 0.7    # below this, escalate to a human instead of acting
DUP_THRESHOLD = 0.7     # similarity needed to group an alert as a duplicate
SIM_THRESHOLD = 0.2     # similarity needed to show as a similar past incident
FAST_SCORE = 0.6        # local match score needed to skip the AI triage call
FAST_MARGIN = 0.2       # lead over the second-best runbook needed for fast path
FAST_MIN_EVIDENCE = 2   # matched words/phrases needed for fast path
SHORTLIST_MIN = 0.25    # below this the AI sees every runbook, not a shortlist
STAGES = ["Incident", "Triage", "Runbook", "Resolved"]
DEFAULT_MANUAL = 20     # assumed manual minutes for learned runbooks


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


# ---------- TEXT NORMALISING (shared by duplicate search and runbook matching) ----------
STOP = set("""a an the is are was were be been to of in on at for and or my our your
i we it its this that with from very really not just please can cant cannot
again still now has have had do does did am help hi hello hey issue problem need
get got getting since today yesterday morning percent pct me us you they there
here so but if then also will would could should keep keeps keeping""".split())

# Words that mean the same thing for matching purposes.
SYN = {
    # network
    "wifi": "network", "internet": "network", "ethernet": "network", "lan": "network",
    "wlan": "network", "connectivity": "network", "dns": "network",
    # email
    "mail": "email", "outlook": "email", "inbox": "email", "mailbox": "email",
    # printing
    "printer": "print", "printing": "print",
    # slowness / hanging
    "sluggish": "slow", "lag": "slow", "laggy": "slow", "delay": "slow",
    "hung": "stuck", "frozen": "stuck", "froze": "stuck", "freezing": "stuck",
    "hanging": "stuck", "unresponsive": "stuck",
    # security
    "cert": "certificate", "ssl": "certificate", "tls": "certificate",
    "https": "certificate",
    "2fa": "mfa", "otp": "mfa", "authenticator": "mfa", "factor": "mfa",
    # database / memory / storage
    "db": "database", "sql": "database", "mysql": "database", "postgres": "database",
    "ram": "memory", "oom": "memory",
    "storage": "disk", "hdd": "disk", "ssd": "disk",
    # accounts
    "pwd": "password", "passwd": "password", "passcode": "password",
    "lockout": "lock", "login": "signin", "logon": "signin", "sign": "signin",
    "log": "signin",
    # web
    "site": "website", "web": "website", "webpage": "website",
    "permissions": "permission", "perm": "permission",
    "crashing": "crash", "crashes": "crash", "crashed": "crash",
}


def stem(w):
    if w in SYN:
        return SYN[w]
    s = w
    if len(s) > 5 and s.endswith("ing"):
        s = s[:-3]
    elif len(s) > 4 and s.endswith("ed"):
        s = s[:-2]
    elif len(s) > 4 and s.endswith(("shes", "ches", "sses", "xes")):
        s = s[:-2]
    elif len(s) > 3 and s.endswith("s") and not s.endswith("ss"):
        s = s[:-1]
    if s != w and len(s) > 3 and s[-1] == s[-2] and s[-1] not in "lsz":
        s = s[:-1]  # dropping -> drop, stopped -> stop
    return SYN.get(s, s)


def tokens(text):
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in STOP or len(w) < 2 or w.isdigit():
            continue
        out.append(stem(w))
    return out


# ---------- SIMPLE VECTOR SEARCH over tickets (TF-IDF word vectors) ----------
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


# ---------- SIMULATED SYSTEM ----------
SIM_INIT = {
    "cpu": 98, "disk": 95, "vpn": "stale session", "account": "locked",
    "printer": "queue stuck", "network": "no IP address", "cache": "corrupted",
    "memory": 96, "cert": "expired", "mailbox": "sync stuck",
    "drive": "access denied", "db": 100, "mfa": "locked out",
}
ctx = {}


def new_run(tid, approved, simulate_failure):
    ctx.clear()
    ctx.update(tid=tid, approved=approved, escalated=None, undo=[],
               step_failed=None, simulate_failure=simulate_failure,
               sim=dict(SIM_INIT))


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


# ---------- AGENT TOOLS (generated from two small tables) ----------
# name: (state key, what it reads, unit)
CHECKS = {
    "check_cpu": ("cpu", "CPU usage percent of the server", "%"),
    "check_disk": ("disk", "disk usage percent of the server", "%"),
    "check_vpn": ("vpn", "status of the user's VPN connection", ""),
    "check_account": ("account", "status of the user's account (locked or active)", ""),
    "check_printer": ("printer", "status of the office printer", ""),
    "check_network": ("network", "status of the user's network connection", ""),
    "check_cache": ("cache", "state of the application cache", ""),
    "check_memory": ("memory", "memory usage percent of the server", "%"),
    "check_certificate": ("cert", "status of the website SSL certificate", ""),
    "check_mailbox": ("mailbox", "sync status of the user's mailbox", ""),
    "check_drive_access": ("drive", "user's access status on the shared drive", ""),
    "check_db_connections": ("db", "percent of database connections in use", "%"),
    "check_mfa": ("mfa", "status of the user's multi-factor authentication", ""),
}
# name: (state key, new value, what it does, risky?)
FIXES = {
    "clear_temp_files": ("disk", 41, "Delete temporary files and old logs to free disk space.", False),
    "reset_vpn_session": ("vpn", "healthy", "Clear a stale VPN session so the user can reconnect.", False),
    "unlock_user_account": ("account", "active", "Unlock a locked user account and send a password reset link.", False),
    "restart_service": ("cpu", 22, "Restart the web service.", True),
    "clear_print_queue": ("printer", "ready", "Clear the stuck print queue and restart the print spooler.", False),
    "renew_network_lease": ("network", "connected", "Renew the IP address lease and flush the DNS cache.", False),
    "clear_app_cache": ("cache", "clean", "Clear the corrupted application cache.", False),
    "kill_runaway_process": ("memory", 40, "Stop the process that is using too much memory.", True),
    "renew_certificate": ("cert", "valid", "Renew the expired SSL certificate.", True),
    "resync_mailbox": ("mailbox", "synced", "Force the mailbox to resync.", False),
    "grant_drive_access": ("drive", "granted", "Grant the user access to the shared drive.", True),
    "reset_connection_pool": ("db", 20, "Reset the database connection pool.", True),
    "reset_mfa_enrollment": ("mfa", "re-enrolled", "Reset multi-factor authentication so the user can enrol a new device.", True),
}


def make_check_tool(name, key, what, unit):
    def tool() -> str:
        v = ctx["sim"][key]
        tool_log(f"{name} -> {v}{unit}")
        return f"{what}: {v}{unit}"
    tool.__name__ = name
    tool.__doc__ = f"Return the current {what}."
    return tool


def make_fix_tool(name, key, new, what, risky):
    def tool() -> str:
        if risky and not ctx["approved"]:
            tool_log(f"{name} -> BLOCKED, no human approval")
            return "BLOCKED: needs human approval. Do not retry."
        err = apply_change(key, new, name)
        if err:
            return err
        tool_log(f"{name} -> done ({key} is now {new})")
        return f"Done: {what}"
    tool.__name__ = name
    tool.__doc__ = what + (" RISKY action that needs human approval." if risky
                           else " Safe action.")
    return tool


def escalate_to_human(reason: str) -> str:
    """Hand the ticket to a human engineer. Use when you cannot fix the
    issue or the problem is not an IT issue."""
    ctx["escalated"] = reason
    tool_log(f"escalate_to_human -> {reason}")
    return "Escalated to a human engineer"


TOOL_FUNCS = {n: make_check_tool(n, *spec) for n, spec in CHECKS.items()}
TOOL_FUNCS.update({n: make_fix_tool(n, *spec) for n, spec in FIXES.items()})

# ---------- RUNBOOKS (predefined, executable) ----------
# check/fix = the two tools the agent may use; verify = (state key, operator,
# target) re-checked by the CODE afterwards; keywords/examples = how the
# matcher recognises the problem; manual = assumed minutes for a human.
RUNBOOKS = {
    "clear_disk_space": dict(
        category="Storage", priority="medium", risky=False, manual=20,
        desc="Disk almost full: check disk usage, clear temp files, check disk usage again.",
        check="check_disk", fix="clear_temp_files", verify=("disk", "<", 80),
        keywords=["disk full", "disk space", "no space left", "low disk space",
                  "storage full", "drive is full", "out of space", "temp files",
                  "disk almost full", "disk usage high"],
        examples=["server disk is almost full", "cannot save files no space"]),
    "fix_vpn": dict(
        category="Network", priority="medium", risky=False, manual=15,
        desc="VPN not connecting: check VPN status, reset the stale VPN session, check VPN status again.",
        check="check_vpn", fix="reset_vpn_session", verify=("vpn", "==", "healthy"),
        keywords=["vpn", "vpn not connecting", "vpn disconnects", "cannot connect to vpn",
                  "remote access", "vpn tunnel", "vpn gateway", "vpn timeout",
                  "vpn session", "working from home cannot connect", "vpn client error"],
        examples=["my vpn keeps dropping", "unable to connect to the company vpn from home"]),
    "unlock_account": dict(
        category="Access", priority="medium", risky=False, manual=10,
        desc="User locked out or forgot password: check account status, unlock the account, check account status again.",
        check="check_account", fix="unlock_user_account", verify=("account", "==", "active"),
        keywords=["account locked", "locked out", "password reset", "forgot password",
                  "too many failed login attempts", "cannot log in", "cannot sign in",
                  "login failed", "account disabled", "reset my password"],
        examples=["i forgot my password and cannot log in",
                  "my account got locked after wrong password attempts"]),
    "restart_service": dict(
        category="Performance", priority="medium", risky=True, manual=30,
        desc="Website slow or service stuck: check CPU, restart the web service, check CPU again. Needs human approval.",
        check="check_cpu", fix="restart_service", verify=("cpu", "<", 80),
        keywords=["website slow", "site is slow", "website down", "site is down",
                  "server down", "high cpu", "cpu at 100 percent",
                  "server slow", "web server not responding", "service stuck",
                  "service hung", "website timeout", "page takes forever to load",
                  "application unresponsive", "server overloaded"],
        examples=["the website is very slow and cpu is at 98 percent",
                  "web service is hanging"]),

    "fix_network": dict(
        category="Network", priority="medium", risky=False, manual=15,
        desc="No internet or wifi problem: check network status, renew the IP lease and flush DNS, check network status again.",
        check="check_network", fix="renew_network_lease", verify=("network", "==", "connected"),
        keywords=["no internet", "wifi not working", "wifi connected but no internet",
                  "network down", "ethernet not connecting", "cannot browse websites",
                  "dns error", "no ip address", "limited connectivity",
                  "laptop cannot connect to wifi", "network drops"],
        examples=["my laptop says connected but there is no internet",
                  "wifi keeps disconnecting in the office"]),
    "clear_app_cache": dict(
        category="Application", priority="low", risky=False, manual=10,
        desc="App crashing or showing old data: check the cache, clear the application cache, check the cache again.",
        check="check_cache", fix="clear_app_cache", verify=("cache", "==", "clean"),
        keywords=["app keeps crashing", "application crashes on startup", "corrupted cache",
                  "clear cache", "page not loading properly", "blank screen",
                  "app stuck on loading", "old data showing", "outdated page",
                  "browser cache issue", "app shows error after update"],
        examples=["the app crashes every time i open it",
                  "dashboard shows old data even after refresh"]),
    "fix_memory_leak": dict(
        category="Performance", priority="high", risky=True, manual=25,
        desc="Server memory very high: check memory, stop the runaway process, check memory again. Needs human approval.",
        check="check_memory", fix="kill_runaway_process", verify=("memory", "<", 80),
        keywords=["memory leak", "out of memory", "high memory usage", "memory at 95 percent",
                  "ram full", "server running out of ram", "process using too much memory",
                  "swap usage high", "oom killed"],
        examples=["server memory keeps climbing until it crashes",
                  "one process is eating all the ram"]),
    "renew_certificate": dict(
        category="Security", priority="high", risky=True, manual=35,
        desc="SSL certificate expired: check the certificate, renew it, check the certificate again. Needs human approval.",
        check="check_certificate", fix="renew_certificate", verify=("cert", "==", "valid"),
        keywords=["ssl certificate expired", "certificate expired", "https not secure",
                  "browser says connection not private", "tls certificate error",
                  "website not secure warning", "certificate renewal", "expired cert",
                  "invalid certificate"],
        examples=["browser shows your connection is not private on our site",
                  "the https certificate has expired"]),
    "fix_email_sync": dict(
        category="Email", priority="medium", risky=False, manual=15,
        desc="Email not syncing: check the mailbox, force a resync, check the mailbox again.",
        check="check_mailbox", fix="resync_mailbox", verify=("mailbox", "==", "synced"),
        keywords=["not receiving emails", "outlook not syncing", "emails stuck in outbox",
                  "mailbox not updating", "inbox not refreshing", "email sync issue",
                  "calendar not syncing", "cannot send email", "outlook stuck on updating",
                  "emails delayed"],
        examples=["i have not received any email since morning",
                  "outlook says updating inbox forever"]),
    "grant_drive_access": dict(
        category="Access", priority="medium", risky=True, manual=20,
        desc="Shared drive access denied: check the user's access, grant access, check access again. Needs human approval.",
        check="check_drive_access", fix="grant_drive_access", verify=("drive", "==", "granted"),
        keywords=["access denied shared drive", "need access to folder",
                  "no permission to open file", "shared drive permission",
                  "cannot open shared folder", "request access to drive",
                  "you need permission to access", "folder access request",
                  "file permission error"],
        examples=["i get access denied when opening the finance shared folder",
                  "please give me access to the team drive"]),
    "reset_db_connections": dict(
        category="Database", priority="high", risky=True, manual=40,
        desc="Database connections exhausted: check connections, reset the connection pool, check connections again. Needs human approval.",
        check="check_db_connections", fix="reset_connection_pool", verify=("db", "<", 80),
        keywords=["database connections exhausted", "too many connections",
                  "connection pool full", "database timeout", "queries are timing out",
                  "slow database queries", "database not responding",
                  "db connection errors", "max connections reached"],
        examples=["app shows too many connections error from the database",
                  "database queries are timing out"]),
    "reset_mfa": dict(
        category="Security", priority="medium", risky=True, manual=20,
        desc="Lost phone or MFA not working: check MFA status, reset MFA enrolment, check MFA status again. Needs human approval.",
        check="check_mfa", fix="reset_mfa_enrollment", verify=("mfa", "==", "re-enrolled"),
        keywords=["lost my phone", "new phone authenticator", "mfa locked out",
                  "two factor code not working", "2fa not working",
                  "verification code not arriving", "cannot approve sign in",
                  "authenticator app reset", "otp not received", "reset mfa"],
        examples=["i got a new phone and cannot use the authenticator app",
                  "my two factor codes are rejected"]),
}
OPS = {"<": operator.lt, "==": operator.eq}


def tools_for(rb):
    """Only the tools this runbook needs: fewer wrong choices, safer agent."""
    r = RUNBOOKS[rb]
    return [TOOL_FUNCS[r["check"]], TOOL_FUNCS[r["fix"]], escalate_to_human]


def verify_runbook(rb, sim):
    key, op, target = RUNBOOKS[rb]["verify"]
    val = sim[key]
    return OPS[op](val, target), f"{key} is {val} (target {op} {target})"


AGENT_SYSTEM = """You are an IT incident agent executing a runbook. Use your
tools to carry out the runbook steps in order, and re-check the metric
afterwards. If you cannot fix it, or it is not an IT issue, call
escalate_to_human. Never retry a blocked or failed action. When done, reply
with a short one-line resolution note for the ticket."""


def approved_custom():
    return db.execute("SELECT * FROM custom_runbooks WHERE status='Approved'").fetchall()


def describe(name):
    if name in RUNBOOKS:
        return RUNBOOKS[name]["desc"]
    row = db.execute("SELECT description FROM custom_runbooks WHERE name=?", (name,)).fetchone()
    return (row["description"] + " (manual steps, recommend only)") if row else name


# ---------- RUNBOOK MATCHING (local, free, instant) ----------
def runbook_profiles():
    """Symptom phrases for each runbook: built-in plus approved learned ones."""
    prof = {}
    for name, rb in RUNBOOKS.items():
        prof[name] = [name.replace("_", " ")] + rb["keywords"] + rb["examples"]
    for c in approved_custom():
        prof[c["name"]] = [c["name"].replace("_", " "), c["description"], c["steps"]]
    return prof


def build_index(profiles):
    feats, df_u, df_b = {}, Counter(), Counter()
    for name, phrases in profiles.items():
        U, B = set(), set()
        for p in phrases:
            t = tokens(p)
            U.update(t)
            B.update(zip(t, t[1:]))  # phrases such as "access denied"
        feats[name] = (U, B)
        df_u.update(U)
        df_b.update(B)
    n = len(profiles) or 1
    idf_u = {w: math.log(n / c) + 1 for w, c in df_u.items()}
    idf_b = {b: math.log(n / c) + 1 for b, c in df_b.items()}
    return feats, idf_u, idf_b


def match_runbooks(text, boosts=None):
    """Score every runbook: the share of the ticket's important words (and
    phrases) that this runbook's symptoms explain. Rare words count more."""
    feats, idf_u, idf_b = build_index(runbook_profiles())
    vocab = set(idf_u) | set(SYN)
    t = []
    for w in tokens(text):  # typo tolerance: 'pritner' -> 'printer' -> 'print'
        if w not in idf_u and len(w) >= 5:
            close = difflib.get_close_matches(w, vocab, n=1, cutoff=0.84)
            if close:
                w = SYN.get(close[0], close[0])
        t.append(w)
    U, B = set(t), set(zip(t, t[1:]))
    mass = sum(idf_u.get(w, 1.0) for w in U) or 1.0
    out = []
    for name, (pu, pb) in feats.items():
        mu = sorted(w for w in U if w in pu)
        mb = [b for b in B if b in pb]
        num = sum(idf_u[w] for w in mu)
        bonus = sum(idf_b[b] for b in mb)
        score = (num + bonus) / (mass + bonus)
        evidence = len(mu) + len(mb)
        if evidence == 1:  # a single shared word is weak evidence
            score *= 0.6
        if boosts and evidence:  # runbooks that fixed similar tickets before
            score = min(1.0, score + boosts.get(name, 0.0))
        out.append({"name": name, "score": score, "evidence": evidence,
                    "matched": mu + [" ".join(b) for b in mb]})
    out.sort(key=lambda x: -x["score"])
    return out


def fast_decision(matches):
    """An obvious match: strong score, clear lead, enough evidence."""
    if not matches:
        return None
    top = matches[0]
    second = matches[1]["score"] if len(matches) > 1 else 0.0
    if (top["score"] >= FAST_SCORE and top["score"] - second >= FAST_MARGIN
            and top["evidence"] >= FAST_MIN_EVIDENCE):
        return top
    return None


HIGH_WORDS = {"urgent", "asap", "critical", "outage", "down", "everyone",
              "production", "immediately", "emergency"}


def priority_for(text, rb):
    if HIGH_WORDS & set(re.findall(r"[a-z]+", text.lower())):
        return "high"
    return RUNBOOKS[rb]["priority"] if rb in RUNBOOKS else "medium"


def shortlist(matches):
    """Top 3 candidates for the AI; if nothing matches well, show it everything."""
    if matches and matches[0]["score"] >= SHORTLIST_MIN:
        return [m for m in matches[:3] if m["score"] > 0]
    return matches


def calibrate(rb, conf, matches):
    """Cross-check the AI's choice against the local match."""
    if not matches or matches[0]["score"] < 0.35 or matches[0]["evidence"] < 2:
        return conf, "AI decision, no strong local match"
    top = matches[0]
    if rb == top["name"]:
        return min(0.99, conf + 0.1), "AI and local match agree (+10%)"
    if top["score"] >= FAST_SCORE and rb != "none":
        return conf * 0.8, f"AI chose {rb} but local match prefers {top['name']} (-20%)"
    return conf, "AI decision, local match weaker"


# ---------- STEP 1: TRIAGE ----------
def triage(text, similar, candidates):
    lines = []
    for m in candidates:
        lines.append(f"- {m['name']} (local match {round(m['score'] * 100)}%"
                     + (f", matched: {', '.join(m['matched'])}" if m["matched"] else "")
                     + f"): {describe(m['name'])}")
    past = "\n".join(
        f"- {s['description']} -> runbook {s['runbook']}, outcome: {s['status']}"
        + (f", human fix: {s['human_note']}" if s["human_note"] else "")
        for s in similar) or "none"
    prompt = f"""You are an IT incident triage agent.
Ticket: {text}
Candidate runbooks (a local matcher already ranked them):
{chr(10).join(lines) or 'none'}
Similar past incidents:
{past}
Reply ONLY with JSON having these keys:
category, priority (low/medium/high),
runbook (a name from the candidates, or "none"),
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

def gemini_translate_intent(text):
    """
    Uses Gemini to act as a pure translator/classifier.
    It reads any phrasing and maps it to exactly one of the built-in runbook categories.
    """
    # Get the list of valid runbook names to prevent hallucinations
    valid_runbooks = list(RUNBOOKS.keys())
    
    prompt = f"""
    You are an IT intent translator. A user has described an IT problem using their own words.
    Your job is to map their statement to the most appropriate runbook category from the list below.
    
    Valid Runbook Categories:
    {json.dumps(valid_runbooks, indent=2)}
    
    Rules:
    1. If the statement clearly matches a category, return that exact category name.
    2. If the statement is vague, unrelated to IT, or requires a custom action, return "none".
    3. Do NOT return any other text besides the JSON object.
    
    User Statement: "{text}"
    
    Reply ONLY with JSON in this exact format:
    {{
      "category": "the_runbook_name_or_none",
      "confidence": 0.95,
      "reason": "Brief explanation of why this category was chosen."
    }}
    """
    
    try:
        # We use temperature 0.1 so it is deterministic and doesn't guess wildly
        resp = client.models.generate_content(
            model=MODEL, 
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "temperature": 0.1
            }
        )
        data = json.loads(resp.text)
        return data
    except Exception as e:
        return {"category": "none", "confidence": 0.0, "reason": f"Translation failed: {e}"}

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
    config = types.GenerateContentConfig(system_instruction=AGENT_SYSTEM,
                                         tools=tools_for(rb))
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
    ok, detail = verify_runbook(rb, ctx["sim"])
    audit(tid, f"VERIFY {'passed' if ok else 'FAILED'}: {detail}")
    if not ok:
        fail_and_rollback(tid, f"Verification failed ({detail})")
        return
    update(tid, status="Resolved", stage=3, summary=note, resolved_ts=time.time())
    audit(tid, "RESOLVED: ticket updated with resolution status")
    resolve_children(tid, note)
    notify(tid, f"Resolved automatically by the agent. {note}")


def handle_ticket(text, simulate_fail=False, fast_path=True):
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

    # Similar past incidents (vector search): context for the AI, and a boost
    # for runbooks that fixed similar tickets before.
    hits = find_similar(text, past_resolved(tid), SIM_THRESHOLD, top=3)
    similar = [dict(get_ticket(i)) for i, _ in hits]
    boosts = {}
    if hits:
        audit(tid, "SIMILAR past incidents: "
                   + ", ".join(f"#{i} ({round(s * 100)}%)" for i, s in hits))
        for i, s in hits:
            r = get_ticket(i)["runbook"]
            if r:
                boosts[r] = max(boosts.get(r, 0.0), 0.25 * s)

    # Local matching: free and instant.
        # --- GEMINI INTENT TRANSLATION ---
    audit(tid, "TRIAGE calling Gemini to translate user intent...")
    translation = gemini_translate_intent(text)
    rb = translation.get("category", "none")
    conf = float(translation.get("confidence", 0.0))
    reason = translation.get("reason", "No reason provided")
    
    if rb not in RUNBOOKS:
        rb = "none"
        conf = 0.0
        
    cat = RUNBOOKS[rb]["category"] if rb in RUNBOOKS else "Unknown"
    prio = priority_for(text, rb) if rb in RUNBOOKS else "medium"
    
    audit(tid, f"TRIAGE (Gemini translated) category={cat}, "
               f"priority={prio}, runbook={rb}, "
               f"confidence={round(conf * 100)}% [{reason}]")
               
    t = {"category": cat, "priority": prio, "runbook": rb, "reason": reason}
    update(tid, stage=1, category=t.get("category"), priority=t.get("priority"),
           runbook=rb, confidence=conf, summary=t.get("reason"))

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
    manual_min = sum(RUNBOOKS.get(r["runbook"], {}).get("manual", DEFAULT_MANUAL)
                     for r in rows)
    one = lambda q: db.execute(q).fetchone()[0]
    return {
        "n": n,
        "avg_agent_sec": agent_sec / n if n else 0.0,
        "avg_manual_min": manual_min / n if n else 0.0,
        "saved_min": manual_min - agent_sec / 60,
        "duplicates": one("SELECT COUNT(*) FROM tickets WHERE parent_id IS NOT NULL"),
        "rollbacks": one("SELECT COUNT(*) FROM tickets WHERE rolled_back=1"),
        "ai_calls_saved": one("SELECT COUNT(*) FROM audit WHERE event LIKE 'TRIAGE (fast path%'"),
    }


# ---------- USER INTERFACE (glassmorphism) ----------
GLASS_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, .stApp { font-family: 'Inter', system-ui, -apple-system, sans-serif; }

/* --- glowing background that the glass blurs --- */
.stApp {
  background: linear-gradient(135deg, #0b0720 0%, #150d3a 45%, #0a1f3d 100%);
  color: #f5f3ff;
}
.stApp::before {
  content: ""; position: fixed; inset: -10%; z-index: 0; pointer-events: none;
  background:
    radial-gradient(420px 420px at 12% 18%, rgba(139,92,246,.60), transparent 70%),
    radial-gradient(380px 380px at 88% 12%, rgba(56,189,248,.45), transparent 70%),
    radial-gradient(460px 460px at 72% 88%, rgba(236,72,153,.38), transparent 70%),
    radial-gradient(340px 340px at 8% 85%, rgba(34,211,238,.30), transparent 70%);
  animation: drift 22s ease-in-out infinite alternate;
}
@keyframes drift {
  from { transform: translate3d(0,0,0) scale(1); }
  to   { transform: translate3d(2.5%,-2%,0) scale(1.08); }
}
[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.block-container { position: relative; z-index: 1; padding-top: 2rem; max-width: 1250px; }

/* --- text colours --- */
.stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
[data-testid="stWidgetLabel"] p, [data-testid="stCaptionContainer"],
[data-testid="stMarkdownContainer"] { color: #f5f3ff !important; }
[data-testid="stCaptionContainer"] { color: #c4b5fd !important; }
h2, h3 { font-weight: 650; letter-spacing: -0.01em; }

/* --- INPUT TEXT FIX --- */
.stTextArea textarea, .stTextInput input, [data-baseweb="select"] > div {
  background: #1a1a2e !important; 
  border: 1px solid rgba(255,255,255,.22) !important;
  border-radius: 14px !important;
  color: #ffffff !important; 
  -webkit-text-fill-color: #ffffff !important; 
}
.stTextArea textarea::placeholder, .stTextInput input::placeholder {
  color: #94a3b8 !important; 
  -webkit-text-fill-color: #94a3b8 !important;
}
.stTextArea textarea:focus, .stTextInput input:focus {
  border-color: rgba(196,181,253,.9) !important;
  box-shadow: 0 0 0 3px rgba(139,92,246,.30) !important;
}
.stCheckbox p, .stRadio p { color: #f5f3ff !important; }

/* --- AGGRESSIVE EXPANDER FIX --- */
/* Forces the header, icon, and text to be white/light purple */
[data-testid="stExpander"] summary, 
[data-testid="stExpander"] summary * {
    color: #f5f3ff !important;
}
/* Forces the background of the expanded body to be dark glass, not white */
[data-testid="stExpander"] > div:last-child {
    background-color: rgba(15, 23, 42, 0.8) !important;
    border-radius: 0 0 16px 16px !important;
}
/* Force all text inside the expanded body to be white */
[data-testid="stExpander"] > div:last-child * {
    color: #f5f3ff !important;
}

/* --- FIX FOR WARNING BOX (Change to black) --- */
[data-testid="stExpander"] [data-testid="stAlert"] {
    background-color: #ffcc00 !important; /* Yellow background */
    border: 1px solid #e6b800 !important;
}
[data-testid="stExpander"] [data-testid="stAlert"] p,
[data-testid="stExpander"] [data-testid="stAlert"] * {
    color: #000000 !important; /* Black text */
}
[data-testid="stExpander"] [data-testid="stAlert"] svg {
    fill: #000000 !important; /* Black icon */
}

/* --- glass cards --- */
[class*="st-key-glass"] {
  background: linear-gradient(145deg, rgba(255,255,255,.12), rgba(255,255,255,.04));
  backdrop-filter: blur(18px) saturate(170%);
  -webkit-backdrop-filter: blur(18px) saturate(170%);
  border: 1px solid rgba(255,255,255,.20);
  border-radius: 22px;
  padding: 1.1rem 1.3rem;
  box-shadow: 0 10px 40px rgba(0,0,0,.35), inset 0 1px 0 rgba(255,255,255,.22);
  margin-bottom: 1rem;
}

/* --- sidebar --- */
[data-testid="stSidebar"] {
  background: rgba(255,255,255,.05);
  backdrop-filter: blur(22px); -webkit-backdrop-filter: blur(22px);
  border-right: 1px solid rgba(255,255,255,.12);
}
[data-testid="stSidebar"] > div:first-child { background: transparent; }
[data-testid="stForm"] { border: none; padding: 0; }

/* --- buttons --- */
.stButton > button, [data-testid="stFormSubmitButton"] > button,
button[kind="secondary"], button[kind="primary"], button[kind="secondaryFormSubmit"] {
  background: linear-gradient(135deg, rgba(139,92,246,.85), rgba(37,99,235,.85));
  color: #fff !important;
  border: 1px solid rgba(255,255,255,.28); border-radius: 14px;
  padding: .5rem 1.2rem; font-weight: 600;
  box-shadow: 0 6px 20px rgba(99,102,241,.35), inset 0 1px 0 rgba(255,255,255,.3);
  transition: transform .15s ease, box-shadow .15s ease;
}
.stButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover {
  transform: translateY(-1px);
  box-shadow: 0 10px 28px rgba(99,102,241,.55), inset 0 1px 0 rgba(255,255,255,.35);
  color: #fff !important; border-color: rgba(255,255,255,.5);
}

/* --- tabs --- */
[data-baseweb="tab-list"] {
  gap: 6px; background: rgba(255,255,255,.07); padding: 6px; border-radius: 16px;
  border: 1px solid rgba(255,255,255,.14); width: fit-content;
  backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
}
button[data-baseweb="tab"] {
  border-radius: 12px; padding: 8px 18px; color: #c4b5fd !important; background: transparent;
}
button[data-baseweb="tab"][aria-selected="true"] {
  background: rgba(255,255,255,.16); color: #fff !important;
  box-shadow: inset 0 1px 0 rgba(255,255,255,.25);
}
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] { display: none; }

/* --- misc streamlit widgets --- */
[data-testid="stAlert"], [data-testid="stExpander"] details {
  background: rgba(255,255,255,.07); border: 1px solid rgba(255,255,255,.16);
  border-radius: 16px; backdrop-filter: blur(12px);
}
[data-testid="stStatus"], [data-testid="stStatusWidget"] { border-radius: 16px; }

/* --- custom pieces --- */
.hero h1 {
  font-size: 2.2rem; font-weight: 700; margin: 0; letter-spacing: -0.02em;
  background: linear-gradient(90deg, #e9d5ff, #7dd3fc);
  -webkit-background-clip: text; background-clip: text;
  -webkit-text-fill-color: transparent;
}
.hero p { color: #c4b5fd; margin: .3rem 0 1rem; }
.stat {
  text-align: center; padding: 16px 8px; border-radius: 18px;
  background: rgba(255,255,255,.07); border: 1px solid rgba(255,255,255,.16);
  box-shadow: inset 0 1px 0 rgba(255,255,255,.18);
}
.stat .num { font-size: 2rem; font-weight: 700; color: #fff; line-height: 1.1; }
.stat .lbl { font-size: .72rem; letter-spacing: .1em; text-transform: uppercase; color: #c4b5fd; margin-top: 4px; }
.scroll { overflow-x: auto; }
.gtable { width: 100%; border-collapse: separate; border-spacing: 0 6px; font-size: .88rem; }
.gtable th { text-align: left; color: #c4b5fd; font-weight: 600; font-size: .7rem;
  letter-spacing: .1em; text-transform: uppercase; padding: 4px 12px; }
.gtable td { padding: 10px 12px; background: rgba(255,255,255,.06); color: #f5f3ff; vertical-align: top; }
.gtable td:first-child { border-radius: 12px 0 0 12px; }
.gtable td:last-child { border-radius: 0 12px 12px 0; }
.gtable tr:hover td { background: rgba(255,255,255,.12); }
.pill { display: inline-block; padding: 3px 12px; border-radius: 999px; font-size: .78rem;
  font-weight: 600; border: 1px solid rgba(255,255,255,.2); white-space: nowrap; }
.pill.ok   { background: rgba(16,185,129,.22); color: #6ee7b7; }
.pill.bad  { background: rgba(244,63,94,.24);  color: #fda4af; }
.pill.wait { background: rgba(245,158,11,.24); color: #fcd34d; }
.pill.run  { background: rgba(59,130,246,.26); color: #93c5fd; }
.pill.dup  { background: rgba(167,139,250,.26); color: #ddd6fe; }
.pill.info { background: rgba(255,255,255,.10); color: #e2e8f0; }
.chip { display: inline-block; padding: 6px 16px; border-radius: 999px; font-size: .82rem;
  font-weight: 600; border: 1px solid rgba(255,255,255,.2); }
.chip.done { background: rgba(16,185,129,.25); color: #6ee7b7; }
.chip.cur  { background: rgba(59,130,246,.32); color: #bfdbfe; box-shadow: 0 0 16px rgba(59,130,246,.5); }
.chip.bad  { background: rgba(244,63,94,.30);  color: #fecdd3; }
.chip.todo { background: rgba(255,255,255,.06); color: #cbd5e1; }
.arrow { color: #a78bfa; margin: 0 6px; }
/* --- EXPANDER GLASSMORPHISM FIX --- */
/* Remove default Streamlit background/borders from the expander */
[data-testid="stExpander"] details {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}

/* Apply glassmorphism to the actual expander box */
[data-testid="stExpander"] {
    background: linear-gradient(145deg, rgba(255,255,255,.12), rgba(255,255,255,.04)) !important;
    backdrop-filter: blur(18px) saturate(170%) !important;
    -webkit-backdrop-filter: blur(18px) saturate(170%) !important;
    border: 1px solid rgba(255,255,255,.20) !important;
    border-radius: 16px !important;
    box-shadow: 0 10px 40px rgba(0,0,0,.35), inset 0 1px 0 rgba(255,255,255,.22) !important;
    overflow: hidden; /* Keeps the rounded corners clean */
}

/* Ensure the header (summary) doesn't have a conflicting background */
[data-testid="stExpander"] summary {
    background: transparent !important;
    border: none !important;
}

/* Ensure the body content doesn't have a solid color */
[data-testid="stExpander"] > div {
    background: transparent !important;
}

/* Keep text white and warning box black/yellow inside the glass */
[data-testid="stExpander"] summary, 
[data-testid="stExpander"] summary *,
[data-testid="stExpander"] > div * {
    color: #f5f3ff !important;
}
[data-testid="stExpander"] [data-testid="stAlert"] {
    background-color: #ffcc00 !important;
    border: 1px solid #e6b800 !important;
}
[data-testid="stExpander"] [data-testid="stAlert"] * {
    color: #000000 !important;
}
[data-testid="stExpander"] [data-testid="stAlert"] svg {
    fill: #000000 !important;
}
"""


def pill_class(status):
    s = status or ""
    if s.startswith("Resolved"):
        return "ok"
    if s.startswith("Escalated"):
        return "bad"
    if s in ("Awaiting approval", "Runbook recommended"):
        return "wait"
    if s.startswith("Grouped"):
        return "dup"
    if s in ("Running runbook", "New"):
        return "run"
    return "info"


def cell(col, v):
    if v is None or v == "":
        return "&ndash;"
    if col == "status":
        return f"<span class='pill {pill_class(str(v))}'>{escape(str(v))}</span>"
    if col == "approval":
        return f"<span class='pill {'wait' if str(v).startswith('needs') else 'ok'}'>{escape(str(v))}</span>"
    if col == "confidence":
        try:
            return f"{round(float(v) * 100)}%"
        except (TypeError, ValueError):
            pass
    return escape(str(v))


def glass_table(rows):
    """HTML table. Every value is escaped, so ticket text cannot inject HTML."""
    rows = [dict(r) for r in rows]
    if not rows:
        return ""
    cols = list(rows[0].keys())
    head = "".join(f"<th>{escape(c.replace('_', ' '))}</th>" for c in cols)
    body = "".join("<tr>" + "".join(f"<td>{cell(c, r[c])}</td>" for c in cols) + "</tr>"
                   for r in rows)
    return (f"<div class='scroll'><table class='gtable'><thead><tr>{head}</tr></thead>"
            f"<tbody>{body}</tbody></table></div>")


def stat_card(value, label):
    return f"<div class='stat'><div class='num'>{escape(str(value))}</div><div class='lbl'>{escape(label)}</div></div>"


def pipeline_html(stage, status):
    parts = []
    for i, name in enumerate(STAGES):
        if status.startswith("Escalated") and i == stage:
            cls = "bad"      # stopped here
        elif status.startswith("Resolved") or i < stage:
            cls = "done"     # finished
        elif i == stage:
            cls = "cur"      # current
        else:
            cls = "todo"     # not reached
        parts.append(f"<span class='chip {cls}'>{name}</span>")
    return "<span class='arrow'>&rsaquo;</span>".join(parts)


st.markdown(f"<style>{GLASS_CSS}</style>", unsafe_allow_html=True)

# ----- Sidebar: submit a ticket -----
# ----- Sidebar: submit a ticket -----
with st.sidebar:
    st.markdown("<div class='hero'><h1 style='font-size:1.6rem'>Incident Agent</h1>"
                "<p>Autonomous IT triage</p></div>", unsafe_allow_html=True)
    
    # --- NEW: Clear Logs Section ---
    with st.expander("⚠️ Database Administration"):
        st.warning("This will permanently delete all tickets, audit logs, and learned runbooks.")
        confirm_clear = st.checkbox("I understand, clear all data")
        if st.button("Clear All Logs & Tickets", type="primary", disabled=not confirm_clear):
            # Delete data from all tables
            db.execute("DELETE FROM tickets")
            db.execute("DELETE FROM audit")
            db.execute("DELETE FROM alerts")
            db.execute("DELETE FROM custom_runbooks")
            db.commit()
            st.success("Database cleared successfully!")
            time.sleep(1)  # Brief pause so the user sees the success message
            st.rerun()
    # -------------------------------

    with st.container(key="glass_form"):
        with st.form("new_ticket", clear_on_submit=True):
            text = st.text_area("Describe the IT problem", height=130)
            fast_on = st.checkbox("Fast local matching (skip the AI call when obvious)",
                                  value=True)
            sim_fail = st.checkbox("Simulate a failing step (demo rollback)")
            submitted = st.form_submit_button("Submit ticket")

# ----- Header -----
st.markdown("<div class='hero'><h1>IT BUDDY </h1>"
            "<p>Incident resolving agent</p>"
            "<p>Incident &rarr; Triage &rarr; Runbook &rarr; Resolved</p></div>",
            unsafe_allow_html=True)




if submitted and text.strip():
    with st.status("Agent is working...", expanded=True) as status:
        live["fn"] = status.write
        handle_ticket(text, simulate_fail=sim_fail, fast_path=fast_on)
        live["fn"] = None
        status.update(label="Agent finished", state="complete", expanded=False)

tab_dash, tab_tickets, tab_books = st.tabs(["Dashboard", "Tickets", "Runbooks"])

# ================= DASHBOARD =================
with tab_dash:
    allrows = db.execute("SELECT status, stage FROM tickets WHERE parent_id IS NULL").fetchall()
    with st.container(key="glass_pipeline"):
        st.subheader("Live pipeline")
        cols = st.columns(4)
        for i, name in enumerate(STAGES):
            cols[i].markdown(stat_card(sum(1 for r in allrows if r["stage"] == i), name),
                             unsafe_allow_html=True)
        waiting = sum(1 for r in allrows if r["status"] == "Awaiting approval")
        escalated = sum(1 for r in allrows if r["status"].startswith("Escalated"))
        st.caption(f"Awaiting approval: {waiting}  |  Escalated to human: {escalated}")

    m = compute_metrics()
    with st.container(key="glass_mttr"):
        st.subheader("Time saved (MTTR)")
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(stat_card(f"{m['avg_agent_sec']:.1f} s", "Agent avg time"), unsafe_allow_html=True)
        c2.markdown(stat_card(f"{m['avg_manual_min']:.0f} min", "Manual avg (assumed)"), unsafe_allow_html=True)
        c3.markdown(stat_card(f"{m['saved_min']:.0f} min", "Time saved"), unsafe_allow_html=True)
        c4.markdown(stat_card(m["ai_calls_saved"], "AI calls saved"), unsafe_allow_html=True)
        st.caption(
            f"Auto-resolved: {m['n']}  |  Duplicates grouped: {m['duplicates']}  |  "
            f"Rollbacks: {m['rollbacks']}. Manual time is an assumed estimate per runbook "
            "type, and agent time includes any wait for human approval.")
        if m["n"]:
            st.bar_chart(pd.DataFrame(
                {"minutes": {"Agent": m["avg_agent_sec"] / 60,
                             "Manual (assumed)": m["avg_manual_min"]}}), color="#a78bfa")

    with st.container(key="glass_alerts"):
        st.subheader("Slack / Teams alerts")
        alert_rows = db.execute(
            "SELECT ts AS time, channel, message FROM alerts ORDER BY id DESC LIMIT 8").fetchall()
        if alert_rows:
            st.markdown(glass_table(alert_rows), unsafe_allow_html=True)
            st.caption("Set SLACK_WEBHOOK_URL or TEAMS_WEBHOOK_URL to send these to a real "
                       "channel. Without them, alerts show here as a demo feed.")
        else:
            st.caption("Alerts appear here when the agent acts or escalates.")

# ================= TICKETS =================
with tab_tickets:
    rows = db.execute(
        "SELECT id, description, status, runbook, confidence, parent_id AS grouped_under "
        "FROM tickets ORDER BY id DESC").fetchall()
    with st.container(key="glass_tickets"):
        st.subheader("Tickets")
        if rows:
            st.markdown(glass_table(rows), unsafe_allow_html=True)
        else:
            st.info("No tickets yet. Submit one from the sidebar.")

    if rows:
        with st.container(key="glass_detail"):
            st.subheader("Ticket details")
            tid = st.selectbox("Open ticket #", [r["id"] for r in rows])
            t = get_ticket(tid)
            st.markdown(pipeline_html(t["stage"], t["status"]), unsafe_allow_html=True)
            st.markdown(f"<p style='margin-top:12px'><b>Status:</b> "
                        f"<span class='pill {pill_class(t['status'])}'>{escape(t['status'])}</span></p>",
                        unsafe_allow_html=True)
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

        # How the agent matched this ticket
        if t["parent_id"] is None:
            top3 = [m_ for m_ in match_runbooks(t["description"]) if m_["score"] > 0][:3]
            if top3:
                with st.container(key="glass_match"):
                    st.subheader("How the agent matched this ticket")
                    st.markdown(glass_table([
                        {"runbook": m_["name"], "match": f"{round(m_['score'] * 100)}%",
                         "matched words": ", ".join(m_["matched"])} for m_ in top3]),
                        unsafe_allow_html=True)

        # Similar past incidents (vector search)
        hits = find_similar(t["description"], past_resolved(tid), SIM_THRESHOLD, top=3)
        if hits:
            with st.container(key="glass_similar"):
                st.subheader("Similar past incidents")
                st.markdown(glass_table([
                    {"ticket": i, "similarity": f"{round(s * 100)}%",
                     "description": get_ticket(i)["description"],
                     "outcome": get_ticket(i)["status"]} for i, s in hits]),
                    unsafe_allow_html=True)

        with st.container(key="glass_audit"):
            st.subheader("Audit log")
            log_rows = db.execute(
                "SELECT ts AS time, event FROM audit WHERE ticket_id=? ORDER BY id",
                (tid,)).fetchall()
            st.markdown(glass_table(log_rows), unsafe_allow_html=True)

# ================= RUNBOOKS =================
with tab_books:
    with st.container(key="glass_library"):
        st.subheader("Runbook library")
        st.caption("Built-in runbooks run through the agent. Runbooks drafted from resolved "
                   "tickets must be approved, and are then recommended as manual steps.")
        st.markdown(glass_table([
            {"runbook": n, "category": r["category"],
             "approval": "needs approval" if r["risky"] else "auto-run",
             "assumed manual min": r["manual"], "problem": r["desc"].split(":")[0]}
            for n, r in RUNBOOKS.items()]), unsafe_allow_html=True)
    for c in db.execute("SELECT * FROM custom_runbooks ORDER BY id DESC").fetchall():
        with st.container(key=f"glass_rb_{c['id']}"):
            st.markdown(f"**{c['name']}** &nbsp; <span class='pill "
                        f"{'ok' if c['status'] == 'Approved' else 'wait'}'>{escape(c['status'])}</span>",
                        unsafe_allow_html=True)
            st.caption(f"From ticket #{c['source_ticket']}: {c['description']}")
            st.text(c["steps"])
            if c["status"] == "Draft" and st.button(f"Approve draft '{c['name']}'",
                                                    key=f"appr_{c['id']}"):
                db.execute("UPDATE custom_runbooks SET status='Approved' WHERE id=?", (c["id"],))
                db.commit()
                st.rerun()
