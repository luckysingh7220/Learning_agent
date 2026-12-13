"""SQLite persistence for authentication, learner profiles, saved plans, quizzes, and graded assignments."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple

from .schemas import LearnerProfile

PBKDF2_ITERATIONS = 200_000
USERNAME_RE = re.compile(r"^[a-zA-Z0-9_-]{3,30}$")
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def _connect(db_path: Path | str) -> Iterator[sqlite3.Connection]:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | str) -> None:
    """Create application tables if they do not exist."""
    with _connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                display_name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS user_profiles (
                user_id INTEGER PRIMARY KEY,
                profile_json TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS learning_plans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                version INTEGER NOT NULL,
                title TEXT NOT NULL,
                subject TEXT NOT NULL,
                effective_level TEXT NOT NULL,
                quality_score REAL NOT NULL,
                module_count INTEGER NOT NULL,
                state_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS quiz_attempts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                plan_id INTEGER,
                plan_version INTEGER NOT NULL,
                score REAL NOT NULL,
                topic_scores_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY (plan_id) REFERENCES learning_plans(id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS assignment_submissions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                plan_id INTEGER,
                module_title TEXT NOT NULL,
                assignment_title TEXT NOT NULL,
                topic TEXT NOT NULL,
                submission_text TEXT NOT NULL,
                score REAL NOT NULL,
                max_marks REAL NOT NULL,
                percentage REAL NOT NULL,
                criterion_scores_json TEXT NOT NULL,
                feedback TEXT NOT NULL,
                strengths_json TEXT NOT NULL,
                improvements_json TEXT NOT NULL,
                graded_via TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY (plan_id) REFERENCES learning_plans(id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS module_progress (
                user_id INTEGER NOT NULL,
                plan_id INTEGER NOT NULL,
                module_title TEXT NOT NULL,
                completed INTEGER NOT NULL DEFAULT 1,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (user_id, plan_id, module_title),
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY (plan_id) REFERENCES learning_plans(id) ON DELETE CASCADE
            );
            """
        )


def hash_password(password: str, salt: Optional[bytes] = None) -> str:
    """Hash a password using PBKDF2-HMAC-SHA256 with a random 16-byte salt."""
    salt_bytes = salt if salt is not None else os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_bytes, PBKDF2_ITERATIONS)
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt_bytes.hex()}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored PBKDF2 hash."""
    try:
        scheme, iter_str, salt_hex, hash_hex = stored_hash.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        iterations = int(iter_str)
        salt_bytes = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(hash_hex)
    except (ValueError, TypeError):
        return False
    candidate = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_bytes, iterations)
    return hmac.compare_digest(candidate, expected)


def validate_signup(
    username: str,
    display_name: str,
    email: str,
    password: str,
    confirm_password: Optional[str] = None,
) -> Optional[str]:
    """Validate signup fields and return an error message or None."""
    uname = username.strip()
    dname = display_name.strip()
    mail = email.strip()
    if not USERNAME_RE.match(uname):
        return "Username must be 3-30 characters using letters, numbers, '-' or '_'."
    if not dname:
        return "Display name is required."
    if not EMAIL_RE.match(mail):
        return "Please enter a valid email address."
    if len(password) < 6:
        return "Password must be at least 6 characters long."
    if confirm_password is not None and password != confirm_password:
        return "Passwords do not match."
    return None


def _row_to_user(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "id": int(row["id"]),
        "username": str(row["username"]),
        "display_name": str(row["display_name"]),
        "email": str(row["email"]),
        "created_at": str(row["created_at"]),
    }


def register_user(
    db_path: Path | str,
    username: str,
    display_name: str,
    email: str,
    password: str,
    confirm_password: Optional[str] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Register a new user and initialize a starter learner profile."""
    err = validate_signup(username, display_name, email, password, confirm_password)
    if err:
        return None, err

    init_db(db_path)
    uname = username.strip().lower()
    dname = display_name.strip()
    mail = email.strip().lower()
    now = _utc_now()
    pw_hash = hash_password(password)

    with _connect(db_path) as conn:
        existing = conn.execute(
            "SELECT username, email FROM users WHERE username = ? OR email = ?",
            (uname, mail),
        ).fetchone()
        if existing:
            if existing["username"] == uname:
                return None, "That username is already taken."
            return None, "An account with that email already exists."

        cur = conn.execute(
            "INSERT INTO users (username, display_name, email, password_hash, created_at) VALUES (?, ?, ?, ?, ?)",
            (uname, dname, mail, pw_hash, now),
        )
        user_id = int(cur.lastrowid)
        starter_profile = LearnerProfile(name=dname).model_dump()
        conn.execute(
            "INSERT INTO user_profiles (user_id, profile_json, updated_at) VALUES (?, ?, ?)",
            (user_id, json.dumps(starter_profile), now),
        )
        row = conn.execute("SELECT id, username, display_name, email, created_at FROM users WHERE id = ?", (user_id,)).fetchone()
        return _row_to_user(row), None


def authenticate_user(db_path: Path | str, identifier: str, password: str) -> Optional[Dict[str, Any]]:
    """Authenticate by username or email + password. Returns user dict or None."""
    ident = identifier.strip().lower()
    if not ident or not password:
        return None
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT id, username, display_name, email, password_hash, created_at FROM users WHERE username = ? OR email = ?",
            (ident, ident),
        ).fetchone()
        if not row or not verify_password(password, str(row["password_hash"])):
            return None
        return _row_to_user(row)


def save_user_profile(db_path: Path | str, user_id: int, profile: Dict[str, Any]) -> None:
    init_db(db_path)
    now = _utc_now()
    payload = json.dumps(profile)
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO user_profiles (user_id, profile_json, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET profile_json = excluded.profile_json, updated_at = excluded.updated_at
            """,
            (user_id, payload, now),
        )


def load_user_profile(db_path: Path | str, user_id: int) -> Optional[Dict[str, Any]]:
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute("SELECT profile_json FROM user_profiles WHERE user_id = ?", (user_id,)).fetchone()
        if not row:
            return None
        return json.loads(row["profile_json"])


def save_learning_plan(db_path: Path | str, user_id: int, version: int, state: Dict[str, Any]) -> int:
    init_db(db_path)
    cur = state.get("curriculum", {})
    profile = state.get("profile", {})
    analysis = state.get("analysis", {})
    review = state.get("review", {})
    title = str(cur.get("title") or f"Learning plan v{version}")
    subject = str(profile.get("subject") or "General")
    effective_level = str(analysis.get("effective_level") or profile.get("level") or "beginner")
    quality_score = float(review.get("score") or 0.0)
    module_count = len(cur.get("modules") or [])
    now = _utc_now()
    with _connect(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO learning_plans
                (user_id, version, title, subject, effective_level, quality_score, module_count, state_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (user_id, version, title, subject, effective_level, quality_score, module_count,
             json.dumps(state, default=str), now),
        )
        return int(cursor.lastrowid)


def list_learning_plans(db_path: Path | str, user_id: int) -> List[Dict[str, Any]]:
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, version, title, subject, effective_level, quality_score, module_count, created_at
            FROM learning_plans
            WHERE user_id = ?
            ORDER BY id DESC
            """,
            (user_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def load_learning_plan(db_path: Path | str, user_id: int, plan_id: int) -> Optional[Dict[str, Any]]:
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT id, version, title, subject, effective_level, quality_score, module_count, state_json, created_at
            FROM learning_plans
            WHERE id = ? AND user_id = ?
            """,
            (plan_id, user_id),
        ).fetchone()
        if not row:
            return None
        out = dict(row)
        out["state"] = json.loads(out.pop("state_json"))
        return out


def delete_learning_plan(db_path: Path | str, user_id: int, plan_id: int) -> bool:
    init_db(db_path)
    with _connect(db_path) as conn:
        cur = conn.execute("DELETE FROM learning_plans WHERE id = ? AND user_id = ?", (plan_id, user_id))
        return cur.rowcount > 0


def save_quiz_attempt(
    db_path: Path | str,
    user_id: int,
    plan_id: Optional[int],
    plan_version: int,
    score: float,
    topic_scores: Dict[str, float],
) -> int:
    init_db(db_path)
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO quiz_attempts (user_id, plan_id, plan_version, score, topic_scores_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (user_id, plan_id, plan_version, float(score), json.dumps(topic_scores), _utc_now()),
        )
        return int(cur.lastrowid)


def list_quiz_attempts(db_path: Path | str, user_id: int) -> List[Dict[str, Any]]:
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, plan_id, plan_version, score, topic_scores_json, created_at
            FROM quiz_attempts
            WHERE user_id = ?
            ORDER BY id DESC
            """,
            (user_id,),
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["topic_scores"] = json.loads(d.pop("topic_scores_json"))
            out.append(d)
        return out


def save_assignment_submission(
    db_path: Path | str,
    user_id: int,
    plan_id: Optional[int],
    module_title: str,
    assignment_title: str,
    topic: str,
    submission_text: str,
    evaluation: Dict[str, Any],
) -> int:
    init_db(db_path)
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO assignment_submissions (
                user_id, plan_id, module_title, assignment_title, topic, submission_text,
                score, max_marks, percentage, criterion_scores_json, feedback,
                strengths_json, improvements_json, graded_via, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                plan_id,
                module_title,
                assignment_title,
                topic,
                submission_text,
                float(evaluation["total_marks"]),
                float(evaluation["max_marks"]),
                float(evaluation["percentage"]),
                json.dumps(evaluation["criterion_scores"]),
                str(evaluation["overall_feedback"]),
                json.dumps(evaluation.get("strengths", [])),
                json.dumps(evaluation.get("improvements", [])),
                str(evaluation.get("via", "fallback")),
                _utc_now(),
            ),
        )
        return int(cur.lastrowid)


def list_assignment_submissions(
    db_path: Path | str, user_id: int, plan_id: Optional[int] = None
) -> List[Dict[str, Any]]:
    init_db(db_path)
    query = """
        SELECT id, plan_id, module_title, assignment_title, topic, submission_text,
               score, max_marks, percentage, criterion_scores_json, feedback,
               strengths_json, improvements_json, graded_via, created_at
        FROM assignment_submissions
        WHERE user_id = ?
    """
    params: List[Any] = [user_id]
    if plan_id is not None:
        query += " AND plan_id = ?"
        params.append(plan_id)
    query += " ORDER BY id DESC"
    with _connect(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["criterion_scores"] = json.loads(d.pop("criterion_scores_json"))
            d["strengths"] = json.loads(d.pop("strengths_json"))
            d["improvements"] = json.loads(d.pop("improvements_json"))
            out.append(d)
        return out


def set_module_completed(
    db_path: Path | str, user_id: int, plan_id: int, module_title: str, completed: bool
) -> None:
    init_db(db_path)
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO module_progress (user_id, plan_id, module_title, completed, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(user_id, plan_id, module_title)
            DO UPDATE SET completed = excluded.completed, updated_at = excluded.updated_at
            """,
            (user_id, plan_id, module_title, 1 if completed else 0, _utc_now()),
        )


def get_completed_modules(db_path: Path | str, user_id: int, plan_id: int) -> Set[str]:
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT module_title FROM module_progress WHERE user_id = ? AND plan_id = ? AND completed = 1",
            (user_id, plan_id),
        ).fetchall()
        return {str(r["module_title"]) for r in rows}


def get_user_dashboard_stats(db_path: Path | str, user_id: int) -> Dict[str, Any]:
    """Compute summary metrics and history series for the user dashboard."""
    plans = list_learning_plans(db_path, user_id)
    quizzes = list_quiz_attempts(db_path, user_id)
    assignments = list_assignment_submissions(db_path, user_id)

    avg_quiz = round(sum(q["score"] for q in quizzes) / len(quizzes), 1) if quizzes else None
    avg_assignment = round(sum(a["percentage"] for a in assignments) / len(assignments), 1) if assignments else None

    completed_count = 0
    if plans:
        latest_plan_id = plans[0]["id"]
        completed_count = len(get_completed_modules(db_path, user_id, latest_plan_id))

    return {
        "plans_count": len(plans),
        "quizzes_count": len(quizzes),
        "assignments_count": len(assignments),
        "avg_quiz_score": avg_quiz,
        "avg_assignment_score": avg_assignment,
        "latest_plan_completed_modules": completed_count,
        "plans": plans,
        "quizzes": quizzes,
        "assignments": assignments,
    }
