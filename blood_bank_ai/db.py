"""
Lightweight SQLite persistence and safe schema migration layer for BloodGrid AI.

Stores administrator redistribution decisions (Approve/Reject), Digital Twin
simulation history, and operational audit logs without disrupting existing
CSV-based demand and inventory datasets.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional, Union
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_DIR / "data" / "bloodgrid.db"


def _resolve_db_path(db_path: Optional[Union[str, Path]] = None) -> str:
    """Returns a writable SQLite path, falling back to /tmp if project data/ is read-only."""
    if db_path is not None:
        return str(db_path)
    try:
        DEFAULT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        # Verify directory is writable
        test_file = DEFAULT_DB_PATH.parent / ".write_probe"
        test_file.touch(exist_ok=True)
        test_file.unlink(missing_ok=True)
        return str(DEFAULT_DB_PATH)
    except OSError:
        return "/tmp/bloodgrid.db"


def get_connection(db_path: Optional[Union[str, Path]] = None) -> sqlite3.Connection:
    """Opens a SQLite connection and ensures schema initialization."""
    resolved = _resolve_db_path(db_path)
    conn = sqlite3.connect(resolved, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Optional[Union[str, Path]] = None) -> str:
    """Runs idempotent schema migrations and returns the resolved DB path."""
    resolved = _resolve_db_path(db_path)
    with sqlite3.connect(resolved, check_same_thread=False) as conn:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version INTEGER PRIMARY KEY,
                applied_at TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS redistribution_decisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                transfer_key TEXT UNIQUE NOT NULL,
                transfer_id TEXT NOT NULL,
                source_hospital TEXT NOT NULL,
                destination_hospital TEXT NOT NULL,
                blood_group TEXT NOT NULL,
                component TEXT NOT NULL,
                units INTEGER NOT NULL,
                priority TEXT NOT NULL,
                status TEXT NOT NULL,
                reason TEXT,
                reviewer TEXT DEFAULT 'Blood Bank Administrator',
                notes TEXT DEFAULT '',
                decided_at TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS simulation_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scenario_name TEXT NOT NULL,
                params_json TEXT NOT NULL,
                results_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                module TEXT NOT NULL,
                event_type TEXT NOT NULL,
                details TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        cur.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (1, ?)",
            (datetime.now(timezone.utc).isoformat(),),
        )
        conn.commit()
    return resolved


def save_redistribution_decision(
    transfer_key: str,
    transfer_id: str,
    source_hospital: str,
    destination_hospital: str,
    blood_group: str,
    component: str,
    units: int,
    priority: str,
    status: str,
    reason: str = "",
    reviewer: str = "Blood Bank Administrator",
    notes: str = "",
    db_path: Optional[Union[str, Path]] = None,
) -> None:
    """Persists an administrator Approve or Reject decision for a transfer recommendation."""
    init_db(db_path)
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO redistribution_decisions (
                transfer_key, transfer_id, source_hospital, destination_hospital,
                blood_group, component, units, priority, status, reason,
                reviewer, notes, decided_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(transfer_key) DO UPDATE SET
                status = excluded.status,
                reviewer = excluded.reviewer,
                notes = excluded.notes,
                decided_at = excluded.decided_at
            """,
            (
                transfer_key,
                transfer_id,
                source_hospital,
                destination_hospital,
                blood_group,
                component,
                int(units),
                priority,
                status,
                reason,
                reviewer,
                notes,
                now_iso,
            ),
        )
        conn.execute(
            """
            INSERT INTO audit_events (module, event_type, details, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (
                "Smart Inventory Redistribution",
                f"Transfer {status}",
                f"{transfer_id}: {units}u {blood_group} ({component}) {source_hospital} -> {destination_hospital} | Notes: {notes or 'None'}",
                now_iso,
            ),
        )
        conn.commit()


def get_redistribution_decisions(db_path: Optional[Union[str, Path]] = None) -> pd.DataFrame:
    """Fetches all recorded redistribution review decisions ordered by most recent."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        df = pd.read_sql_query(
            """
            SELECT transfer_key, transfer_id, source_hospital, destination_hospital,
                   blood_group, component, units, priority, status, reason,
                   reviewer, notes, decided_at
            FROM redistribution_decisions
            ORDER BY id DESC
            """,
            conn,
        )
    return df


def clear_redistribution_decisions(db_path: Optional[Union[str, Path]] = None) -> None:
    """Clears stored redistribution review decisions (used when resetting demo state)."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM redistribution_decisions")
        conn.commit()


def save_simulation_run(
    scenario_name: str,
    params: Dict[str, Any],
    results_summary: Dict[str, Any],
    db_path: Optional[Union[str, Path]] = None,
) -> None:
    """Persists a Digital Twin emergency simulation run summary."""
    init_db(db_path)
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO simulation_runs (scenario_name, params_json, results_json, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (scenario_name, json.dumps(params), json.dumps(results_summary), now_iso),
        )
        conn.execute(
            """
            INSERT INTO audit_events (module, event_type, details, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (
                "Blood Network Digital Twin",
                "Simulation Completed",
                f"Scenario '{scenario_name}' | Surge +{params.get('demand_increase_pct', 0)}% | Duration {params.get('duration_days', 0)}d",
                now_iso,
            ),
        )
        conn.commit()


def get_simulation_runs(limit: int = 10, db_path: Optional[Union[str, Path]] = None) -> List[Dict[str, Any]]:
    """Retrieves recent Digital Twin simulation runs."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT id, scenario_name, params_json, results_json, created_at FROM simulation_runs ORDER BY id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
    output = []
    for r in rows:
        output.append(
            {
                "id": r["id"],
                "scenario_name": r["scenario_name"],
                "params": json.loads(r["params_json"]),
                "results": json.loads(r["results_json"]),
                "created_at": r["created_at"],
            }
        )
    return output


def log_audit_event(
    module: str,
    event_type: str,
    details: str,
    db_path: Optional[Union[str, Path]] = None,
) -> None:
    """Records an operational audit log entry."""
    init_db(db_path)
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    with get_connection(db_path) as conn:
        conn.execute(
            "INSERT INTO audit_events (module, event_type, details, created_at) VALUES (?, ?, ?, ?)",
            (module, event_type, details, now_iso),
        )
        conn.commit()


def get_audit_events(limit: int = 50, db_path: Optional[Union[str, Path]] = None) -> pd.DataFrame:
    """Returns recent operational audit log events."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        df = pd.read_sql_query(
            "SELECT id, module, event_type, details, created_at FROM audit_events ORDER BY id DESC LIMIT ?",
            conn,
            params=(int(limit),),
        )
    return df
