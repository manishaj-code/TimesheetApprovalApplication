from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple


LOGS_DIR = Path(__file__).parent / "logs"
LOGS_DIR.mkdir(exist_ok=True)
STATE_FILE = LOGS_DIR / "trusted_template_state.json"


def _norm(s: Any) -> str:
    if s is None:
        return ""
    return " ".join(str(s).strip().lower().split())


def _sha(payload: Dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_state() -> Dict[str, Any]:
    if not STATE_FILE.exists():
        return {"streaks": {}, "last_template_by_identity": {}, "accepted_missing_fields_by_key": {}}
    try:
        data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        data.setdefault("streaks", {})
        data.setdefault("last_template_by_identity", {})
        data.setdefault("accepted_missing_fields_by_key", {})
        return data
    except Exception:
        return {"streaks": {}, "last_template_by_identity": {}, "accepted_missing_fields_by_key": {}}


def save_state(state: Dict[str, Any]) -> None:
    STATE_FILE.write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")


def identity_key(extracted: Dict[str, Any]) -> str:
    emp = _norm(extracted.get("employee_name"))
    client = _norm(extracted.get("client_name"))
    vendor = _norm(extracted.get("vendor_name"))
    return f"{emp}|{client}|{vendor}"


def compute_template_hash(extracted: Dict[str, Any], file_types: List[str] | None = None) -> str:
    """
    Structural template fingerprint proxy from normalized extraction:
    - table structure (rows/columns)
    - header labels
    - field layout signature (schema-key presence + file type family)
    """
    entries = extracted.get("daily_entries") or []
    start = extracted.get("start_date")
    end = extracted.get("end_date")

    period_span_days = 0
    try:
        if start and end:
            from datetime import date

            s = date.fromisoformat(str(start))
            e = date.fromisoformat(str(end))
            period_span_days = max(0, (e - s).days + 1)
    except Exception:
        period_span_days = 0

    # Stable template cues (avoid LLM-volatile values):
    # - table structure proxy from period span
    # - canonical header labels
    # - coarse layout signature from timesheet type + file type family
    table_rows = period_span_days
    table_cols = 4  # date/project/billing/hours in normalized view
    header_labels = sorted(
        [
            "employee_name",
            "client_name",
            "vendor_name",
            "timesheet_type",
            "start_date",
            "end_date",
            "total_hours",
            "timesheet_status",
            "approver_signature",
            "project_name",
            "billing_type",
            "work_date",
            "hours_worked",
        ]
    )
    file_type_signature = sorted([_norm(x) for x in (file_types or []) if x])
    has_project_table = bool(entries)

    structure = {
        "table_structure": {"rows": table_rows, "columns": table_cols},
        "header_labels": header_labels,
        "field_layout_signature": {
            "timesheet_type": _norm(extracted.get("timesheet_type")),
            "period_span_days": period_span_days,
            "has_project_table": has_project_table,
            "file_types": file_type_signature,
        },
    }
    return _sha(structure)


def _streak_key(identity: str, template_hash: str) -> str:
    return f"{identity}|{template_hash}"


def _reset_identity_streaks(state: Dict[str, Any], identity: str) -> None:
    prefix = f"{identity}|"
    streaks = state.setdefault("streaks", {})
    for k in list(streaks.keys()):
        if k.startswith(prefix):
            streaks[k]["manual_approved_streak"] = 0
    accepted = state.setdefault("accepted_missing_fields_by_key", {})
    for k in list(accepted.keys()):
        if k.startswith(prefix):
            accepted[k] = []


def derive_trusted_context(extracted: Dict[str, Any], file_types: List[str] | None = None) -> Dict[str, Any]:
    """
    Derive trusted context automatically from persisted state.
    Also applies template-mismatch reset rule for identity.
    """
    state = load_state()
    identity = identity_key(extracted)
    template_hash = compute_template_hash(extracted, file_types=file_types)

    last_template = state.setdefault("last_template_by_identity", {}).get(identity)
    same_template = bool(last_template and last_template == template_hash)
    same_employee_client = bool(_norm(extracted.get("employee_name")) and _norm(extracted.get("client_name")))

    streak_entry = state.setdefault("streaks", {}).get(_streak_key(identity, template_hash), {})
    manual_streak = int(streak_entry.get("manual_approved_streak", 0))
    accepted_missing_fields = state.setdefault("accepted_missing_fields_by_key", {}).get(
        _streak_key(identity, template_hash), []
    )

    return {
        "identity_key": identity,
        "template_hash": template_hash,
        "manual_approved_streak": manual_streak,
        "same_template": same_template,
        "same_employee_client": same_employee_client,
        "accepted_missing_fields": accepted_missing_fields,
    }


def record_manual_review_outcome(
    *,
    identity: str,
    template_hash: str,
    action: str,
    data_corrected: bool = False,
    accepted_missing_fields: List[str] | None = None,
) -> None:
    """
    Update streak state from Review actions.
    Rules:
    - MANUAL approve + no correction => increment streak
    - reject OR data corrected => reset streak
    """
    state = load_state()
    streaks = state.setdefault("streaks", {})
    last = state.setdefault("last_template_by_identity", {})
    accepted_map = state.setdefault("accepted_missing_fields_by_key", {})

    key = _streak_key(identity, template_hash)
    prev_template = last.get(identity)
    if prev_template and prev_template != template_hash:
        # Apply template mismatch reset when an actual review outcome is recorded.
        _reset_identity_streaks(state, identity)
    current = int((streaks.get(key) or {}).get("manual_approved_streak", 0))

    if action == "MANUAL_APPROVE" and not data_corrected:
        current += 1
        streaks[key] = {"manual_approved_streak": current}
        last[identity] = template_hash
        approved_missing = sorted(set([str(x) for x in (accepted_missing_fields or []) if x]))
        if approved_missing:
            merged = sorted(set((accepted_map.get(key) or []) + approved_missing))
            accepted_map[key] = merged
        else:
            accepted_map.setdefault(key, [])
    else:
        # reject or corrected approval resets this streak
        streaks[key] = {"manual_approved_streak": 0}
        last[identity] = template_hash
        accepted_map[key] = []

    save_state(state)

