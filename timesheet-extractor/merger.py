"""
Multi-attachment merge logic.

After each file is extracted independently by the LLM, this module
groups results by employee + period, merges daily_entries across files,
fills null scalar fields from sibling files, and flags hour conflicts.
"""

from typing import Any, Dict, List
import re


_WEEK_ORDER = (
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
)


def _day_row_sort_key(day: dict) -> tuple:
    wd = str(day.get("work_date") or "").strip()
    if wd:
        return (0, wd)
    dn = str(day.get("day_name") or "").strip().lower()
    for i, w in enumerate(_WEEK_ORDER):
        if dn.startswith(w):
            return (1, f"{i:02d}")
    return (1, f"9{dn}")


def normalize_name(name: str | None) -> str:
    """Lowercase, strip, collapse spaces — for loose matching."""
    if not name:
        return ""
    return re.sub(r"\s+", " ", name.strip().lower())


def _group_key(extracted: dict) -> str:
    """
    Group files that belong to the same employee + period.
    Uses normalized employee_name + start_date + end_date.
    Falls back to 'unknown' if fields are missing.
    """
    emp   = normalize_name(extracted.get("employee_name")) or "unknown"
    start = str(extracted.get("start_date") or "")
    end   = str(extracted.get("end_date") or "")
    return f"{emp}|{start}|{end}"


def _first_non_null(*values):
    """Return the first value that is not None/empty."""
    for v in values:
        if v is not None and v != "" and v != []:
            return v
    return None


def merge_extractions(per_file_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Input : list of per-file dicts  { file, file_type, status, extracted, schema_error }
    Output: list of merged dicts    { files, file_types, status, extracted, conflicts, schema_error }

    Files that share the same employee + period are merged into one record.
    Files with unknown/missing employee or dates stay as individual records.
    """
    groups: Dict[str, list] = {}

    for item in per_file_results:
        key = _group_key(item["extracted"])
        groups.setdefault(key, []).append(item)

    merged_results = []

    for key, items in groups.items():
        if len(items) == 1:
            # Single file — wrap consistently
            item = items[0]
            merged_results.append({
                "files": [item["file"]],
                "file_types": [item["file_type"]],
                "status": item["status"],
                "extracted": item["extracted"],
                "conflicts": [],
                "schema_error": item.get("schema_error"),
                "llm_audits": [{"file": item["file"], **item["llm_audit"]}] if item.get("llm_audit") else [],
                "prechecks": [item.get("precheck")] if item.get("precheck") else [],
            })
            continue

        # --- Multiple files for same employee + period ---
        merged = _merge_group(items)
        merged_results.append(merged)

    return merged_results


def _merge_group(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    files      = [i["file"] for i in items]
    file_types = [i["file_type"] for i in items]
    extracts   = [i["extracted"] for i in items]
    conflicts  = []

    # --- Scalar fields: take first non-null across all files ---
    scalar_fields = [
        "employee_name", "client_name", "vendor_name",
        "timesheet_type", "start_date", "end_date",
        "timesheet_status", "approver_signature",
    ]
    merged_scalar = {}
    for field in scalar_fields:
        merged_scalar[field] = _first_non_null(*[e.get(field) for e in extracts])

    # --- Merge daily_entries across files ---
    # Key: (work_date, day_name, project_name_normalized, billing_type_normalized)
    entry_map: Dict[tuple, dict] = {}
    hour_conflict_map: Dict[tuple, list] = {}

    for item in items:
        for proj in item["extracted"].get("daily_entries") or []:
            proj_name    = proj.get("project_name")
            billing_type = proj.get("billing_type", "Billable")
            proj_key_part = (
                normalize_name(proj_name),
                normalize_name(billing_type),
            )

            for day in proj.get("daily_entries") or []:
                work_date = str(day.get("work_date") or "")
                day_name = str(day.get("day_name") or "").strip().lower()
                hours     = day.get("hours_worked", 0)
                entry_key = (work_date, day_name, *proj_key_part)

                if entry_key in entry_map:
                    existing_hours = entry_map[entry_key]["hours_worked"]
                    if abs(existing_hours - hours) > 0.01:
                        # Conflict — same date+project but different hours
                        hour_conflict_map.setdefault(entry_key, [existing_hours]).append(hours)
                        conflicts.append({
                            "work_date":    work_date or None,
                            "day_name":     day_name or None,
                            "project_name": proj_name,
                            "billing_type": billing_type,
                            "hours_found":  hour_conflict_map[entry_key],
                            "source_files": files,
                        })
                else:
                    entry_map[entry_key] = {
                        "work_date":    work_date or None,
                        "day_name":     day_name or None,
                        "hours_worked": hours,
                        "_proj_name":   proj_name,
                        "_billing":     billing_type,
                    }

    # Re-group flat entry_map back into project-wise structure
    proj_groups: Dict[tuple, list] = {}
    for (work_date, day_name, proj_norm, billing_norm), day_data in entry_map.items():
        proj_key = (proj_norm, billing_norm)
        proj_groups.setdefault(proj_key, []).append({
            "work_date":    day_data["work_date"],
            "day_name":     day_data["day_name"],
            "hours_worked": day_data["hours_worked"],
            "_proj_name":   day_data["_proj_name"],
            "_billing":     day_data["_billing"],
        })

    merged_daily_entries = []
    for (proj_norm, billing_norm), days in proj_groups.items():
        days_sorted = sorted(days, key=_day_row_sort_key)
        merged_daily_entries.append({
            "project_name": days_sorted[0]["_proj_name"],
            "billing_type": days_sorted[0]["_billing"],
            "daily_entries": [
                {
                    "work_date": d["work_date"],
                    "day_name": d["day_name"],
                    "hours_worked": d["hours_worked"],
                }
                for d in days_sorted
            ],
        })

    # --- Recalculate total_hours from merged entries ---
    total = sum(
        d["hours_worked"]
        for proj in merged_daily_entries
        for d in proj["daily_entries"]
    )
    # Prefer explicitly reported total if no conflicts, else use calculated
    reported_totals = [e.get("total_hours") for e in extracts if e.get("total_hours")]
    total_hours = reported_totals[0] if (reported_totals and not conflicts) else (round(total, 2) or None)

    merged_weekly: List[dict] = []
    merged_monthly: List[dict] = []
    for e in extracts:
        merged_weekly.extend(e.get("weekly_entries") or [])
        merged_monthly.extend(e.get("monthly_entries") or [])

    merged_extracted = {
        **merged_scalar,
        "total_hours":   total_hours,
        "daily_entries": merged_daily_entries,
        "weekly_entries": merged_weekly,
        "monthly_entries": merged_monthly,
    }

    # Carry over schema_error from any file that had one
    schema_errors = [i.get("schema_error") for i in items if i.get("schema_error")]

    # Carry over llm_audit per file
    llm_audits = [
        {"file": i["file"], **i["llm_audit"]}
        for i in items if i.get("llm_audit")
    ]

    prechecks = [i.get("precheck") for i in items if i.get("precheck")]

    return {
        "files":       files,
        "file_types":  file_types,
        "status":      "success",
        "extracted":   merged_extracted,
        "conflicts":   conflicts,
        "schema_error": schema_errors[0] if schema_errors else None,
        "llm_audits":  llm_audits,
        "prechecks":   prechecks,
    }
