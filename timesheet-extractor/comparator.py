from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
import re
from typing import Any, Dict, List, Optional, Tuple


HOURS_TOLERANCE = 0.01


def _norm_text(s: Optional[str], alias_map: Optional[Dict[str, str]] = None) -> str:
    if not s:
        return ""
    t = s.strip().lower()
    if alias_map:
        t = alias_map.get(t, t)
    t = re.sub(r"[.,\-_\'\"\(\)\[\]\{\}\/\\]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _to_float(v: Any) -> Optional[float]:
    if v is None or v == "":
        return None
    try:
        return float(v)
    except Exception:
        return None


def _round2(v: Optional[float]) -> Optional[float]:
    if v is None:
        return None
    return round(float(v), 2)


def _hours_equal(a: Optional[float], b: Optional[float], tol: float = HOURS_TOLERANCE) -> bool:
    if a is None or b is None:
        return False
    return abs(a - b) <= tol


def _parse_date(d: Any) -> Optional[date]:
    if d is None or d == "":
        return None
    if isinstance(d, date):
        return d
    try:
        return date.fromisoformat(str(d))
    except Exception:
        return None


def _daterange(start: date, end: date) -> List[date]:
    days = []
    cur = start
    while cur <= end:
        days.append(cur)
        cur += timedelta(days=1)
    return days


@dataclass(frozen=True)
class Issue:
    code: str
    severity: str  # "CRITICAL" | "NON_CRITICAL"
    message: str


def _collect_required_missing(extracted: Dict[str, Any]) -> List[str]:
    missing: List[str] = []
    for f in ["employee_name", "client_name", "vendor_name", "total_hours"]:
        if not extracted.get(f):
            missing.append(f)
    if not extracted.get("timesheet_status") and not extracted.get("approver_signature"):
        missing.append("timesheet_status_or_approver_signature")
    if not extracted.get("start_date") or not extracted.get("end_date"):
        missing.append("start_date_or_end_date")
    return missing


def _flatten_entries(ts: Dict[str, Any]) -> Tuple[Dict[Tuple[str, str, str], float], bool, List[Issue]]:
    """
    Returns:
      - map key(work_date_iso, norm_project, norm_billing) -> hours
      - duplicate_detected
      - issues list
    """
    entry_map: Dict[Tuple[str, str, str], float] = {}
    dup = False
    issues: List[Issue] = []

    for proj in (ts.get("daily_entries") or []):
        proj_name = proj.get("project_name")
        billing = proj.get("billing_type")
        proj_norm = _norm_text(proj_name)
        bill_norm = _norm_text(billing) or "unknown"

        for d in (proj.get("daily_entries") or []):
            wd = str(d.get("work_date") or "")
            hv = _round2(_to_float(d.get("hours_worked"))) or 0.0
            k = (wd, proj_norm, bill_norm)
            if k in entry_map and abs(entry_map[k] - hv) > HOURS_TOLERANCE:
                dup = True
                issues.append(
                    Issue(
                        code="DUPLICATE_ENTRY_CONFLICT",
                        severity="CRITICAL",
                        message=f"Duplicate entry for {wd} with different hours for same project/billing.",
                    )
                )
            else:
                entry_map[k] = hv

    return entry_map, dup, issues


def _day_totals(entry_map: Dict[Tuple[str, str, str], float]) -> Dict[str, float]:
    totals: Dict[str, float] = {}
    for (wd, _p, _b), hv in entry_map.items():
        if not wd:
            continue
        totals[wd] = round(totals.get(wd, 0.0) + float(hv), 2)
    return totals


def compare_timesheet(
    extracted: Dict[str, Any],
    truth: Dict[str, Any],
    *,
    alias_map: Optional[Dict[str, str]] = None,
    quality_flags: Optional[List[str]] = None,
) -> Dict[str, Any]:
    alias_map = alias_map or {}

    issues: List[Issue] = []
    required_missing = _collect_required_missing(extracted)

    # Identity fields (normalized compare)
    def cmp_str(field: str) -> Dict[str, Any]:
        ex = extracted.get(field)
        tr = truth.get(field)
        exn = _norm_text(ex, alias_map)
        trn = _norm_text(tr, alias_map)
        if not ex:
            status = "MISSING"
        elif exn == trn and exn != "":
            status = "PASS"
        else:
            status = "FAIL"
        return {"status": status, "extracted": ex, "expected": tr}

    # Period exact
    ex_s = _parse_date(extracted.get("start_date"))
    ex_e = _parse_date(extracted.get("end_date"))
    tr_s = _parse_date(truth.get("start_date"))
    tr_e = _parse_date(truth.get("end_date"))
    period_ex = f"{ex_s}..{ex_e}"
    period_tr = f"{tr_s}..{tr_e}"
    period_pass = bool(ex_s and ex_e and tr_s and tr_e and ex_s == tr_s and ex_e == tr_e)
    if not period_pass:
        issues.append(Issue(code="PERIOD_MISMATCH", severity="CRITICAL", message="start_date/end_date do not match exactly."))

    # total_hours tolerance
    ex_total = _round2(_to_float(extracted.get("total_hours")))
    tr_total = _round2(_to_float(truth.get("total_hours")))
    if ex_total is None:
        total_status = "MISSING"
    elif tr_total is None:
        # truth missing => cannot validate; treat as non-critical
        total_status = "PASS"
        issues.append(Issue(code="TRUTH_TOTAL_MISSING", severity="NON_CRITICAL", message="truth.total_hours is missing; skipped total comparison."))
    else:
        total_status = "PASS" if _hours_equal(ex_total, tr_total) else "FAIL"
        if total_status == "FAIL":
            issues.append(Issue(code="TOTAL_HOURS_MISMATCH", severity="CRITICAL", message="total_hours mismatch beyond tolerance."))

    # presence of status or signature
    status_sig_pass = bool(extracted.get("timesheet_status") or extracted.get("approver_signature"))
    if not status_sig_pass:
        issues.append(Issue(code="REQUIRED_FIELDS_MISSING", severity="CRITICAL", message="timesheet_status or approver_signature must be present."))

    # Flatten entries and build day-wise comparison over truth period
    ex_map, ex_dup, ex_issues = _flatten_entries(extracted)
    tr_map, tr_dup, tr_issues = _flatten_entries(truth)
    issues.extend(ex_issues)
    issues.extend(tr_issues)
    duplicate_detected = bool(ex_dup or tr_dup)

    ex_day = _day_totals(ex_map)
    tr_day = _day_totals(tr_map)

    day_wise: List[Dict[str, Any]] = []
    if tr_s and tr_e:
        for d in _daterange(tr_s, tr_e):
            wd = d.isoformat()
            ex_d = _round2(ex_day.get(wd, 0.0)) or 0.0
            tr_d = _round2(tr_day.get(wd, 0.0)) or 0.0
            delta = round(ex_d - tr_d, 2)
            ok = abs(delta) <= HOURS_TOLERANCE
            if not ok:
                issues.append(Issue(code="DAY_TOTAL_MISMATCH", severity="CRITICAL", message=f"Day total mismatch on {wd} (delta {delta})."))

            # project breakdown: union of keys for that day
            pb: List[Dict[str, Any]] = []
            ex_keys = [k for k in ex_map.keys() if k[0] == wd]
            tr_keys = [k for k in tr_map.keys() if k[0] == wd]
            union = {(k[1], k[2]) for k in ex_keys} | {(k[1], k[2]) for k in tr_keys}
            for proj_norm, bill_norm in sorted(union):
                ex_h = _round2(ex_map.get((wd, proj_norm, bill_norm)))
                tr_h = _round2(tr_map.get((wd, proj_norm, bill_norm)))
                if ex_h is None:
                    ex_hv = 0.0
                    st = "MISSING_IN_EXTRACTED"
                else:
                    ex_hv = float(ex_h)
                    st = "PASS"
                if tr_h is None:
                    tr_hv = 0.0
                    st = "MISSING_IN_TRUTH" if st == "PASS" else st
                else:
                    tr_hv = float(tr_h)
                deltap = round(ex_hv - tr_hv, 2)
                if abs(deltap) > HOURS_TOLERANCE and st == "PASS":
                    st = "FAIL"
                pb.append(
                    {
                        "project_name": None if proj_norm == "" else proj_norm,
                        "billing_type": None if bill_norm == "unknown" else bill_norm,
                        "extracted_hours": ex_hv,
                        "expected_hours": tr_hv,
                        "delta": deltap,
                        "status": st,
                    }
                )

            day_wise.append(
                {
                    "work_date": wd,
                    "extracted_day_total": ex_d,
                    "expected_day_total": tr_d,
                    "delta": delta,
                    "status": "PASS" if ok else "FAIL",
                    "project_breakdown": pb,
                }
            )

    # Field results object
    field_results = {
        "employee_name": cmp_str("employee_name"),
        "client_name": cmp_str("client_name"),
        "vendor_name": cmp_str("vendor_name"),
        "timesheet_type": {
            "status": ("MISSING" if not extracted.get("timesheet_type") else ("PASS" if _norm_text(extracted.get("timesheet_type")) == _norm_text(truth.get("timesheet_type")) else "FAIL")),
            "extracted": extracted.get("timesheet_type"),
            "expected": truth.get("timesheet_type"),
        },
        "period": {"status": "PASS" if period_pass else "FAIL", "extracted": period_ex, "expected": period_tr},
        "total_hours": {"status": total_status, "extracted": ex_total, "expected": tr_total},
        "timesheet_status_or_signature": {
            "status": "PASS" if status_sig_pass else "FAIL",
            "extracted": {
                "timesheet_status": extracted.get("timesheet_status"),
                "approver_signature": extracted.get("approver_signature"),
            },
        },
    }

    # Decide comparison_result
    critical = [i for i in issues if i.severity == "CRITICAL"]
    # Determine if identity mismatch is critical
    identity_fail = any(field_results[k]["status"] == "FAIL" for k in ["employee_name", "client_name", "vendor_name"])
    if identity_fail:
        critical.append(Issue(code="IDENTITY_MISMATCH", severity="CRITICAL", message="Identity fields mismatch."))

    # quality flags are carried for audit only.
    # As requested, Pipeline 2 comparison currently ignores quality in scoring/result.
    qf = quality_flags or extracted.get("quality_flags") or []

    if period_pass and not critical:
        noncrit = [i for i in issues if i.severity == "NON_CRITICAL"]
        comparison_result = "MATCH" if not noncrit else "PARTIAL_MATCH"
    else:
        comparison_result = "MISMATCH"

    return {
        "comparison_result": comparison_result,
        "required_fields_missing": required_missing,
        "field_results": field_results,
        "tolerances": {"hours_tolerance": HOURS_TOLERANCE},
        "duplicate_detected": duplicate_detected,
        "quality_flags": qf if isinstance(qf, list) else [],
        "issues": [{"code": i.code, "severity": i.severity, "message": i.message} for i in issues],
        "day_wise_comparison": day_wise,
    }

