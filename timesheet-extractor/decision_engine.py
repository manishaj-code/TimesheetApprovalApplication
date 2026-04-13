from __future__ import annotations

from typing import Any, Dict, List, Optional


DEFAULT_POLICY: Dict[str, Any] = {
    "block_on_duplicate": True,
    "trusted_template_enabled": True,
    "critical_issue_codes_block": [
        "PERIOD_MISMATCH",
        "DAY_TOTAL_MISMATCH",
        "TOTAL_HOURS_MISMATCH",
        "IDENTITY_MISMATCH",
        "REQUIRED_FIELDS_MISSING",
        "DUPLICATE_ENTRY_CONFLICT",
    ],
}


def _as_list(v: Any) -> List[Any]:
    if v is None:
        return []
    if isinstance(v, list):
        return v
    return [v]


def make_decision(
    extracted: Dict[str, Any],
    comparison: Dict[str, Any],
    *,
    policy: Optional[Dict[str, Any]] = None,
    trusted: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    pol = {**DEFAULT_POLICY, **(policy or {})}
    trusted = trusted or {}

    req_missing = sorted(
        set(_as_list(extracted.get("required_fields_missing")) + _as_list(comparison.get("required_fields_missing")))
    )

    comparison_result = comparison.get("comparison_result") or "UNKNOWN"
    issues = _as_list(comparison.get("issues"))
    quality_flags = _as_list(comparison.get("quality_flags")) or _as_list(extracted.get("quality_flags"))
    duplicate_detected = bool(comparison.get("duplicate_detected"))

    # Determine critical/non-critical issues
    critical_issues = []
    non_critical_issues = []
    block_codes = set(pol.get("critical_issue_codes_block") or [])

    for it in issues:
        code = (it or {}).get("code")
        msg = (it or {}).get("message", "")
        sev = (it or {}).get("severity")
        if sev == "CRITICAL" or code in block_codes:
            critical_issues.append({"code": code, "message": msg})
        else:
            non_critical_issues.append({"code": code, "message": msg})

    if pol.get("block_on_duplicate", True) and duplicate_detected:
        critical_issues.append({"code": "DUPLICATE_DETECTED", "message": "Duplicate entries detected."})

    if req_missing:
        critical_issues.append({"code": "REQUIRED_FIELDS_MISSING", "message": f"Missing required fields: {', '.join(req_missing)}"})

    if comparison_result == "MISMATCH":
        critical_issues.append({"code": "COMPARISON_MISMATCH", "message": "Comparison result is MISMATCH."})

    # Honor Pipeline 1 manual routing (e.g., quality/pre-check issues)
    if extracted.get("review_decision") == "MANUAL_REVIEW":
        critical_issues.append(
            {
                "code": "PIPELINE1_MANUAL_REVIEW",
                "message": "Pipeline 1 flagged this submission for manual review.",
            }
        )

    # Trusted path
    trusted_allowed = bool(pol.get("trusted_template_enabled", True))
    trusted_ok = False
    trusted_accepted_missing = set(_as_list((trusted or {}).get("accepted_missing_fields")))
    req_missing_for_trusted = [f for f in req_missing if f not in trusted_accepted_missing]
    if trusted_allowed and trusted.get("manual_approved_streak") == 5 and trusted.get("same_template") is True:
        # Trusted template can waive historically accepted missing fields and their pipeline1 manual marker.
        if not req_missing_for_trusted:
            critical_issues = [
                i
                for i in critical_issues
                if i.get("code") not in ("REQUIRED_FIELDS_MISSING", "PIPELINE1_MANUAL_REVIEW")
            ]
    if trusted_allowed:
        trusted_ok = (
            trusted.get("manual_approved_streak") == 5
            and trusted.get("same_template") is True
            and trusted.get("same_employee_client") is True
            and comparison_result in ("MATCH", "PARTIAL_MATCH")
            and not req_missing_for_trusted
            and not critical_issues
            and not duplicate_detected
        )

    manual_reasons = []
    if trusted_ok:
        decision = "AUTO_APPROVE_TRUSTED_TEMPLATE"
        approval_type = "AUTO_APPROVE_TRUSTED_TEMPLATE"
        summary = "Auto-approved via trusted template path."
    else:
        can_auto = (not req_missing) and (comparison_result != "MISMATCH") and (not critical_issues) and (not duplicate_detected)
        if can_auto:
            decision = "AUTO_APPROVE"
            approval_type = "AUTO_APPROVE"
            summary = "Auto-approved: all checks passed."
        else:
            decision = "MANUAL_REVIEW"
            approval_type = "MANUAL_REVIEW"

            if req_missing:
                manual_reasons.append(
                    {
                        "field": "required_fields",
                        "reason_code": "REQUIRED_FIELDS_MISSING",
                        "message": f"Missing required fields: {', '.join(req_missing)}",
                        "severity": "CRITICAL",
                    }
                )
            if comparison_result == "MISMATCH":
                manual_reasons.append(
                    {
                        "field": "comparison",
                        "reason_code": "COMPARISON_MISMATCH",
                        "message": "Comparison result is MISMATCH.",
                        "severity": "CRITICAL",
                    }
                )
            if duplicate_detected:
                manual_reasons.append(
                    {
                        "field": "duplicate",
                        "reason_code": "DUPLICATE_DETECTED",
                        "message": "Duplicate entries detected.",
                        "severity": "CRITICAL",
                    }
                )
            if extracted.get("review_decision") == "MANUAL_REVIEW":
                p1_reasons = _as_list(extracted.get("p1_manual_review_reasons"))
                manual_reasons.append(
                    {
                        "field": "pipeline1",
                        "reason_code": "PIPELINE1_MANUAL_REVIEW",
                        "message": f"Pipeline 1 manual review reasons: {', '.join(map(str, p1_reasons))}" if p1_reasons else "Pipeline 1 flagged manual review.",
                        "severity": "CRITICAL",
                    }
                )
            for it in critical_issues:
                if it.get("code") in ("REQUIRED_FIELDS_MISSING", "COMPARISON_MISMATCH", "DUPLICATE_DETECTED", "PIPELINE1_MANUAL_REVIEW"):
                    continue
                manual_reasons.append(
                    {
                        "field": "issues",
                        "reason_code": str(it.get("code") or "CRITICAL_ISSUE"),
                        "message": str(it.get("message") or ""),
                        "severity": "CRITICAL",
                    }
                )

            summary = "Routed to manual review due to blocking issues."

    return {
        "decision": decision,
        "approval_type": approval_type,
        "manual_review_reasons": manual_reasons,
        "summary": summary,
        "audit": {
            "required_fields_missing": req_missing,
            "comparison_result": comparison_result,
            "blocking_quality_flags": [],
            "quality_flags_observed": list(map(str, quality_flags)),
            "duplicate_detected": duplicate_detected,
            "critical_issues": critical_issues,
            "non_critical_issues": non_critical_issues,
        },
    }

