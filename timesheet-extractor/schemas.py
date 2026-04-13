import re
from datetime import date
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class DailyTimesheetEntry(BaseModel):
    model_config = ConfigDict(extra="ignore")

    work_date: Optional[date] = Field(
        default=None,
        description="Calendar date when the document shows it; null when only weekday names exist.",
    )
    day_name: Optional[str] = Field(
        default=None,
        description='Weekday label as printed (e.g. "Monday"); set when no calendar date exists for that row.',
    )
    hours_worked: float = Field(..., ge=0, le=24, description="Hours worked in decimal format.")

    @model_validator(mode="after")
    def work_date_or_day_name(self) -> "DailyTimesheetEntry":
        wd = self.work_date
        dn = (self.day_name or "").strip()
        if wd is not None:
            return self
        if dn:
            return self
        raise ValueError("Each daily row needs work_date or day_name")


class ProjectTimesheetEntry(BaseModel):
    model_config = ConfigDict(extra="ignore")

    project_name: Optional[str] = Field(None)
    billing_type: Optional[str] = Field(
        default=None, description="Billable | Non-Billable | OT | DT — null if not present in document"
    )
    daily_entries: Optional[List[DailyTimesheetEntry]] = Field(default=[])


class WeeklySummaryEntry(BaseModel):
    """
    Either dated week row (document shows real start/end) OR label-only row (e.g. Week 1) with no dates.
    """

    model_config = ConfigDict(extra="ignore")

    week_start_date: Optional[date] = None
    week_end_date: Optional[date] = None
    week_label: Optional[str] = None
    total_hours: float = Field(..., ge=0)

    @model_validator(mode="after")
    def dated_or_label(self) -> "WeeklySummaryEntry":
        ws, we = self.week_start_date, self.week_end_date
        has_both_dates = ws is not None and we is not None
        has_partial = (ws is not None) ^ (we is not None)
        if has_partial:
            raise ValueError("week_start_date and week_end_date must both be set or both omitted/null")
        label = (self.week_label or "").strip()
        if has_both_dates and label:
            return self
        if has_both_dates:
            return self
        if label:
            return self
        raise ValueError("Each weekly_entries row needs dated week (start+end) or week_label")


class MonthlySummaryEntry(BaseModel):
    """
    Either calendar month YYYY-MM OR label-only (e.g. Month 1) when document has no real month.
    """

    model_config = ConfigDict(extra="ignore")

    month: Optional[str] = None
    month_label: Optional[str] = None
    total_hours: float = Field(..., ge=0)

    @model_validator(mode="after")
    def month_or_label(self) -> "MonthlySummaryEntry":
        m = (self.month or "").strip()
        lb = (self.month_label or "").strip()
        if m and not re.fullmatch(r"\d{4}-\d{2}", m):
            raise ValueError("month must be YYYY-MM when set")
        if m and lb:
            return self
        if m:
            return self
        if lb:
            return self
        raise ValueError("Each monthly_entries row needs month (YYYY-MM) or month_label")


class TimesheetReviewResponseSchema(BaseModel):
    """
    Structured extraction result from a timesheet document.
    All fields populated ONLY from explicit document content.
    Do NOT infer. Do NOT assume. Do NOT fabricate.
    """

    model_config = ConfigDict(extra="ignore")

    employee_name: Optional[str] = Field(None)
    client_name: Optional[str] = Field(None)
    vendor_name: Optional[str] = Field(None)
    timesheet_type: Optional[str] = Field(
        None,
        description='Period type: exactly "Weekly", "Bi-Weekly", "Monthly", or "Daily" when document states it; null if absent.',
    )
    start_date: Optional[date] = Field(
        default=None,
        description="First calendar day of reporting period when explicitly known; null if only label-based aggregates.",
    )
    end_date: Optional[date] = Field(
        default=None,
        description="Last calendar day of reporting period when explicitly known; null if only label-based aggregates.",
    )
    total_hours: Optional[float] = Field(
        default=None,
        ge=0,
        description=(
            "Total hours explicitly written in the document. "
            "If not explicitly written, calculate ONLY from extracted daily_entries "
            "within the reporting period. "
            "If calculation is not possible, return null."
        ),
    )
    timesheet_status: Optional[str] = Field(
        default=None, description="Approved | Pending | Rejected — only if explicitly written"
    )
    approver_signature: Optional[str] = Field(default=None)
    daily_entries: Optional[List[ProjectTimesheetEntry]] = Field(default=[])
    weekly_entries: Optional[List[WeeklySummaryEntry]] = Field(default=[])
    monthly_entries: Optional[List[MonthlySummaryEntry]] = Field(default=[])

    # Derived validation flags (not from LLM, computed post-extraction)
    required_fields_missing: Optional[List[str]] = Field(default=[])
    conflicts: Optional[List[str]] = Field(default=[])
