import os
import re
import time
import logging
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("claims_agent.query")


# ============================================================
# QUERY PLAN
# ============================================================

@dataclass
class QueryPlan:
    route: str
    intent: str
    county: Optional[str] = None
    counties: Optional[list[str]] = None
    limit: int = 10
    sql: Optional[str] = None
    complexity_score: Optional[int] = None
    complexity_band: Optional[str] = None
    analysis_seconds: float = 0.0


# ============================================================
# LOCAL-ONLY COMPLEXITY SCORING
# ============================================================
# Complexity is estimated with deterministic local heuristics.
# No hosted model, API key, network request, or remote provider is
# used by this module. The score only selects the SQL-generation
# strategy in agent.py; SQL generation itself uses the local Ollama
# model configured there.
# ============================================================

DEFAULT_COMPLEXITY_SCORE = 5


def score_complexity(
    question: str,
) -> int:
    """Estimate question complexity locally, without an API call.

    This is a routing heuristic, not an assessment of SQL correctness.
    Questions with comparison, ranking, trend, statistical, or
    multi-part language receive higher scores.
    """

    if not question or not question.strip():
        return DEFAULT_COMPLEXITY_SCORE

    q = re.sub(r"\s+", " ", question.lower()).strip()
    score = 3

    # Grouping, ranking, and comparative analysis usually need more
    # than a simple aggregate query.
    if re.search(
        r"\b(compare|comparison|versus|vs\.?|difference|highest|lowest|top|bottom|rank|ranking|per\s+(county|facility|client|month|year))\b",
        q,
    ):
        score += 2

    # Trends and distributions often require grouping and ordering.
    if re.search(
        r"\b(trend|over time|distribution|breakdown|monthly|weekly|quarterly|yearly|percentage|proportion)\b",
        q,
    ):
        score += 2

    # Multi-part or statistical questions may require several steps.
    if re.search(
        r"\b(analy[sz]e|investigate|relationship|correlation|anomal|outlier|forecast|predict|explain why|root cause)\b",
        q,
    ):
        score += 3

    if re.search(r"\b(and also|as well as|along with|additionally)\b", q):
        score += 1

    # Multiple explicit metrics increase the likely query complexity.
    metric_terms = re.findall(
        r"\b(count|number|total|sum|average|mean|median|maximum|minimum|rate|percentage)\b",
        q,
    )
    if len(metric_terms) >= 2:
        score += 1

    return min(max(score, 1), 10)


def band_for_score(
    score: int,
) -> str:
    """
    Map a 1-10 complexity score to a routing band.
    """

    if score <= 3:

        return "SIMPLE"

    if score <= 7:

        return "STANDARD"

    return "MULTI_STEP"


# ============================================================
# COUNTY NORMALIZATION
# ============================================================

COUNTIES = {
    "nairobi": "NAIROBI",
    "mombasa": "MOMBASA",
    "nandi": "NANDI",
    "embu": "EMBU",
    "kirinyaga": "KIRINYAGA",
    "elgeyo marakwet": "ELGEYO MARAKWET",
    "bomet": "BOMET",
    "makueni": "MAKUENI",
    "uasin gishu": "UASIN GISHU",
    "kakamega": "KAKAMEGA",
    "kitui": "KITUI",
    "trans nzoia": "TRANS NZOIA",
    "narok": "NAROK",
    "marsabit": "MARSABIT",
    "kwale": "KWALE",
    "machakos": "MACHAKOS",
    "west pokot": "WEST POKOT",
    "kiambu": "KIAMBU",
    "nyamira": "NYAMIRA",
    "tana river": "TANA RIVER",
    "migori": "MIGORI",
    "baringo": "BARINGO",
    "lamu": "LAMU",
    "kisii": "KISII",
    "nakuru": "NAKURU",
    "bungoma": "BUNGOMA",
    "garissa": "GARISSA",
    "mandera": "MANDERA",
    "samburu": "SAMBURU",
    "nyeri": "NYERI",
    "vihiga": "VIHIGA",
    "nyandarua": "NYANDARUA",
    "kericho": "KERICHO",
    "busia": "BUSIA",
    "taita taveta": "TAITA TAVETA",
    "waijir": "WAJIR",
    "wajir": "WAJIR",
    "turkana": "TURKANA",
    "laikipia": "LAIKIPIA",
    "muranga": "MURANGA",
    "murang'a": "MURANGA",
    "isiolo": "ISIOLO",
    "homa bay": "HOMA BAY",
    "tharaka nithi": "THARAKA NITHI",
    "meru": "MERU",
}


# ============================================================
# QUESTION NORMALIZATION
# ============================================================

def normalize_question(question: str) -> str:
    """
    Normalize whitespace and casing.
    """

    if not question:
        return ""

    question = str(question).lower().strip()

    question = re.sub(
        r"\s+",
        " ",
        question,
    )

    return question


def extract_time_window(question: str) -> Optional[str]:
    """
    Convert natural-language date/time phrases into a normalized token.

    Supported tokens:
      TODAY, YESTERDAY, THIS_WEEK, LAST_WEEK,
      THIS_MONTH, LAST_MONTH, THIS_YEAR, LAST_YEAR,
      ROLLING:<amount>:<unit>,
      ON:<YYYY-MM-DD>, FROM:<YYYY-MM-DD>:<YYYY-MM-DD>,
      SINCE:<YYYY-MM-DD>, BEFORE:<YYYY-MM-DD>.

    "Last 7 days" is rolling; "last week" is the previous calendar week.
    All calendar periods use the configured CLAIMS_TIMEZONE (default Africa/Nairobi).
    """
    from datetime import date, datetime

    q = normalize_question(question)
    if not q:
        return None

    # Explicit ISO date range: between YYYY-MM-DD and YYYY-MM-DD
    m = re.search(
        r"\bbetween\s+(\d{4}-\d{2}-\d{2})\s+and\s+(\d{4}-\d{2}-\d{2})\b",
        q,
    )
    if m:
        start, end = m.groups()
        try:
            start_d, end_d = date.fromisoformat(start), date.fromisoformat(end)
            if end_d < start_d:
                return None
            return f"FROM:{start}: {end}".replace(": ", ":")
        except ValueError:
            return None

    # Explicit single date: on 2026-12-10 / for 2026-12-10
    m = re.search(r"\b(?:on|for|dated?)\s+(\d{4}-\d{2}-\d{2})\b", q)
    if m:
        try:
            return f"ON:{date.fromisoformat(m.group(1)).isoformat()}"
        except ValueError:
            return None

    # Since / after a date (inclusive)
    m = re.search(r"\b(?:since|from|after)\s+(\d{4}-\d{2}-\d{2})\b", q)
    if m:
        try:
            return f"SINCE:{date.fromisoformat(m.group(1)).isoformat()}"
        except ValueError:
            return None

    # Before / until a date (exclusive next day for "until")
    m = re.search(r"\b(?:before|until|up to)\s+(\d{4}-\d{2}-\d{2})\b", q)
    if m:
        try:
            return f"BEFORE:{date.fromisoformat(m.group(1)).isoformat()}"
        except ValueError:
            return None

    calendar_phrases = (
        (r"\b(today|currently today)\b", "TODAY"),
        (r"\b(yesterday)\b", "YESTERDAY"),
        (r"\b(this week|current week)\b", "THIS_WEEK"),
        (r"\b(last week|previous week)\b", "LAST_WEEK"),
        (r"\b(this month|current month)\b", "THIS_MONTH"),
        (r"\b(last month|previous month)\b", "LAST_MONTH"),
        (r"\b(this year|current year|year to date|ytd)\b", "THIS_YEAR"),
        (r"\b(last year|previous year)\b", "LAST_YEAR"),
    )
    for pattern, token in calendar_phrases:
        if re.search(pattern, q):
            return token

    number_words = {
        "a": 1, "an": 1, "one": 1, "two": 2, "three": 3,
        "four": 4, "five": 5, "six": 6, "seven": 7,
        "eight": 8, "nine": 9, "ten": 10,
    }
    m = re.search(
        r"\b(?:last|past|previous|over the last|in the last)\s+"
        r"(a|an|\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
        r"(minutes?|hours?|days?|weeks?|months?|years?)\b",
        q,
    )
    if m:
        raw_amount, raw_unit = m.groups()
        amount = number_words.get(raw_amount)
        if amount is None:
            try:
                amount = int(raw_amount)
            except ValueError:
                return None
        if not 1 <= amount <= 10000:
            return None
        unit = raw_unit.rstrip("s")
        return f"ROLLING:{amount}:{unit}"

    # Common shorthand without a number.
    m = re.search(r"\b(past|last)\s+(24 hours|7 days|30 days|90 days)\b", q)
    if m:
        amount, unit = {
            "24 hours": (24, "hour"),
            "7 days": (7, "day"),
            "30 days": (30, "day"),
            "90 days": (90, "day"),
        }[m.group(2)]
        return f"ROLLING:{amount}:{unit}"

    return None


def build_time_predicate(
    time_window: Optional[str],
    timestamp_column: str = "creation",
    timezone_name: Optional[str] = None,
) -> str:
    """
    Build a PostgreSQL predicate for a TIMESTAMPTZ `creation` column.

    Calendar boundaries are calculated in CLAIMS_TIMEZONE (Africa/Nairobi by
    default), then converted to timestamptz. Intervals use CURRENT_TIMESTAMP.
    """
    if not time_window:
        return ""

    tz = timezone_name or os.getenv("CLAIMS_TIMEZONE", "Africa/Nairobi")
    # Only accept a safe IANA-style timezone token in generated SQL.
    if not re.fullmatch(r"[A-Za-z_+-]+(?:/[A-Za-z0-9_+.-]+)*", tz):
        raise ValueError("Invalid CLAIMS_TIMEZONE setting")

    col = timestamp_column
    local_now = f"(CURRENT_TIMESTAMP AT TIME ZONE '{tz}')"

    def local_midnight(expr: str) -> str:
        return f"(({expr}) AT TIME ZONE '{tz}')"

    day_start = f"date_trunc('day', {local_now})"
    week_start = f"date_trunc('week', {local_now})"
    month_start = f"date_trunc('month', {local_now})"
    year_start = f"date_trunc('year', {local_now})"

    calendar = {
        "TODAY": (day_start, f"({day_start} + INTERVAL '1 day')"),
        "YESTERDAY": (f"({day_start} - INTERVAL '1 day')", day_start),
        "THIS_WEEK": (week_start, f"({week_start} + INTERVAL '1 week')"),
        "LAST_WEEK": (f"({week_start} - INTERVAL '1 week')", week_start),
        "THIS_MONTH": (month_start, f"({month_start} + INTERVAL '1 month')"),
        "LAST_MONTH": (f"({month_start} - INTERVAL '1 month')", month_start),
        "THIS_YEAR": (year_start, f"({year_start} + INTERVAL '1 year')"),
        "LAST_YEAR": (f"({year_start} - INTERVAL '1 year')", year_start),
    }

    if time_window in calendar:
        start_local, end_local = calendar[time_window]
        start_ts = local_midnight(start_local)
        end_ts = local_midnight(end_local)
        return f"({col} >= {start_ts} AND {col} < {end_ts})"

    m = re.fullmatch(r"ROLLING:(\d+):(minute|hour|day|week|month|year)", time_window)
    if m:
        amount, unit = m.groups()
        return (
            f"({col} >= CURRENT_TIMESTAMP - INTERVAL '{int(amount)} {unit}' "
            f"AND {col} < CURRENT_TIMESTAMP)"
        )

    m = re.fullmatch(r"ON:(\d{4}-\d{2}-\d{2})", time_window)
    if m:
        d = m.group(1)
        start = f"('{d}'::date::timestamp AT TIME ZONE '{tz}')"
        end = f"(({d!r}::date + INTERVAL '1 day')::timestamp AT TIME ZONE '{tz}')"
        return f"({col} >= {start} AND {col} < {end})"

    m = re.fullmatch(r"FROM:(\d{4}-\d{2}-\d{2}):(\d{4}-\d{2}-\d{2})", time_window)
    if m:
        start_date, end_date = m.groups()
        start = f"('{start_date}'::date::timestamp AT TIME ZONE '{tz}')"
        end = f"(('{end_date}'::date + INTERVAL '1 day')::timestamp AT TIME ZONE '{tz}')"
        return f"({col} >= {start} AND {col} < {end})"

    m = re.fullmatch(r"SINCE:(\d{4}-\d{2}-\d{2})", time_window)
    if m:
        start = f"('{m.group(1)}'::date::timestamp AT TIME ZONE '{tz}')"
        return f"({col} >= {start} AND {col} < CURRENT_TIMESTAMP)"

    m = re.fullmatch(r"BEFORE:(\d{4}-\d{2}-\d{2})", time_window)
    if m:
        end = f"('{m.group(1)}'::date::timestamp AT TIME ZONE '{tz}')"
        return f"({col} < {end})"

    raise ValueError(f"Unsupported time-window token: {time_window}")

# ============================================================
# COUNTY EXTRACTION
# ============================================================

def extract_county(
    question: str,
) -> Optional[str]:

    normalized = normalize_question(
        question
    )

    candidates = sorted(
        COUNTIES.items(),
        key=lambda x: len(x[0]),
        reverse=True,
    )

    for name, database_value in candidates:

        pattern = (
            r"\b"
            + re.escape(name)
            + r"\b"
        )

        if re.search(
            pattern,
            normalized,
        ):

            return database_value

    return None


# ============================================================
# MULTI-COUNTY EXTRACTION
# ============================================================

def extract_counties(
    question: str,
) -> list[str]:

    normalized = normalize_question(
        question
    )

    candidates = sorted(
        COUNTIES.items(),
        key=lambda x: len(x[0]),
        reverse=True,
    )

    found_with_positions = []

    for name, database_value in candidates:

        pattern = (
            r"\b"
            + re.escape(name)
            + r"\b"
        )

        match = re.search(
            pattern,
            normalized,
        )

        if match:

            found_with_positions.append(
                (
                    match.start(),
                    database_value,
                )
            )

    found_with_positions.sort(
        key=lambda x: x[0]
    )

    found = []

    for _, database_value in found_with_positions:

        if database_value not in found:

            found.append(
                database_value
            )

    return found


# ============================================================
# LIMIT EXTRACTION
# ============================================================

def extract_limit(
    question: str,
    default: int = 10,
) -> int:

    match = re.search(
        r"\b(?:top|bottom)\s+(\d+)\b",
        normalize_question(question),
    )

    if match:

        try:

            value = int(
                match.group(1)
            )

            return min(
                max(value, 1),
                100,
            )

        except ValueError:
            pass

    return default


# ============================================================
# COMPARISON DETECTION
# ============================================================

def is_comparison_question(
    question: str,
) -> bool:

    q = normalize_question(
        question
    )

    comparison_terms = [
        "compare",
        "comparison",
        "versus",
        " vs ",
        "difference between",
        "between",
        "compared with",
        "compared to",
        "against",
        "higher than",
        "lower than",
        "more than",
        "less than",
    ]

    padded = f" {q} "

    return any(
        term in padded
        for term in comparison_terms
    )


# ============================================================
# INTENT DETECTION
# ============================================================

def extract_claim_statuses(question: str) -> list[str]:
    """
    Extract supported claim statuses explicitly mentioned
    in the user's question.
    """

    q = normalize_question(question)

    supported_statuses = [
        "CREATED",
        "QUEUED",
        "RECEIVED",
    ]

    return [
        status
        for status in supported_statuses
        if re.search(
            r"\b" + status.lower() + r"\b",
            q
        )
    ]


def detect_intent(
    question: str,
) -> str:

    q = normalize_question(
        question
    )

    counties = extract_counties(
        q
    )

    comparison = is_comparison_question(
        q
    )

    # ========================================================
    # ANOMALY / UNUSUAL PATTERN ANALYSIS
    # ========================================================

    anomaly_terms = [
        "unusual",
        "unusually",
        "anomal",
        "anomaly",
        "anomalies",
        "outlier",
        "outliers",
        "strange pattern",
        "strange patterns",
        "unusual pattern",
        "unusual patterns",
        "unusual claim",
        "unusual claims",
        "suspicious pattern",
        "suspicious patterns",
        "suspicious claim pattern",
        "suspicious claim patterns",
        "suspicious claims pattern",
        "suspicious claims patterns",
        "irregular pattern",
        "irregular patterns",
        "unexpected pattern",
        "unexpected patterns",
        "something complicated",
        "complicated analysis",
        "complex analysis",
        "interesting pattern",
        "interesting patterns",
        "fraud pattern",
        "fraud patterns",
        "risk pattern",
        "risk patterns",
        "abnormal claim",
        "abnormal claims",
    ]

    if any(
        term in q
        for term in anomaly_terms
    ):

        return "ANOMALY_ANALYSIS"

    # ========================================================
    # CLIENTS WITH MULTIPLE CLAIMS ON THE SAME DAY
    # ========================================================
    #
    # Must be checked BEFORE the generic "SIMPLE CLAIM COUNT"
    # branch below. A phrase like "most claim counts" contains
    # the literal substring "claim count", which would otherwise
    # be caught by the generic COUNT branch's
    # `"claim count" in q` check and silently collapse the
    # question down to `SELECT COUNT(*) FROM claims`, discarding
    # "clients" and "same day" entirely. Checking this more
    # specific intent first prevents that misclassification.
    # ========================================================

    same_day_terms = [
        "same day",
        "same-day",
        "per day",
        "each day",
        "in a day",
        "single day",
        "one day",
    ]

    client_terms = [
        "client",
        "clients",
        "member",
        "members",
        "patient",
        "patients",
    ]

    repeat_terms = [
        "most",
        "highest",
        "top",
        "repeat",
        "repeated",
        "duplicate",
        "duplicates",
        "multiple",
    ]

    if (
        any(term in q for term in same_day_terms)
        and any(term in q for term in client_terms)
        and any(term in q for term in repeat_terms)
    ):

        return "CLIENTS_MULTIPLE_CLAIMS_SAME_DAY"

    multiple_claim_phrases = [
        "more than one claim",
        "more than 1 claim",
        "multiple claims",
        "at least two claims",
        "at least 2 claims",
        "two or more claims",
        "2 or more claims",
        "over one claim",
        "over 1 claim",
    ]

    if (
        any(term in q for term in client_terms)
        and (
            any(phrase in q for phrase in multiple_claim_phrases)
            or re.search(r"claims?\s*(?:count\s*)?>\s*1\b", q)
        )
    ):

        return "CLIENTS_MULTIPLE_CLAIMS"

    # ========================================================
    # COUNTY AVERAGE COMPARISON
    # ========================================================

    if (
        len(counties) >= 2
        and (
            "average" in q
            or "mean" in q
        )
        and (
            "amount" in q
            or "value" in q
            or "claim amount" in q
        )
        and comparison
    ):

        return "COMPARE_AVERAGE_AMOUNT"

    # ========================================================
    # COUNTY CLAIM COUNT COMPARISON
    # ========================================================

    if (
        len(counties) >= 2
        and (
            "how many claims" in q
            or "number of claims" in q
            or "claim count" in q
            or "count of claims" in q
            or (
                "claims" in q
                and comparison
            )
        )
        and comparison
    ):

        return "COMPARE_CLAIM_COUNT"

    # ========================================================
    # COUNTY CANCELLATION RATE COMPARISON
    # ========================================================

    if (
        len(counties) >= 2
        and (
            "cancel" in q
            or "cancellation" in q
        )
        and (
            "rate" in q
            or "percentage" in q
            or "percent" in q
            or "%" in q
        )
        and comparison
    ):

        return "COMPARE_CANCELLATION_RATE"

    # ========================================================
    # COUNTY TOTAL AMOUNT COMPARISON
    # ========================================================

    if (
        len(counties) >= 2
        and (
            "total" in q
            or "sum" in q
        )
        and (
            "amount" in q
            or "value" in q
            or "spending" in q
        )
        and comparison
    ):

        return "COMPARE_TOTAL_AMOUNT"

    # ========================================================
    # CANCELLATION PERCENTAGE
    # ========================================================

    if (
        (
            "percentage" in q
            or "percent" in q
            or "%" in q
            or "rate" in q
        )
        and (
            "cancelled" in q
            or "canceled" in q
            or "cancellation" in q
        )
    ):

        return "CANCELLED_PERCENTAGE"

    # ========================================================
    # CANCELLATION COUNT
    # ========================================================

    if (
        (
            "how many" in q
            or "number of" in q
            or "count" in q
        )
        and (
            "cancelled" in q
            or "canceled" in q
            or "cancellation" in q
        )
    ):

        return "CANCELLED_COUNT"

    # ========================================================
    # TOP COUNTIES
    # ========================================================

    if (
        (
            "top" in q
            or "highest" in q
            or "most" in q
        )
        and (
            "counties" in q
            or "county" in q
        )
        and (
            "claims" in q
            or "claim" in q
        )
    ):

        return "TOP_COUNTIES"

    # ========================================================
    # BOTTOM COUNTIES
    # ========================================================

    if (
        (
            "bottom" in q
            or "lowest" in q
            or "least" in q
        )
        and (
            "counties" in q
            or "county" in q
        )
        and (
            "claims" in q
            or "claim" in q
        )
    ):

        return "BOTTOM_COUNTIES"

    # ========================================================
    # AVERAGE BY COUNTY
    # ========================================================

    if (
        (
            "average" in q
            or "mean" in q
        )
        and (
            "by county" in q
            or "each county" in q
            or "per county" in q
        )
    ):

        return "AVERAGE_BY_COUNTY"

    # ========================================================
    # TOTAL AMOUNT BY COUNTY
    # ========================================================

    if (
        (
            "total" in q
            or "sum" in q
        )
        and (
            "amount" in q
            or "value" in q
        )
        and (
            "by county" in q
            or "each county" in q
            or "per county" in q
        )
    ):

        return "TOTAL_AMOUNT_BY_COUNTY"

    # ========================================================
    # TOP FACILITIES BY AMOUNT
    # ========================================================

    if (
        (
            "top" in q
            or "highest" in q
        )
        and "facilit" in q
        and (
            "amount" in q
            or "value" in q
            or "spending" in q
        )
    ):

        return "TOP_FACILITIES_AMOUNT"

    # ========================================================
    # TOP FACILITIES BY CLAIM COUNT
    # ========================================================

    if (
        (
            "top" in q
            or "highest" in q
            or "most" in q
        )
        and "facilit" in q
        and (
            "claims" in q
            or "claim count" in q
        )
    ):

        return "TOP_FACILITIES_COUNT"

    # ========================================================
    # TOP INSURER
    # ========================================================

    if (
        (
            "which insurer" in q
            or "what insurer" in q
            or "top insurer" in q
            or "most claims" in q
        )
        and "insur" in q
    ):

        return "TOP_INSURER"

    # ========================================================
    # TOTAL BY INSURER
    # ========================================================

    # Top insurers by amount or count (explicit 'top' phrasing)
    if (
        (
            "top" in q
            or "highest" in q
            or "most" in q
        )
        and "insur" in q
    ):
        if "amount" in q or "total" in q or "spending" in q:
            return "TOP_INSURERS_AMOUNT"
        return "TOP_INSURERS_COUNT"

    if (
        "insurer" in q
        and (
            "total amount" in q
            or "total claim amount" in q
            or "sum" in q
        )
    ):

        return "TOTAL_AMOUNT_BY_INSURER"

    # ========================================================
    # CLAIM TYPES
    # ========================================================

    if (
        "claim type" in q
        or "claim types" in q
        or "most common type" in q
        or "common claim type" in q
    ):

        return "CLAIM_TYPES"

    # ========================================================
    # MONTHLY CLAIMS
    # ========================================================

    if (
        (
            "each month" in q
            or "per month" in q
            or "monthly" in q
            or "by month" in q
        )
        and "claim" in q
    ):

        return "MONTHLY_CLAIMS"

    # ========================================================
    # YEARLY CLAIMS
    # ========================================================

    if (
        (
            "each year" in q
            or "per year" in q
            or "yearly" in q
            or "annual" in q
            or "by year" in q
        )
        and "claim" in q
    ):

        return "YEARLY_CLAIMS"

    # ========================================================
    # MULTIPLE CLAIM STATUS COUNTS
    # ========================================================

    requested_statuses = extract_claim_statuses(q)

    if len(requested_statuses) >= 2:
        return "MULTI_STATUS_COUNT"

    # ========================================================
    # CLAIM STATUS
    # ========================================================

    if (
        "claim status" in q
        or "claims by status" in q
        or "status distribution" in q
    ):

        return "CLAIMS_BY_STATUS"

    # ========================================================
    # FACILITY LEVEL
    # ========================================================

    if (
        "facility level" in q
        or "facilities by level" in q
        or "claims by facility level" in q
    ):

        return "CLAIMS_BY_FACILITY_LEVEL"

    # ========================================================
    # SUBTYPE
    # ========================================================

    if (
        (
            "claim subtype" in q
            or "subtype" in q
        )
        and "claim" in q
    ):

        return "CLAIMS_BY_SUBTYPE"

    # ========================================================
    # AVERAGE CLAIM AMOUNT
    # ========================================================

    if (
        (
            "average" in q
            or "mean" in q
        )
        and (
            "claim amount" in q
            or "claim value" in q
            or "amount per claim" in q
            or "average cost per claim" in q
            or "average claim cost" in q
        )
    ):

        return "AVERAGE_AMOUNT"

    # ========================================================
    # TOTAL CLAIM AMOUNT
    # ========================================================

    if (
        (
            "total" in q
            or "sum" in q
        )
        and (
            "claim amount" in q
            or "claim value" in q
            or "amount" in q
            or "claim spend" in q
            or "claims spend" in q
        )
    ):

        return "TOTAL_AMOUNT"

    # ========================================================
    # SIMPLE CLAIM COUNT
    # ========================================================

    if (
        "how many claims" in q
        or "number of claims" in q
        or "claim count" in q
        or "count of claims" in q
        or "volume of claims" in q
        or "claims volume" in q
        or "claim volume" in q
        or "total claims" in q
        or "claims received" in q
        or "claims submitted" in q
    ):

        return "COUNT"

    # ========================================================
    # COMPLEX FALLBACK
    # ========================================================

    return "COMPLEX"


# ============================================================
# QUESTION ANALYSIS
# ============================================================

def analyze_question(
    question: str,
) -> dict:

    started = time.perf_counter()

    if (
        not question
        or not str(question).strip()
    ):

        return {
            "question": "",
            "normalized_question": "",
            "intent": "UNKNOWN",
            "county": None,
            "counties": [],
            "time_window": None,
            "limit": 10,
            "analysis_seconds": 0.0,
        }

    question = str(
        question
    ).strip()

    normalized_question = normalize_question(
        question
    )

    intent = detect_intent(
        normalized_question
    )

    county = extract_county(
        normalized_question
    )

    counties = extract_counties(
        normalized_question
    )

    time_window = extract_time_window(normalized_question)

    limit = extract_limit(
        normalized_question
    )

    return {
        "question": question,
        "normalized_question": normalized_question,
        "intent": intent,
        "county": county,
        "counties": counties,
        "time_window": time_window,
        "limit": limit,
        "analysis_seconds": round(
            time.perf_counter() - started,
            4,
        ),
    }


# ============================================================
# SQL STRING HELPERS
# ============================================================

def quote_sql_string(
    value: str,
) -> str:

    return (
        "'"
        + value.replace(
            "'",
            "''",
        )
        + "'"
    )


def build_county_in_clause(
    counties: list[str],
) -> str:

    return ", ".join(
        quote_sql_string(county)
        for county in counties
    )


# ============================================================
# SQL BUILDERS
# ============================================================

def build_sql(
    intent: str,
    county: Optional[str] = None,
    counties: Optional[list[str]] = None,
    limit: int = 10,
    time_window: Optional[str] = None,
    statuses: Optional[list[str]] = None,
) -> Optional[str]:

    if counties is None:
        counties = []

    if county and not counties:
        counties = [county]

    # ========================================================
    # SINGLE COUNTY FILTER
    # ========================================================

    filters = []

    if county:
        filters.append(
            "county = "
            + quote_sql_string(county)
        )

    time_filter = build_time_predicate(time_window)
    if time_filter:
        filters.append(time_filter)

    county_filter = (
        "WHERE " + " AND ".join(filters)
        if filters
        else ""
    )

    # ========================================================
    # CLIENTS WITH MULTIPLE CLAIMS ON THE SAME DAY
    # ========================================================

    if intent == "CLIENTS_MULTIPLE_CLAIMS_SAME_DAY":
        repeated_filters = ["creation IS NOT NULL", "client IS NOT NULL"]
        if county:
            repeated_filters.append("county = " + quote_sql_string(county))
        if time_filter:
            repeated_filters.append(time_filter)
        return f"""
SELECT
    client,
    creation::date AS claim_date,
    COUNT(*) AS claim_count
FROM claims
WHERE {" AND ".join(repeated_filters)}
GROUP BY client, creation::date
HAVING COUNT(*) > 1
ORDER BY claim_count DESC
LIMIT {limit}
""".strip()

    if intent == "CLIENTS_MULTIPLE_CLAIMS":
        repeated_filters = ["client IS NOT NULL"]
        if county:
            repeated_filters.append("county = " + quote_sql_string(county))
        if time_filter:
            repeated_filters.append(time_filter)
        return f"""
WITH client_claim_counts AS (
    SELECT
        client,
        COUNT(*) AS claim_count
    FROM claims
    WHERE {" AND ".join(repeated_filters)}
    GROUP BY client
    HAVING COUNT(*) > 1
)
SELECT
    COUNT(*) AS clients_with_multiple_claims
FROM client_claim_counts
""".strip()

    # ========================================================
    # MULTIPLE CLAIM STATUS COUNTS
    # ========================================================

    if intent == "MULTI_STATUS_COUNT":

        allowed_statuses = {
            "CREATED",
            "QUEUED",
            "RECEIVED",
        }

        statuses = [
            status.upper()
            for status in (statuses or [])
            if status.upper() in allowed_statuses
        ]

        if len(statuses) < 2:
            return None

        status_counts = []

        for status in statuses:

            alias = status.lower() + "_count"

            status_counts.append(
                f"""
    COUNT(*) FILTER (
        WHERE claim_status = {quote_sql_string(status)}
    ) AS {alias}"""
            )

        return f"""
SELECT
    {",".join(status_counts)}
FROM claims
{county_filter}
""".strip()

    # ========================================================
    # COUNT
    # ========================================================

    if intent == "COUNT":

        return f"""
SELECT
    COUNT(*) AS claim_count
FROM claims
{county_filter}
""".strip()

    # ========================================================
    # AVERAGE
    # ========================================================

    if intent == "AVERAGE_AMOUNT":

        return f"""
SELECT
    ROUND(
        AVG(claim_amount),
        2
    ) AS average_claim_amount,
    COUNT(*) AS total_claims
FROM claims
{county_filter}
""".strip()

    # ========================================================
    # TOTAL
    # ========================================================

    if intent == "TOTAL_AMOUNT":

        return f"""
SELECT
    ROUND(
        COALESCE(
            SUM(claim_amount),
            0
        ),
        2
    ) AS total_claim_amount,
    COUNT(*) AS claim_count
FROM claims
{county_filter}
""".strip()

    # ========================================================
    # CANCELLED COUNT
    # ========================================================

    if intent == "CANCELLED_COUNT":

        filters = ["is_cancelled = TRUE"]
        if county:
            filters.append(
                "county = " + quote_sql_string(county)
            )
        if time_filter:
            filters.append(time_filter)

        return f"""
SELECT
    COUNT(*) AS cancelled_claims
FROM claims
WHERE {" AND ".join(filters)}
""".strip()

    # ========================================================
    # CANCELLED PERCENTAGE
    # ========================================================

    if intent == "CANCELLED_PERCENTAGE":

        filters = []
        if county:
            filters.append(
                "county = " + quote_sql_string(county)
            )
        if time_filter:
            filters.append(time_filter)

        where_clause = (
            "WHERE " + " AND ".join(filters)
            if filters
            else ""
        )

        return f"""
SELECT
    COUNT(*) AS total_claims,

    COUNT(*) FILTER (
        WHERE is_cancelled = TRUE
    ) AS cancelled_claims,

    ROUND(
        100.0 *
        COUNT(*) FILTER (
            WHERE is_cancelled = TRUE
        )
        / NULLIF(
            COUNT(*),
            0
        ),
        2
    ) AS cancellation_rate

FROM claims

{where_clause}
""".strip()

    # ========================================================
    # COMPARE CLAIM COUNT
    # ========================================================

    if intent == "COMPARE_CLAIM_COUNT":

        if len(counties) < 2:
            return None

        county_values = build_county_in_clause(
            counties
        )

        return f"""
SELECT
    county,
    COUNT(*) AS claim_count
FROM claims
WHERE county IN ({county_values})
GROUP BY county
ORDER BY claim_count DESC
""".strip()

    # ========================================================
    # COMPARE AVERAGE AMOUNT
    # ========================================================

    if intent == "COMPARE_AVERAGE_AMOUNT":

        if len(counties) < 2:
            return None

        county_values = build_county_in_clause(
            counties
        )

        return f"""
SELECT
    county,

    ROUND(
        AVG(claim_amount),
        2
    ) AS average_claim_amount,

    COUNT(*) AS total_claims

FROM claims

WHERE county IN ({county_values})

GROUP BY county

ORDER BY average_claim_amount DESC
""".strip()

    # ========================================================
    # COMPARE TOTAL AMOUNT
    # ========================================================

    if intent == "COMPARE_TOTAL_AMOUNT":

        if len(counties) < 2:
            return None

        county_values = build_county_in_clause(
            counties
        )

        return f"""
SELECT
    county,

    ROUND(
        COALESCE(
            SUM(claim_amount),
            0
        ),
        2
    ) AS total_claim_amount,

    COUNT(*) AS claim_count

FROM claims

WHERE county IN ({county_values})

GROUP BY county

ORDER BY total_claim_amount DESC
""".strip()

    # ========================================================
    # COMPARE CANCELLATION RATE
    # ========================================================

    if intent == "COMPARE_CANCELLATION_RATE":

        if len(counties) < 2:
            return None

        county_values = build_county_in_clause(
            counties
        )

        return f"""
SELECT
    county,

    COUNT(*) AS total_claims,

    COUNT(*) FILTER (
        WHERE is_cancelled = TRUE
    ) AS cancelled_claims,

    ROUND(
        100.0 *
        COUNT(*) FILTER (
            WHERE is_cancelled = TRUE
        )
        / NULLIF(
            COUNT(*),
            0
        ),
        2
    ) AS cancellation_rate

FROM claims

WHERE county IN ({county_values})

GROUP BY county

ORDER BY cancellation_rate DESC
""".strip()

    # ========================================================
    # TOP COUNTIES
    # ========================================================

    if intent == "TOP_COUNTIES":

        return f"""
SELECT
    county,
    COUNT(*) AS claim_count
FROM claims
WHERE county IS NOT NULL
GROUP BY county
ORDER BY claim_count DESC
LIMIT {limit}
""".strip()

    # ========================================================
    # BOTTOM COUNTIES
    # ========================================================

    if intent == "BOTTOM_COUNTIES":

        return f"""
SELECT
    county,
    COUNT(*) AS claim_count
FROM claims
WHERE county IS NOT NULL
GROUP BY county
ORDER BY claim_count ASC
LIMIT {limit}
""".strip()

    # ========================================================
    # AVERAGE BY COUNTY
    # ========================================================

    if intent == "AVERAGE_BY_COUNTY":

        return """
SELECT
    county,

    ROUND(
        AVG(claim_amount),
        2
    ) AS average_claim_amount

FROM claims

WHERE county IS NOT NULL

GROUP BY county

ORDER BY average_claim_amount DESC
""".strip()

    # ========================================================
    # TOTAL AMOUNT BY COUNTY
    # ========================================================

    if intent == "TOTAL_AMOUNT_BY_COUNTY":

        return """
SELECT
    county,

    ROUND(
        COALESCE(
            SUM(claim_amount),
            0
        ),
        2
    ) AS total_claim_amount,

    COUNT(*) AS claim_count

FROM claims

WHERE county IS NOT NULL
AND claim_amount IS NOT NULL

GROUP BY county

ORDER BY total_claim_amount DESC
""".strip()

    # ========================================================
    # TOP FACILITIES BY AMOUNT
    # ========================================================

    if intent == "TOP_FACILITIES_AMOUNT":

        return f"""
SELECT
    facility AS facility_name,

    ROUND(
        COALESCE(
            SUM(claim_amount),
            0
        ),
        2
    ) AS total_claim_amount

FROM claims

WHERE facility IS NOT NULL
AND claim_amount IS NOT NULL
AND claim_amount > 0

GROUP BY facility

ORDER BY total_claim_amount DESC

LIMIT {limit}
""".strip()

    # ========================================================
    # TOP FACILITIES BY COUNT
    # ========================================================

    if intent == "TOP_FACILITIES_COUNT":

        return f"""
SELECT
    facility AS facility_name,
    COUNT(*) AS claim_count

FROM claims

WHERE facility IS NOT NULL

GROUP BY facility

ORDER BY claim_count DESC

LIMIT {limit}
""".strip()

    # ========================================================
    # TOP INSURER
    # ========================================================

    if intent == "TOP_INSURER":

        return """
SELECT
    insurer,
    COUNT(*) AS claim_count

FROM claims

WHERE insurer IS NOT NULL

GROUP BY insurer

ORDER BY claim_count DESC

LIMIT 1
""".strip()

    # ========================================================
    # TOTAL BY INSURER
    # ========================================================

    if intent == "TOTAL_AMOUNT_BY_INSURER":

        return """
SELECT
    insurer,

    ROUND(
        COALESCE(
            SUM(claim_amount),
            0
        ),
        2
    ) AS total_claim_amount,

    COUNT(*) AS claim_count

FROM claims

WHERE insurer IS NOT NULL
AND claim_amount IS NOT NULL

GROUP BY insurer

ORDER BY total_claim_amount DESC
""".strip()

    # ========================================================
    # TOP INSURERS (by amount / by count)
    # ========================================================

    if intent == "TOP_INSURERS_AMOUNT":

        return f"""
SELECT
    insurer,
    ROUND(COALESCE(SUM(claim_amount),0),2) AS total_claim_amount,
    COUNT(*) AS claim_count
FROM claims
WHERE insurer IS NOT NULL
  AND claim_amount IS NOT NULL
GROUP BY insurer
ORDER BY total_claim_amount DESC
LIMIT {limit}
""".strip()

    if intent == "TOP_INSURERS_COUNT":

        return f"""
SELECT
    insurer,
    COUNT(*) AS claim_count
FROM claims
WHERE insurer IS NOT NULL
GROUP BY insurer
ORDER BY claim_count DESC
LIMIT {limit}
""".strip()

    # ========================================================
    # CLAIM TYPES
    # ========================================================

    if intent == "CLAIM_TYPES":

        return """
SELECT
    claim_type,
    COUNT(*) AS claim_count

FROM claims

WHERE claim_type IS NOT NULL

GROUP BY claim_type

ORDER BY claim_count DESC
""".strip()

    # ========================================================
    # MONTHLY CLAIMS
    # ========================================================

    if intent == "MONTHLY_CLAIMS":

        return """
SELECT
    TO_CHAR(
        creation,
        'YYYY-MM'
    ) AS claim_month,

    COUNT(*) AS claims_count

FROM claims

WHERE creation IS NOT NULL

GROUP BY TO_CHAR(
    creation,
    'YYYY-MM'
)

ORDER BY claim_month ASC
""".strip()

    # ========================================================
    # YEARLY CLAIMS
    # ========================================================

    if intent == "YEARLY_CLAIMS":

        return """
SELECT
    EXTRACT(
        YEAR FROM creation
    )::INTEGER AS claim_year,

    COUNT(*) AS claims_count

FROM claims

WHERE creation IS NOT NULL

GROUP BY EXTRACT(
    YEAR FROM creation
)

ORDER BY claim_year ASC
""".strip()
    # ========================================================
    # COUNT LAST MONTH / YEAR
    # ========================================================

    if intent == "COUNT_LAST_MONTH":

        return """
SELECT
    COUNT(*) AS claim_count
FROM claims
WHERE creation >= (date_trunc('month', CURRENT_DATE) - INTERVAL '1 month')
  AND creation < date_trunc('month', CURRENT_DATE)
""".strip()

    if intent == "COUNT_LAST_YEAR":

        return """
SELECT
    COUNT(*) AS claim_count
FROM claims
WHERE creation >= (date_trunc('year', CURRENT_DATE) - INTERVAL '1 year')
  AND creation < date_trunc('year', CURRENT_DATE)
""".strip()

    # ========================================================
    # STATUS
    # ========================================================

    if intent == "CLAIMS_BY_STATUS":

        return """
SELECT
    claim_status,
    COUNT(*) AS claim_count

FROM claims

WHERE claim_status IS NOT NULL

GROUP BY claim_status

ORDER BY claim_count DESC
""".strip()

    # ========================================================
    # FACILITY LEVEL
    # ========================================================

    if intent == "CLAIMS_BY_FACILITY_LEVEL":

        return """
SELECT
    facility_level,
    COUNT(*) AS claim_count

FROM claims

WHERE facility_level IS NOT NULL

GROUP BY facility_level

ORDER BY claim_count DESC
""".strip()

    # ========================================================
    # SUBTYPE
    # ========================================================

    if intent == "CLAIMS_BY_SUBTYPE":

        return """
SELECT
    claim_subtype,
    COUNT(*) AS claim_count

FROM claims

WHERE claim_subtype IS NOT NULL

GROUP BY claim_subtype

ORDER BY claim_count DESC
""".strip()

    # ========================================================
    # AVERAGE CLAIM AMOUNT
    # ========================================================

    if intent == "AVERAGE_AMOUNT":

        return f"""
SELECT
    ROUND(
        AVG(claim_amount),
        2
    ) AS average_claim_amount,
    COUNT(*) AS total_claims
FROM claims
{county_filter}
""".strip()

    # ========================================================
    # ROBUST ANOMALY ANALYSIS
    # ========================================================
    #
    # IMPORTANT DESIGN:
    #
    # We DO NOT use raw claim volume directly as a dominant
    # anomaly signal.
    #
    # Instead:
    #
    #   1. Average claim amount
    #      -> robust deviation from county median.
    #
    #   2. Log claim volume
    #      -> reduces the effect of huge counties.
    #
    #   3. Cancellation rate
    #      -> included only if it actually varies.
    #
    #   4. Median absolute deviation (MAD)
    #      -> much more resistant to extreme counties than
    #         ordinary mean/stddev.
    #
    #   5. The final score is the average of ACTIVE metrics.
    #
    # This prevents a county such as Nairobi from being labelled
    # anomalous merely because it has a large population/volume.
    #
    # ========================================================

    if intent == "ANOMALY_ANALYSIS":

        return f"""
WITH county_stats AS (

    SELECT

        county,

        COUNT(*) AS claim_count,

        AVG(claim_amount) AS average_claim_amount,

        PERCENTILE_CONT(0.50)
            WITHIN GROUP (
                ORDER BY claim_amount
            ) AS median_claim_amount,

        ROUND(
            CAST(
                COALESCE(
                    SUM(claim_amount),
                    0
                ) AS numeric
            ),
            2
        ) AS total_claim_amount,

        COUNT(*) FILTER (
            WHERE is_cancelled = TRUE
        ) AS cancelled_claims,

        100.0 *
        COUNT(*) FILTER (
            WHERE is_cancelled = TRUE
        )
        / NULLIF(
            COUNT(*),
            0
        ) AS cancellation_rate

    FROM claims

    WHERE county IS NOT NULL

    GROUP BY county
),

eligible AS (

    SELECT *

    FROM county_stats

    WHERE claim_count >= 100
),

medians AS (

    SELECT

        PERCENTILE_CONT(0.50)
            WITHIN GROUP (
                ORDER BY average_claim_amount
            ) AS median_avg_amount,

        PERCENTILE_CONT(0.50)
            WITHIN GROUP (
                ORDER BY LN(1 + claim_count)
            ) AS median_log_volume,

        PERCENTILE_CONT(0.50)
            WITHIN GROUP (
                ORDER BY cancellation_rate
            ) AS median_cancellation_rate

    FROM eligible
),

distribution AS (

    SELECT

        m.median_avg_amount,

        PERCENTILE_CONT(0.50)
            WITHIN GROUP (
                ORDER BY ABS(
                    e.average_claim_amount - m.median_avg_amount
                )
            ) AS mad_avg_amount,

        m.median_log_volume,

        PERCENTILE_CONT(0.50)
            WITHIN GROUP (
                ORDER BY ABS(
                    LN(1 + e.claim_count) - m.median_log_volume
                )
            ) AS mad_log_volume,

        m.median_cancellation_rate,

        PERCENTILE_CONT(0.50)
            WITHIN GROUP (
                ORDER BY ABS(
                    e.cancellation_rate - m.median_cancellation_rate
                )
            ) AS mad_cancellation_rate

    FROM eligible e
    CROSS JOIN medians m

    GROUP BY
        m.median_avg_amount,
        m.median_log_volume,
        m.median_cancellation_rate
),

raw_scores AS (

    SELECT

        e.county,

        e.claim_count,

        ROUND(
            CAST(e.average_claim_amount AS numeric),
            2
        ) AS average_claim_amount,

        e.total_claim_amount,

        e.cancelled_claims,

        ROUND(
            CAST(e.cancellation_rate AS numeric),
            2
        ) AS cancellation_rate,

        /* =================================================
           ROBUST AMOUNT SCORE

           0.6745 converts MAD to approximately a standard
           normal scale.

           If MAD is zero, the metric is inactive.
           ================================================= */

        CASE

            WHEN
                d.mad_avg_amount > 0
                AND e.average_claim_amount IS NOT NULL

            THEN

                ABS(
                    e.average_claim_amount
                    -
                    d.median_avg_amount
                )
                /
                (
                    1.4826
                    * d.mad_avg_amount
                )

            ELSE 0

        END AS amount_anomaly,

        /* =================================================
           ROBUST VOLUME SCORE

           Uses log1p(volume), not raw volume.
           ================================================= */

        CASE

            WHEN d.mad_log_volume > 0

            THEN

                ABS(
                    LN(
                        1 + e.claim_count
                    )
                    -
                    d.median_log_volume
                )
                /
                (
                    1.4826
                    * d.mad_log_volume
                )

            ELSE 0

        END AS volume_anomaly,

        /* =================================================
           ROBUST CANCELLATION SCORE
           ================================================= */

        CASE

            WHEN d.mad_cancellation_rate > 0

            THEN

                ABS(
                    e.cancellation_rate
                    -
                    d.median_cancellation_rate
                )
                /
                (
                    1.4826
                    * d.mad_cancellation_rate
                )

            ELSE 0

        END AS cancellation_anomaly,

        /* =================================================
           SIGNED AMOUNT DEVIATION

           Useful to explain WHY a county is unusual.
           ================================================= */

        CASE

            WHEN
                d.mad_avg_amount > 0
                AND e.average_claim_amount IS NOT NULL

            THEN

                (
                    e.average_claim_amount
                    -
                    d.median_avg_amount
                )
                /
                (
                    1.4826
                    * d.mad_avg_amount
                )

            ELSE 0

        END AS amount_zscore,

        /* =================================================
           SIGNED VOLUME DEVIATION
           ================================================= */

        CASE

            WHEN d.mad_log_volume > 0

            THEN

                (
                    LN(
                        1 + e.claim_count
                    )
                    -
                    d.median_log_volume
                )
                /
                (
                    1.4826
                    * d.mad_log_volume
                )

            ELSE 0

        END AS volume_zscore,

        /* =================================================
           SIGNED CANCELLATION DEVIATION
           ================================================= */

        CASE

            WHEN d.mad_cancellation_rate > 0

            THEN

                (
                    e.cancellation_rate
                    -
                    d.median_cancellation_rate
                )
                /
                (
                    1.4826
                    * d.mad_cancellation_rate
                )

            ELSE 0

        END AS cancellation_zscore,

        /* =================================================
           ACTIVE METRICS

           A metric with zero MAD carries no information and
           therefore must NOT affect the final score.
           ================================================= */

        (
            CASE

                WHEN
                    d.mad_avg_amount > 0
                    AND e.average_claim_amount IS NOT NULL

                THEN 1

                ELSE 0

            END

            +

            CASE

                WHEN d.mad_log_volume > 0

                THEN 1

                ELSE 0

            END

            +

            CASE

                WHEN d.mad_cancellation_rate > 0

                THEN 1

                ELSE 0

            END

        ) AS active_metric_count

    FROM eligible e

    CROSS JOIN distribution d
),

scored AS (

    SELECT

        *,

        /* =================================================
           FINAL ROBUST ANOMALY SCORE

           Amount receives the highest weight because unusual
           claim value is generally more informative than raw
           volume.

           Volume receives a lower weight because high-volume
           counties are not automatically suspicious.

           Cancellation receives its own weight when variation
           exists.
           ================================================= */

        (

            amount_anomaly * 0.60

            +

            volume_anomaly * 0.20

            +

            cancellation_anomaly * 0.20

        ) AS raw_anomaly_score

    FROM raw_scores
)

SELECT

    county,

    claim_count,

    average_claim_amount,

    total_claim_amount,

    cancelled_claims,

    cancellation_rate,

    ROUND(
        CAST(raw_anomaly_score AS numeric),
        2
    ) AS anomaly_score,

    ROUND(
        CAST(amount_zscore AS numeric),
        2
    ) AS amount_anomaly_zscore,

    ROUND(
        CAST(volume_zscore AS numeric),
        2
    ) AS volume_anomaly_zscore,

    ROUND(
        CAST(cancellation_zscore AS numeric),
        2
    ) AS cancellation_anomaly_zscore,

    active_metric_count,

    CASE

        WHEN
            ABS(amount_zscore)
            >=
            GREATEST(
                ABS(volume_zscore),
                ABS(cancellation_zscore)
            )

        THEN 'CLAIM_AMOUNT'

        WHEN
            ABS(volume_zscore)
            >=
            ABS(cancellation_zscore)

        THEN 'CLAIM_VOLUME'

        ELSE 'CANCELLATION_RATE'

    END AS primary_anomaly_driver

FROM scored

WHERE active_metric_count > 0

ORDER BY
    anomaly_score DESC

LIMIT {limit}
""".strip()

    # ========================================================
    # FALLBACK
    # ========================================================

    return None


# ============================================================
# MAIN PLANNER
# ============================================================

def needs_multi_entity_reasoning(question: str) -> bool:
    q = normalize_question(question)
    entity_patterns = (
        r"\bclients?\b",
        r"\bcounties?\b",
        r"\bfacilit(?:y|ies)\b",
        r"\binsurers?\b",
        r"\bclaim types?\b",
        r"\bclaim statuses\b",
    )
    entity_count = sum(
        bool(re.search(pattern, q))
        for pattern in entity_patterns
    )
    has_threshold = bool(
        re.search(
            r"\b(?:more than|greater than|at least|over)\s+"
            r"(?:\d+|one|two|three|four|five)\b|"
            r"(?:>|>=)\s*\d+",
            q,
        )
    )
    has_ranking_or_grouping = bool(
        re.search(
            r"\b(?:which|highest|lowest|most|least|top|bottom|rank|by)\b",
            q,
        )
    )
    has_grouped_extreme = bool(
        entity_count >= 1
        and has_ranking_or_grouping
        and re.search(
            r"\b(?:by|per|for each|for every)\s+"
            r"(?:(?:a|the)\s+)?(?:(?:single|individual)\s+)?"
            r"(?:clients?|counties?|facilit(?:y|ies)|insurers?|claim types?|claim statuses)\b",
            q,
        )
        and re.search(r"\b(?:claims?|count|number)\b", q)
    )

    return (
        (
            entity_count >= 2
            and has_threshold
            and has_ranking_or_grouping
        )
        or has_grouped_extreme
    )


def plan_query(
    question: str,
) -> QueryPlan:

    started = time.perf_counter()

    intent = detect_intent(question)
    statuses = extract_claim_statuses(question)

    county = extract_county(question)

    counties = extract_counties(question)

    limit = extract_limit(question)

    # If a comparison intent didn't find two counties, attempt simple
    # "X vs Y" / "X v Y" parsing to recover county names from the
    # user's phrasing before falling back to LLM path.
    if intent.startswith("COMPARE_") and len(counties) < 2:
        m = re.search(r"([A-Za-z ]+?)\s+v(?:s|ersus)?\.?\s+([A-Za-z ]+)", question, flags=re.IGNORECASE)
        if m:
            a = m.group(1).strip()
            b = m.group(2).strip()
            # normalize uppercase county tokens
            counties = [a.upper(), b.upper()]
            logger.debug("Recovered counties for comparison: %s", counties)

    time_window = extract_time_window(question)
    time_aware_intents = {
        "COUNT",
        "MULTI_STATUS_COUNT",
        "AVERAGE_AMOUNT",
        "TOTAL_AMOUNT",
        "CANCELLED_COUNT",
        "CANCELLED_PERCENTAGE",
        "CLIENTS_MULTIPLE_CLAIMS",
        "CLIENTS_MULTIPLE_CLAIMS_SAME_DAY",
    }
    needs_model_reasoning = needs_multi_entity_reasoning(question)

    sql = None
    if (
        not needs_model_reasoning
        and (not time_window or intent in time_aware_intents)
    ):
        sql = build_sql(
            intent=intent,
            county=county,
            counties=counties,
            limit=limit,
            time_window=time_window,
            statuses=statuses,
        )

    if sql:

        if intent.startswith(
            "COMPARE_"
        ):

            route = "FAST / COMPARISON"

        elif intent == "ANOMALY_ANALYSIS":

            route = "FAST / ANALYTICS"

        elif intent == "CLIENTS_MULTIPLE_CLAIMS_SAME_DAY":

            route = "FAST / SAME_DAY"

        else:

            route = "FAST"

        return QueryPlan(
            route=route,
            intent=intent,
            county=county,
            counties=counties,
            limit=limit,
            sql=sql,
            analysis_seconds=round(
                time.perf_counter() - started,
                4,
            ),
        )

    # ========================================================
    # No deterministic pattern matched. Score complexity so
    # agent.py knows which SQL-generation strategy to use.
    # ========================================================

    complexity_score = score_complexity(
        question
    )

    if needs_model_reasoning:
        complexity_score = max(complexity_score, 8)

    complexity_band = band_for_score(
        complexity_score
    )

    logger.info(
        "Complexity score for %r: %d (%s)",
        question,
        complexity_score,
        complexity_band,
    )

    return QueryPlan(
        route=f"LLM / {complexity_band}",
        intent=intent,
        county=county,
        counties=counties,
        limit=limit,
        sql=None,
        complexity_score=complexity_score,
        complexity_band=complexity_band,
        analysis_seconds=round(
            time.perf_counter() - started,
            4,
        ),
    )


# ============================================================
# RESULT AND COMPLEXITY CACHE
# ============================================================

_QUERY_CACHE = {}
_COMPLEXITY_CACHE = {}


def get_cached_result(
    question: str,
):

    if not question:

        return None

    key = normalize_question(
        str(question)
    )

    return _QUERY_CACHE.get(
        key
    )


def cache_result(
    question: str,
    result: dict,
):

    if not question:
        return

    if result is None:
        return

    key = normalize_question(
        str(question)
    )

    _QUERY_CACHE[key] = result


def get_cached_complexity(
    question: str,
) -> Optional[int]:

    if not question:
        return None

    key = normalize_question(
        str(question)
    )

    return _COMPLEXITY_CACHE.get(
        key
    )


def cache_complexity(
    question: str,
    score: int,
):

    if not question or score is None:
        return

    key = normalize_question(
        str(question)
    )

    _COMPLEXITY_CACHE[key] = int(score)


def clear_complexity_cache():

    _COMPLEXITY_CACHE.clear()


def clear_result_cache():

    _QUERY_CACHE.clear()
    _COMPLEXITY_CACHE.clear()


# ============================================================
# TEST QUESTIONS
# ============================================================

def test_questions():

    questions = [

        # Basic
        "how many claims are in Nairobi",

        "what is the average claim amount in Nairobi",

        "what is the total claim amount in Nairobi",

        # Cancellation
        "what percentage of claims are cancelled",

        "what percentage of Nairobi claims are cancelled",

        "how many cancelled claims are there",

        # Rankings
        "show me the top 10 counties by claims",

        "show me the top 5 counties by claims",

        "show me the bottom 10 counties by claims",

        # County analytics
        "what is the average claim amount by county",

        "what is the total claim amount by county",

        # Facilities
        "what are the top 10 facilities by total claim amount",

        "what are the top 10 facilities by claims",

        # Insurers
        "which insurer has the most claims",

        "what is the total claim amount for each insurer",

        # Classification
        "what are the most common claim types",

        # Time
        "how many claims were created each month",

        "how many claims were created each year",

        # Distribution
        "show claims by status",

        "show claims by facility level",

        "show claim subtypes",

        # Comparisons
        "compare the number of claims between Nairobi and Mombasa",

        "compare the average claim amount between Nairobi and Mombasa",

        "compare the total claim amount between Nairobi and Mombasa",

        "compare the cancellation rate between Nairobi and Mombasa",

        # Anomaly analysis
        "tell me something complicated about unusual claim patterns",

        "show me unusual claim patterns",

        "find anomalous counties",

        "find claim outliers",

        "identify suspicious claim patterns",

        # Same-day repeat claims
        "how many clients have more than one claim",
        "how many clients had multiple claims",
        "give me the clients having most claim counts on the same day",

        "which patients had multiple claims in a day",
    ]

    for question in questions:

        plan = plan_query(
            question
        )

        print("=" * 80)

        print(
            f"QUESTION: {question}"
        )

        print(
            f"ROUTE: {plan.route}"
        )

        print(
            f"INTENT: {plan.intent}"
        )

        print(
            f"COUNTY: {plan.county}"
        )

        print(
            f"COUNTIES: {plan.counties}"
        )

        print(
            f"LIMIT: {plan.limit}"
        )

        if plan.complexity_score is not None:

            print(
                f"COMPLEXITY: {plan.complexity_score} "
                f"({plan.complexity_band})"
            )

        if plan.sql:

            print(
                "SQL:"
            )

            print(
                plan.sql
            )

        print()


# ============================================================
# COMMAND LINE TEST
# ============================================================

if __name__ == "__main__":

    test_questions()