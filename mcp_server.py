"""
MCP server for the Claims Intelligence project.

Exposes:
1. Database exploration tools
2. Read-only SQL tools
3. Machine-learning anomaly detection
4. Client-facility relationship analysis
5. County-level claims investigation
6. Statistical claims analysis

Uses MCP Python SDK 2.x (MCPServer).
"""

import json
import logging

from decimal import Decimal
from datetime import date, datetime

from mcp.server.mcpserver import MCPServer

# Existing database functions
from tools import (
    list_tables as db_list_tables,
    get_schema as db_get_schema,
    validate_sql as db_validate_sql,
    validate_sql_identifiers as db_validate_sql_identifiers,
    run_select as db_run_select,
    explain_query as db_explain_query,
)

# Machine-learning and statistical anomaly functions
from advanced_anomaly import (
    analyze_claim_ml_anomalies,
    analyze_relationship_anomalies,
    analyze_count_dispersion,
)

# County investigation functions
from anomaly_investigator import (
    investigate_county,
    compare_county_to_national,
    analyze_claim_distribution,
)
from benchmark_engine import benchmark_county


# ============================================================
# CONFIGURATION
# ============================================================

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger("claims_agent.mcp_server")

MAX_ROWS_LIMIT = 1000

mcp = MCPServer("claims-intelligence-server")


# ============================================================
# JSON SERIALIZATION
# ============================================================

def json_default(value):
    """
    Convert database values into JSON-compatible values.
    """

    if isinstance(value, (Decimal, date, datetime)):
        return str(value)

    return str(value)


def serialize_result(result):
    """
    Convert analytical results into JSON strings.
    """

    return json.dumps(
        result,
        default=json_default
    )




def execute_analytical_query(sql, max_rows=MAX_ROWS_LIMIT):
    """Validate and execute analytical SELECTs inside the MCP server."""
    clean_sql = db_validate_sql(sql)
    db_validate_sql_identifiers(clean_sql)
    bounded_rows = min(max(int(max_rows), 1), MAX_ROWS_LIMIT)
    return db_run_select(clean_sql, max_rows=bounded_rows)


# ============================================================
# 1. DATABASE EXPLORATION TOOLS
# ============================================================

@mcp.tool()
def list_tables() -> str:
    """
    List public tables available in the claims PostgreSQL database.
    """

    result = db_list_tables()

    return serialize_result(result)


@mcp.tool()
def get_schema(table_name: str) -> str:
    """
    Retrieve the columns, data types and nullability
    of a specified database table.
    """

    if not table_name or not table_name.replace("_", "").isalnum():
        raise ValueError("Provide a valid table name.")

    columns = db_get_schema(table_name)

    result = [
        {
            "column": row[0],
            "data_type": row[1],
            "nullable": row[2] == "YES",
        }
        for row in columns
    ]

    return serialize_result(result)


# ============================================================
# 2. READ-ONLY SQL TOOLS
# ============================================================

@mcp.tool()
def validate_sql(sql: str) -> str:
    """
    Validate a SQL query before execution.

    Only approved read-only SELECT queries are allowed.
    """

    clean_sql = db_validate_sql(sql)

    db_validate_sql_identifiers(clean_sql)

    return serialize_result({
        "valid": True,
        "sql": clean_sql
    })


@mcp.tool()
def execute_sql(
    sql: str,
    max_rows: int | None = None
) -> str:
    """
    Execute a validated read-only SELECT query.

    Database modifications are prohibited.
    """

    clean_sql = db_validate_sql(sql)

    db_validate_sql_identifiers(clean_sql)

    if max_rows is None:

        result = db_run_select(clean_sql)

    else:

        max_rows = min(
            max(int(max_rows), 1),
            MAX_ROWS_LIMIT
        )

        result = db_run_select(
            clean_sql,
            max_rows=max_rows
        )

    return serialize_result(result)


@mcp.tool()
def explain_sql(sql: str) -> str:
    """
    Return the PostgreSQL execution plan and estimated query cost.
    """

    clean_sql = db_validate_sql(sql)

    db_validate_sql_identifiers(clean_sql)

    result = db_explain_query(clean_sql)

    return serialize_result(result)


# ============================================================
# 3. MACHINE-LEARNING ANOMALY DETECTION
# ============================================================

@mcp.tool()
def run_claim_anomaly_detection(
    limit: int = 5000,
    contamination: float = 0.02,
    result_limit: int = 100
) -> str:
    """
    Identify unusual claims using Isolation Forest and
    Local Outlier Factor (LOF).

    Returns claims flagged by either model, including
    model scores and supporting feature evidence.

    An anomaly is not proof of fraud.
    Results require human investigation.
    """

    result = analyze_claim_ml_anomalies(
        limit=limit,
        contamination=contamination,
        result_limit=result_limit,
        query_executor=execute_analytical_query
    )

    return serialize_result(result)


# ============================================================
# 4. CLIENT-FACILITY RELATIONSHIP ANALYSIS
# ============================================================

@mcp.tool()
def analyze_client_facility_relationships(
    minimum_interactions: int = 5,
    limit: int = 100
) -> str:
    """
    Identify unusually frequent relationships between
    clients and healthcare facilities.

    Returns interaction counts, density scores and
    investigation signals.

    High interaction density is an investigation signal,
    not proof of wrongdoing.
    """

    result = analyze_relationship_anomalies(
        minimum_interactions=minimum_interactions,
        limit=limit,
        query_executor=execute_analytical_query
    )

    return serialize_result(result)


# ============================================================
# 5. CLAIM COUNT DISPERSION ANALYSIS
# ============================================================

@mcp.tool()
def analyze_monthly_claim_dispersion() -> str:
    """
    Analyse monthly claims-count variation.

    Calculates the variance-to-mean ratio and recommends
    whether a Poisson or Negative Binomial model is more
    suitable for monitoring claim counts.
    """

    result = analyze_count_dispersion(query_executor=execute_analytical_query)

    return serialize_result(result)


# ============================================================
# 6. COUNTY-LEVEL CLAIMS INVESTIGATION
# ============================================================

@mcp.tool()
def investigate_county_claims(county: str) -> str:
    """
    Generate a detailed analytical profile of a county.

    Includes:
    - Claims overview
    - Claim type distribution
    - Facility concentration
    - Insurer distribution
    - Monthly claims behaviour
    - Largest claims
    - Cancellation behaviour
    """

    if not county or not county.strip():
        raise ValueError("A county name is required.")

    result = investigate_county(county.strip(), query_executor=execute_analytical_query)

    return serialize_result(result)


# ============================================================
# 7. COUNTY-TO-NATIONAL COMPARISON
# ============================================================

@mcp.tool()
def compare_county_claims_to_national(county: str) -> str:
    """
    Compare a county's claims statistics against
    national claims statistics.

    Returns:
    - County average claim amount
    - National average claim amount
    - Average difference
    - Percentage difference
    - County claim count
    - National claim count
    - County share of total claims
    """

    if not county or not county.strip():
        raise ValueError("A county name is required.")

    result = compare_county_to_national(county.strip(), query_executor=execute_analytical_query)

    return serialize_result(result)




# ============================================================
# 8. COUNTY BENCHMARK ANALYSIS
# ============================================================

@mcp.tool()
def benchmark_county_claims(county: str) -> str:
    """Compare county claim amounts with national and claim-type benchmarks."""
    if not county or not county.strip():
        raise ValueError("A county name is required.")
    result = benchmark_county(
        county.strip(),
        query_executor=execute_analytical_query
    )
    return serialize_result(result)


# ============================================================
# 9. CLAIM AMOUNT DISTRIBUTION ANALYSIS
# ============================================================

@mcp.tool()
def analyze_county_claim_distribution(county: str) -> str:
    """
    Analyse the distribution of claim amounts within
    a specified county.

    Returns:
    - Minimum and maximum claim amounts
    - Average and median claim amounts
    - Percentiles (P25, P50, P75, P90, P95, P99)
    - Claim amount buckets
    - Largest claims
    """

    if not county or not county.strip():
        raise ValueError("A county name is required.")

    result = analyze_claim_distribution(county.strip(), query_executor=execute_analytical_query)

    return serialize_result(result)


# ============================================================
# SERVER STARTUP
# ============================================================

if __name__ == "__main__":

    logger.info("Starting Claims Intelligence MCP Server...")

    mcp.run(transport="stdio")