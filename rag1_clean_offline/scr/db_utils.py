# db_utils.py
import pandas as pd
import time
from databricks.sdk import WorkspaceClient

WAREHOUSE_ID = "8e8a4fadeff097d0"
CATALOG = "bakehouse"
SCHEMA = "metadata"

w = WorkspaceClient()

def run_sql(sql: str, timeout=120):
    resp = w.statement_execution.execute_statement(
        statement=sql,
        warehouse_id=WAREHOUSE_ID,
        catalog=CATALOG,
        schema=SCHEMA,
        wait_timeout="50s"    # ONLY allowed values: 5–50s
    )
    stmt = resp.statement_id

    start = time.time()
    latest = resp

    while latest.status.state not in ("SUCCEEDED", "FAILED", "CANCELED"):
        if time.time() - start > timeout:
            raise TimeoutError("⏳ Warehouse timeout")
        time.sleep(1)
        latest = w.statement_execution.get_statement(statement_id=stmt)

    if latest.status.state != "SUCCEEDED":
        raise RuntimeError(f"Databricks error → {latest.status.state}")

    if not latest.result or not latest.result.data_array:
        return pd.DataFrame()

    columns = [c.name for c in latest.manifest.schema.columns]
    rows = latest.result.data_array
    return pd.DataFrame(rows, columns=columns)
