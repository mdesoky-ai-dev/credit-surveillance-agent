"""Step 1: verify Databricks workspace auth, Unity Catalog access, and SQL warehouses.

Run from the project root:
    python scripts/check_connection.py
"""

from __future__ import annotations

import sys

from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import DatabricksError
from dotenv import load_dotenv


def main() -> int:
    load_dotenv()  # SDK reads DATABRICKS_HOST / DATABRICKS_TOKEN from env

    try:
        w = WorkspaceClient()
        me = w.current_user.me()
    except (DatabricksError, ValueError) as exc:
        print(f"Auth failed: {exc}")
        return 1

    print(f"Connected as: {me.user_name}")
    print(f"Workspace:    {w.config.host}")

    try:
        catalogs = [c.name for c in w.catalogs.list() if c.name]
        print(f"Catalogs:     {', '.join(catalogs) or '(none visible)'}")
    except DatabricksError as exc:
        print(f"Unity Catalog check failed: {exc}")
        return 1

    warehouses = list(w.warehouses.list())
    if not warehouses:
        print("Warehouse:    none found - create a serverless SQL warehouse")
    for wh in warehouses:
        state = wh.state.value if wh.state else "unknown"
        print(f"Warehouse:    {wh.name} [{state}] id={wh.id}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
