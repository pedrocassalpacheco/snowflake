"""
snowflake_client.py - Snowflake Python SDK client.

Handles three concerns:
  1. Authentication via Snowflake Python Connector (supports multiple auth methods)
  2. Executing arbitrary SQL via the official Snowflake SDK
  3. Calling Cortex Analyst for text-to-SQL (REST API)

Uses the official Snowflake Python Connector for better reliability and auth handling.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import requests
import snowflake.connector
from snowflake.connector import DictCursor

logger = logging.getLogger(__name__)


@dataclass
class SnowflakeConfig:
    account: str  # e.g., "job46356" (without .snowflakecomputing.com)
    user: str
    password: str | None = None
    pat_token: str | None = None  # Personal Access Token for Cortex Analyst API
    authenticator: str | None = None  # e.g., "externalbrowser" for SSO
    warehouse: str = "COMPUTE_WH"
    database: str | None = None
    schema: str | None = None
    role: str | None = None
    semantic_view: str = ""  # Full path: DATABASE.SCHEMA.VIEW_NAME


class SnowflakeClient:
    """Wrapper around Snowflake Python SDK and Cortex Analyst REST API."""

    def __init__(self, config: SnowflakeConfig) -> None:
        self.config = config
        
        # Build connection parameters
        conn_params = {
            "account": config.account,
            "user": config.user,
            "warehouse": config.warehouse,
        }
        
        if config.password:
            conn_params["password"] = config.password
        if config.authenticator:
            conn_params["authenticator"] = config.authenticator
        if config.database:
            conn_params["database"] = config.database
        if config.schema:
            conn_params["schema"] = config.schema
        if config.role:
            conn_params["role"] = config.role
            
        # Create connection
        self._conn = snowflake.connector.connect(**conn_params)
        logger.info("Connected to Snowflake account: %s", config.account)
        
        # For Cortex Analyst REST API calls
        self._account_url = f"https://{config.account}.snowflakecomputing.com"
        self._session = requests.Session()

    def close(self) -> None:
        """Close the Snowflake connection."""
        if self._conn:
            self._conn.close()
            logger.debug("Snowflake connection closed")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    # --------------------------------------------------------------------- #
    #  SQL Execution via SDK                                                 #
    # --------------------------------------------------------------------- #

    def execute_sql(
        self, sql: str, *, fetch: bool = True
    ) -> dict[str, Any]:
        """Execute a single SQL statement via the Snowflake SDK.

        Returns a dict with:
          - data: List of rows (each row as a list)
          - columns: List of column names
          - rowcount: Number of rows affected/returned
        """
        cursor = self._conn.cursor(DictCursor)
        try:
            cursor.execute(sql)
            
            if fetch and cursor.description:
                # Query returns results
                rows = cursor.fetchall()
                columns = [col[0] for col in cursor.description]
                return {
                    "data": [[row[col] for col in columns] for row in rows],
                    "columns": columns,
                    "rowcount": cursor.rowcount,
                    "status": "SUCCEEDED",
                }
            else:
                # DDL/DML with no results
                return {
                    "data": [],
                    "columns": [],
                    "rowcount": cursor.rowcount,
                    "status": "SUCCEEDED",
                }
        except Exception as e:
            logger.error("SQL execution failed: %s", e)
            return {
                "data": [],
                "columns": [],
                "rowcount": 0,
                "status": "FAILED_WITH_ERROR",
                "error": str(e),
            }
        finally:
            cursor.close()

    # --------------------------------------------------------------------- #
    #  Cortex Analyst — natural language to SQL (REST API)                   #
    # --------------------------------------------------------------------- #

    def ask_cortex_analyst(
        self,
        question: str,
        conversation_history: list[dict] | None = None,
    ) -> dict[str, Any]:
        """Send a question to Cortex Analyst and return the full response.

        Supports multi-turn conversations when `conversation_history` is
        provided.  The history should be a list of message dicts with
        `role` ("user" | "analyst") and `content` (list of content blocks).

        Returns a dict with keys: request_id, message, warnings,
        response_metadata.
        
        Note: Uses REST API since Cortex Analyst is not yet in the Python SDK.
        """
        url = f"{self._account_url}/api/v2/cortex/analyst/message"
        
        # Use PAT token if provided, otherwise try to get session token
        if self.config.pat_token:
            token = self.config.pat_token
            logger.debug("Using PAT token for Cortex Analyst API")
        else:
            # Get authentication token from the active session
            try:
                token = self._conn._rest._token_accessor.token
            except AttributeError:
                # Fallback to rest.token
                token = self._conn.rest.token
            logger.debug("Using SDK session token for Cortex Analyst API")
        
        # Use Bearer token format for Cortex Analyst API
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

        messages = list(conversation_history or [])
        messages.append({
            "role": "user",
            "content": [{"type": "text", "text": question}],
        })

        body: dict[str, Any] = {
            "messages": messages,
            "semantic_view": self.config.semantic_view,
        }

        resp = self._session.post(url, json=body, headers=headers)
        
        # Better error handling to show the actual error message
        if not resp.ok:
            error_detail = resp.text
            try:
                error_json = resp.json()
                error_detail = error_json.get("message", error_detail)
            except:
                pass
            raise RuntimeError(
                f"Cortex Analyst API error ({resp.status_code}): {error_detail}"
            )
            
        return resp.json()

    def execute_sql_via_rest(self, sql: str) -> dict[str, Any]:
        """Execute SQL statement via REST API.
        
        Uses the /api/v2/statements endpoint to execute SQL and returns results.
        
        Returns dict with:
          - data: List of rows
          - columns: List of column names  
          - status: Execution status
        """
        url = f"{self._account_url}/api/v2/statements"
        
        # Use PAT token if provided, otherwise try to get session token
        if self.config.pat_token:
            token = self.config.pat_token
        else:
            try:
                token = self._conn._rest._token_accessor.token
            except AttributeError:
                token = self._conn.rest.token
        
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        
        body = {
            "statement": sql,
            "timeout": 60,
            "database": self.config.database,
            "schema": self.config.schema,
            "warehouse": self.config.warehouse,
        }
        
        resp = self._session.post(url, json=body, headers=headers)
        
        if not resp.ok:
            error_detail = resp.text
            try:
                error_json = resp.json()
                error_detail = error_json.get("message", error_detail)
            except:
                pass
            raise RuntimeError(
                f"SQL execution API error ({resp.status_code}): {error_detail}"
            )
        
        result = resp.json()
        
        # Extract data and columns from the response
        return {
            "data": result.get("data", []),
            "columns": [col["name"] for col in result.get("resultSetMetaData", {}).get("rowType", [])],
            "rowcount": result.get("rowCount", 0),
            "status": result.get("statementStatusUrl", "SUCCEEDED"),
        }

    # --------------------------------------------------------------------- #
    #  Semantic view introspection                                           #
    # --------------------------------------------------------------------- #

    def export_semantic_view_yaml(self) -> str:
        """Retrieve the YAML definition of the configured semantic view.

        Uses SYSTEM$READ_YAML_FROM_SEMANTIC_MODEL via the SDK.
        Returns the raw YAML string.
        """
        sql = (
            f"SELECT SYSTEM$READ_YAML_FROM_SEMANTIC_MODEL("
            f"'{self.config.semantic_view}')"
        )
        result = self.execute_sql(sql)
        
        if result.get("status") != "SUCCEEDED":
            raise RuntimeError(
                f"Could not export semantic view: {result.get('error', 'Unknown error')}"
            )
            
        rows = result.get("data", [])
        if rows and rows[0]:
            return rows[0][0]
            
        raise RuntimeError(
            f"Could not export semantic view: {self.config.semantic_view}"
        )

    # --------------------------------------------------------------------- #
    #  Helpers                                                               #
    # --------------------------------------------------------------------- #

    @staticmethod
    def extract_sql(analyst_response: dict) -> str | None:
        """Pull the SQL statement out of a Cortex Analyst response."""
        for block in analyst_response.get("message", {}).get("content", []):
            if block.get("type") == "sql":
                return block.get("statement")
        return None

    @staticmethod
    def extract_text(analyst_response: dict) -> str | None:
        """Pull the text explanation out of a Cortex Analyst response."""
        for block in analyst_response.get("message", {}).get("content", []):
            if block.get("type") == "text":
                return block.get("text")
        return None

    @staticmethod
    def extract_suggestions(analyst_response: dict) -> list[str]:
        """Pull suggestions from an ambiguous Cortex Analyst response."""
        for block in analyst_response.get("message", {}).get("content", []):
            if block.get("type") == "suggestions":
                return block.get("suggestions", [])
        return []
