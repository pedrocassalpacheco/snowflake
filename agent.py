"""
agent.py - LangChain-based agent with Snowflake tool calling.

This module implements the core agent loop:
  1. Send the user message + tool definitions to the LLM.
  2. If the LLM requests a tool call, execute it against Cortex Analyst.
  3. Feed the tool result back to the LLM for a final answer.
  4. Return the assistant's response.

Uses LangChain for portability across providers (Claude, GPT-4, Gemini, etc.).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage, SystemMessage
from langchain_core.tools import tool

from snowflake_client import SnowflakeClient

logger = logging.getLogger(__name__)


@dataclass
class LLMConfig:
    provider: str  # "anthropic", "openai", etc.
    api_key: str
    model: str
    temperature: float = 0.0
    max_tokens: int = 4096


@dataclass
class AgentResult:
    """What the agent returns after processing a user message."""

    answer: str
    sql: str | None = None
    tool_was_called: bool = False
    raw_analyst_response: dict | None = None


class Agent:
    """Conversational agent that routes data questions to Snowflake."""

    def __init__(
        self,
        llm: BaseChatModel,
        snowflake_client: SnowflakeClient,
        system_prompt: str,
    ) -> None:
        self._sf = snowflake_client
        self._system_prompt = system_prompt
        self._history: list[Any] = []
        self._analyst_history: list[dict] = []
        
        # Create the tool as a bound method
        @tool
        def query_snowflake(question: str) -> str:
            """Query Snowflake database for ANY data-related question.
            
            ALWAYS use this tool for questions about:
            - Products, orders, customers, revenue, sales
            - Metrics, trends, rankings, comparisons
            - Any database lookups or analytics
            
            DO NOT ask for clarification. Pass the question directly.
            Cortex Analyst will handle ambiguity and generate appropriate SQL.
            
            Args:
                question: The user's question exactly as asked.
            
            Returns:
                Query results with SQL and data interpretation.
            """
            return self._execute_query_snowflake_tool(question)
        
        self._query_snowflake_tool = query_snowflake
        self._llm = llm.bind_tools([query_snowflake])
        
        # Track last tool execution details for result
        self._last_sql: str | None = None
        self._last_analyst_response: dict | None = None

    def reset(self) -> None:
        """Clear conversation history."""
        self._history.clear()
        self._analyst_history.clear()
        self._last_sql = None
        self._last_analyst_response = None

    def _execute_query_snowflake_tool(self, question: str) -> str:
        """Execute the Snowflake query tool and return the formatted result."""
        logger.info("Tool call: query_snowflake(%r)", question)
        
        try:
            # Step 1: Ask Cortex Analyst for SQL
            analyst_response = self._sf.ask_cortex_analyst(
                question, conversation_history=self._analyst_history
            )
        except RuntimeError as e:
            logger.error("Cortex Analyst call failed: %s", e)
            raise

        sql = self._sf.extract_sql(analyst_response)
        text = self._sf.extract_text(analyst_response)
        suggestions = self._sf.extract_suggestions(analyst_response)

        # Step 2: Execute the SQL if we have one
        query_results = None
        if sql:
            try:
                logger.info("Executing SQL via REST API...")
                query_results = self._sf.execute_sql_via_rest(sql)
                logger.info("Query returned %d rows", query_results.get("rowcount", 0))
            except RuntimeError as e:
                logger.error("SQL execution failed: %s", e)
                # Continue anyway - return what Cortex Analyst said

        self._analyst_history.append({
            "role": "user",
            "content": [{"type": "text", "text": question}],
        })
        self._analyst_history.append(analyst_response.get("message", {}))

        # Store for AgentResult
        self._last_sql = sql
        self._last_analyst_response = analyst_response

        return self._format_tool_result(sql, text, suggestions, query_results)

    def chat(self, user_message: str) -> AgentResult:
        """Process a user message through the full agent loop.

        Steps:
          1. Append user message to history.
          2. Call LLM with tool definitions.
          3. If a tool call is requested, execute against Cortex Analyst.
          4. Feed tool result back to LLM for final answer.
          5. Return AgentResult.
        """
        # Reset tool tracking
        self._last_sql = None
        self._last_analyst_response = None
        
        self._history.append(HumanMessage(content=user_message))

        # Build messages with system prompt
        messages = [SystemMessage(content=self._system_prompt)] + self._history

        logger.info("Calling LLM with %d messages and tools...", len(messages))
        response = self._llm.invoke(messages)

        # Check if LLM wants to use tools
        if response.tool_calls:
            logger.info("✓ LLM requested %d tool call(s)", len(response.tool_calls))
            
            # Store assistant's response with tool calls
            self._history.append(response)

            # Execute each tool call
            for tool_call in response.tool_calls:
                tool_name = tool_call["name"]
                tool_args = tool_call["args"]
                tool_id = tool_call["id"]

                if tool_name == "query_snowflake":
                    result = self._query_snowflake_tool.invoke(tool_args)
                else:
                    result = f"Error: Unknown tool {tool_name}"
                    logger.error("Unknown tool requested: %s", tool_name)

                # Add tool result to history
                self._history.append(ToolMessage(
                    content=result,
                    tool_call_id=tool_id,
                ))

            # Get final response with tool results
            logger.info("Calling LLM again with tool results...")
            messages = [SystemMessage(content=self._system_prompt)] + self._history
            final_response = self._llm.invoke(messages)

            answer = final_response.content
            self._history.append(AIMessage(content=answer))

            return AgentResult(
                answer=answer,
                sql=self._last_sql,
                tool_was_called=True,
                raw_analyst_response=self._last_analyst_response,
            )
        else:
            # No tool use, direct answer
            logger.warning("✗ LLM did NOT call any tools - answering directly")
            answer = response.content
            self._history.append(AIMessage(content=answer))
            return AgentResult(answer=answer)

    @staticmethod
    def _format_tool_result(
        sql: str | None,
        text: str | None,
        suggestions: list[str],
        query_results: dict | None = None,
    ) -> str:
        """Format the Cortex Analyst response as a tool result string."""
        parts: list[str] = []
        if text:
            parts.append(f"Interpretation: {text}")
        if sql:
            parts.append(f"SQL generated: {sql}")
        
        # Add query results if available
        if query_results:
            rowcount = query_results.get("rowcount", 0)
            parts.append(f"\nQuery Results ({rowcount} rows):")
            
            columns = query_results.get("columns", [])
            data = query_results.get("data", [])
            
            if columns and data:
                # Format as a simple table
                parts.append("  " + " | ".join(columns))
                parts.append("  " + "-" * (len(" | ".join(columns))))
                
                # Show up to 10 rows
                for row in data[:10]:
                    parts.append("  " + " | ".join(str(cell) for cell in row))
                
                if len(data) > 10:
                    parts.append(f"  ... ({len(data) - 10} more rows)")
        
        if suggestions:
            parts.append("\nSuggestions (question was ambiguous):")
            for s in suggestions:
                parts.append(f"  - {s}")
        
        return "\n".join(parts) if parts else "No results returned."
