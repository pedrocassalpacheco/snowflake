"""
schema_discovery.py - Build the routing system prompt.

Two modes:
  1. AUTO   — Calls Snowflake to export the semantic view YAML, parses it,
              and generates a structured system prompt describing tables,
              metrics, and relationships.  The LLM then knows exactly what
              data is available and when to call the Snowflake tool.

  2. STATIC — Uses hand-written instructions from config.yaml.  Useful when
              you want full control, don't want a startup call to Snowflake,
              or need to augment the prompt with domain knowledge the YAML
              doesn't capture.

Both modes produce a system prompt string consumed by agent.py.
"""

from __future__ import annotations

import logging

import yaml

from snowflake_client import SnowflakeClient

logger = logging.getLogger(__name__)

SYSTEM_PROMPT_HEADER = """You are a helpful data analyst assistant.  You have
access to a tool called `query_snowflake` that sends natural-language questions
to a Snowflake Cortex Analyst service, which translates them into SQL, executes
the query, and returns results.

IMPORTANT RULES:
- Call the `query_snowflake` tool ONLY for questions that need real data from
  the database described below.
- For greetings, general knowledge, or off-topic questions, answer directly
  WITHOUT calling the tool.
- When you receive tool results, summarise them clearly for the user.
- If Cortex Analyst returns suggestions instead of SQL, relay those suggestions
  to the user and ask them to refine their question.
"""

STATIC_SECTION_HEADER = """
=== DATA AVAILABLE IN SNOWFLAKE ===
"""

AUTO_SECTION_HEADER = """
=== DATA MODEL (auto-discovered from Snowflake semantic view) ===
"""


def build_system_prompt_static(instructions: str) -> str:
    """Mode: STATIC. Combine the header with hand-written instructions."""
    return SYSTEM_PROMPT_HEADER + STATIC_SECTION_HEADER + instructions.strip()


def build_system_prompt_auto(client: SnowflakeClient) -> str:
    """Mode: AUTO. Export the semantic view YAML from Snowflake and convert
    it into a concise schema description for the LLM system prompt.
    """
    logger.info("Discovering schema from Snowflake semantic view...")
    raw_yaml = client.export_semantic_view_yaml()
    model = yaml.safe_load(raw_yaml)

    sections: list[str] = []
    sections.append(f"Semantic view: {model.get('name', 'unknown')}")
    if model.get("description"):
        sections.append(f"Description: {model['description']}")

    for table in model.get("tables", []):
        tname = table.get("name", "?")
        tdesc = table.get("description", "")
        sections.append(f"\nTABLE: {tname}")
        if tdesc:
            sections.append(f"  Description: {tdesc}")

        dims = table.get("dimensions", [])
        if dims:
            dim_names = [d["name"] for d in dims]
            sections.append(f"  Dimensions: {', '.join(dim_names)}")

        time_dims = table.get("time_dimensions", [])
        if time_dims:
            td_names = [d["name"] for d in time_dims]
            sections.append(f"  Time dimensions: {', '.join(td_names)}")

        facts = table.get("facts", [])
        if facts:
            fact_names = [f["name"] for f in facts]
            sections.append(f"  Facts: {', '.join(fact_names)}")

        metrics = table.get("metrics", [])
        if metrics:
            for m in metrics:
                sections.append(
                    f"  Metric: {m['name']} — {m.get('description', '')}"
                )

        filters = table.get("filters", [])
        if filters:
            for f in filters:
                sections.append(
                    f"  Filter: {f['name']} — {f.get('description', '')}"
                )

    rels = model.get("relationships", [])
    if rels:
        sections.append("\nRELATIONSHIPS:")
        for r in rels:
            cols = r.get("relationship_columns", [])
            join_desc = ", ".join(
                f"{c['left_column']} = {c['right_column']}" for c in cols
            )
            sections.append(
                f"  {r['left_table']} -> {r['right_table']} ON {join_desc}"
            )

    vqs = model.get("verified_queries", [])
    if vqs:
        sections.append("\nEXAMPLE QUESTIONS THIS MODEL CAN ANSWER:")
        for vq in vqs:
            sections.append(f"  - {vq.get('question', '')}")

    sections.append(
        "\nWHEN TO QUERY SNOWFLAKE: Use the query_snowflake tool for any "
        "question about the data described above.\n"
        "WHEN NOT TO QUERY: Greetings, general knowledge, off-topic."
    )

    schema_text = "\n".join(sections)
    return SYSTEM_PROMPT_HEADER + AUTO_SECTION_HEADER + schema_text
