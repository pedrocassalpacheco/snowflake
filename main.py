"""
main.py - CLI entry point for the Snowflake Cortex Analyst Agent.

Usage:
    python main.py                      # uses config.yaml in current dir
    python main.py --config path/to.yaml
    python main.py --mode static        # override routing mode
    python main.py --mode auto          # override routing mode

Environment variables (or .env file):
    SNOWFLAKE_ACCOUNT  - Snowflake account identifier (e.g., "job46356")
    SNOWFLAKE_USER     - Snowflake username
    SNOWFLAKE_PASSWORD - Snowflake password (or use authenticator=externalbrowser)
    ANTHROPIC_API_KEY  - API key for Claude (Anthropic)
    OPENAI_API_KEY     - API key for OpenAI (GPT models)
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel

from agent import Agent, LLMConfig
from schema_discovery import build_system_prompt_auto, build_system_prompt_static
from snowflake_client import SnowflakeClient, SnowflakeConfig

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
)

# Suppress AWS/boto logging (Snowflake SDK dependency)
logging.getLogger("botocore").setLevel(logging.WARNING)
logging.getLogger("boto3").setLevel(logging.WARNING)

logger = logging.getLogger("main")


def resolve_env(value: str) -> str:
    """Replace ${VAR} placeholders with environment variable values."""
    if isinstance(value, str) and value.startswith("${") and value.endswith("}"):
        var_name = value[2:-1]
        resolved = os.environ.get(var_name)
        if not resolved:
            logger.error("Environment variable %s is not set.", var_name)
            sys.exit(1)
        return resolved
    return value


def load_config(path: str) -> dict:
    """Load and resolve the YAML configuration file."""
    raw = Path(path).read_text()
    cfg = yaml.safe_load(raw)

    cfg["snowflake"]["account"] = resolve_env(cfg["snowflake"]["account"])
    cfg["snowflake"]["user"] = resolve_env(cfg["snowflake"]["user"])
    if cfg["snowflake"].get("password"):
        cfg["snowflake"]["password"] = resolve_env(cfg["snowflake"]["password"])
    cfg["llm"]["api_key"] = resolve_env(cfg["llm"]["api_key"])

    return cfg


def create_llm(llm_cfg: LLMConfig) -> BaseChatModel:
    """Create a LangChain chat model based on the provider."""
    provider = llm_cfg.provider.lower()
    
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        logger.info("Using Anthropic (Claude) - model: %s", llm_cfg.model)
        return ChatAnthropic(
            model=llm_cfg.model,
            api_key=llm_cfg.api_key,
            temperature=llm_cfg.temperature,
            max_tokens=llm_cfg.max_tokens,
        )
    elif provider == "openai":
        from langchain_openai import ChatOpenAI
        logger.info("Using OpenAI - model: %s", llm_cfg.model)
        return ChatOpenAI(
            model=llm_cfg.model,
            api_key=llm_cfg.api_key,
            temperature=llm_cfg.temperature,
            max_tokens=llm_cfg.max_tokens,
        )
    else:
        logger.error("Unknown LLM provider: %s (expected 'anthropic' or 'openai')", provider)
        sys.exit(1)


def build_agent(cfg: dict, mode_override: str | None = None) -> Agent:
    """Construct the Agent from the loaded config."""
    # Get PAT token from environment for Cortex Analyst API
    pat_token = os.environ.get("SNOWFLAKE_PAT")
    if pat_token:
        logger.info("Using PAT token from SNOWFLAKE_PAT for Cortex Analyst API")
    else:
        logger.warning("SNOWFLAKE_PAT not set - will try SDK session token (may fail)")
    
    sf_cfg = SnowflakeConfig(
        account=cfg["snowflake"]["account"],
        user=cfg["snowflake"]["user"],
        password=cfg["snowflake"].get("password"),
        pat_token=pat_token,
        authenticator=cfg["snowflake"].get("authenticator"),
        warehouse=cfg["snowflake"]["warehouse"],
        database=cfg["snowflake"].get("database"),
        schema=cfg["snowflake"].get("schema"),
        role=cfg["snowflake"].get("role"),
        semantic_view=cfg["snowflake"]["semantic_view"],
    )
    sf_client = SnowflakeClient(sf_cfg)

    mode = mode_override or cfg["routing"]["mode"]
    if mode == "auto":
        logger.info("Routing mode: AUTO — discovering schema from Snowflake...")
        system_prompt = build_system_prompt_auto(sf_client)
    elif mode == "static":
        logger.info("Routing mode: STATIC — using config instructions.")
        system_prompt = build_system_prompt_static(
            cfg["routing"]["static_instructions"]
        )
    else:
        logger.error("Unknown routing mode: %s (expected 'auto' or 'static')", mode)
        sys.exit(1)

    logger.debug("System prompt length: %d chars", len(system_prompt))

    llm_cfg = LLMConfig(
        provider=cfg["llm"]["provider"],
        api_key=cfg["llm"]["api_key"],
        model=cfg["llm"]["model"],
        temperature=cfg["llm"].get("temperature", 0.0),
        max_tokens=cfg["llm"].get("max_tokens", 4096),
    )
    
    llm = create_llm(llm_cfg)

    return Agent(llm, sf_client, system_prompt)


def interactive_loop(agent: Agent) -> None:
    """Run an interactive chat loop in the terminal."""
    print("\n" + "=" * 60)
    print("  Snowflake Cortex Analyst Agent (LangChain)")
    print("  Type your question, or 'quit' to exit.")
    print("  Type 'reset' to clear conversation history.")
    print("=" * 60 + "\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        if user_input.lower() == "reset":
            agent.reset()
            print("[Conversation history cleared]\n")
            continue

        result = agent.chat(user_input)

        if result.tool_was_called and result.sql:
            print(f"\n[SQL] {result.sql}\n")

        print(f"Agent: {result.answer}\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Snowflake Cortex Analyst Agent CLI"
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to config.yaml (default: config.yaml)",
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "static"],
        default=None,
        help="Override routing mode from config",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    agent = build_agent(cfg, mode_override=args.mode)
    interactive_loop(agent)


if __name__ == "__main__":
    main()
