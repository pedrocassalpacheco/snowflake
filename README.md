# Snowflake Cortex Analyst Agent

A Python project that connects LLMs to Snowflake's Cortex Analyst via tool calling. Uses LangChain for portability across providers (Claude, GPT-4, Gemini, etc.) and the official Snowflake Python SDK for reliable database connectivity.

> **Note**: Now using the official Snowflake Python SDK instead of REST API calls. If you're upgrading from an older version, see [SDK_MIGRATION.md](SDK_MIGRATION.md).

## Key Features

- **Multi-provider support**: Switch between Anthropic (Claude), OpenAI (GPT-4), or other providers by changing config
- **Official Snowflake SDK**: More reliable authentication and connection management
- **LangChain-based**: Provider-agnostic architecture makes it easy to add new models
- **Tool calling**: Automatic routing to Snowflake when data queries are needed
- **Conversation memory**: Multi-turn conversations with history tracking

## Architecture

```
User  →  main.py (CLI)  →  agent.py (LangChain + tool loop)
                               │
                               ├── LLM decides: answer directly
                               │   (greetings, general knowledge)
                               │
                               └── LLM decides: call query_snowflake tool
                                       │
                                       ▼
                               snowflake_client.py
                                       │
                                       ▼
                               Cortex Analyst REST API
                               (text → SQL → results)
```

## Switching LLM Providers

To switch between providers, just edit `config.yaml`:

```yaml
# Use Anthropic Claude
llm:
  provider: "anthropic"
  api_key: "${ANTHROPIC_API_KEY}"
  model: "claude-3-5-sonnet-20241022"

# Or use OpenAI GPT-4
llm:
  provider: "openai"
  api_key: "${OPENAI_API_KEY}"
  model: "gpt-4o"
```

No code changes needed — LangChain handles the provider differences automatically.

## Two Routing Modes

| Mode | How it works | Best for |
|------|-------------|----------|
| `auto` | Exports the semantic view YAML from Snowflake at startup and builds the system prompt dynamically | Production — always in sync with the latest schema |
| `static` | Uses hand-written instructions in `config.yaml` | Development, offline testing, or when you need custom routing logic |

## Files

| File | Purpose |
|------|---------|
| `config.yaml` | Connection settings, LLM provider & config, routing mode, static instructions |
| `main.py` | CLI entry point — loads config, creates LangChain model, builds agent |
| `agent.py` | Core agent loop — LangChain chat model with tool calling |
| `snowflake_client.py` | Snowflake REST API client (SQL API + Cortex Analyst) |
| `schema_discovery.py` | Builds the system prompt (auto from Snowflake or static from config) |
| `pyproject.toml` | Python dependencies (LangChain, provider SDKs) |

## Setup

### 1. Prerequisites
- Python 3.13+
- A Snowflake account with Cortex Analyst enabled
- A semantic view (already created: `ECOMMERCE_DB.ECOMMERCE.ECOMMERCE_SEMANTIC_VIEW`)
- Snowflake credentials:
  - Username and password, OR
  - SSO/browser authentication
- An API key for your chosen LLM provider:
  - Anthropic API key for Claude
  - OpenAI API key for GPT models

### 2. Install dependencies

```bash
cd snowflake
uv sync  # or: pip install -e .
```

### 3. Configure environment

Create a `.env` file (or export environment variables):

```bash
# Snowflake credentials
SNOWFLAKE_ACCOUNT=job46356         # Your account identifier
SNOWFLAKE_USER=your-username
SNOWFLAKE_PASSWORD=your-password

# Choose one LLM provider based on your config.yaml:
ANTHROPIC_API_KEY=your-anthropic-api-key  # if using provider: anthropic
OPENAI_API_KEY=your-openai-api-key        # if using provider: openai
```
Snowflake account and user, and choose your LLM provider:

```yaml
snowflake:
  account: "job46356"            # Your Snowflake account
  user: "YOUR_USERNAME"
  password: "${SNOWFLAKE_PASSWORD}"

llm:
  provider: "anthropic"        
Then you don't need `SNOWFLAKE_PASSWORD` - a browser window will open for authentication.

### 4. Edit config.yaml

Update `snowflake.account_url` and choose your LLM provider:

```yaml
snowflake:
  account_url: "https://job46356.snowflakecomputing.com"

llm:
  provider: "anthropic"  # or "openai"
  model: "claude-3-5-sonnet-20241022"  # or "gpt-4o"
```

### 5. Run

```bash
# Auto mode (discovers schema from Snowflake at startup)
python main.py

# Static mode (uses instructions from config.yaml)
python main.py --mode static

# Custom config path
python main.py --config /path/to/config.yaml
```

## Usage Example

```
============================================================
  Snowflake Cortex Analyst Agent (LangChain)
  Type your question, or 'quit' to exit.
  Type 'reset' to clear conversation history.
============================================================

You: What are the top 5 products by revenue?

[SQL] SELECT p.product_name, SUM(oi.quantity * oi.unit_price) AS revenue
      FROM ECOMMERCE_DB.ECOMMERCE.ORDER_ITEMS oi
      JOIN ECOMMERCE_DB.ECOMMERCE.PRODUCTS p ON oi.product_id = p.product_id
      GROUP BY p.product_name ORDER BY revenue DESC LIMIT 5

Agent: Here are the top 5 products by revenue:
  1. Winter Jacket - Womens: $599.97
  2. Ceramic Cookware Set: $449.97
  ...

You: What about by quantity sold?

[SQL] SELECT p.product_name, SUM(oi.quantity) AS total_qty ...

Agent: By quantity sold, the top products are: ...

You: Hello!
Agent: Hello! How can I help you explore your e-commerce data today?

You: quit
Goodbye!
```

## Using a Different LLM

Change `llm.base_url` in `config.yaml` to point to any OpenAI-compatible API:

```yaml
# Ollama (local)
llm:
  base_url: "http://localhost:11434/v1"
  api_key: "ollama"
  model: "llama3.1"

# Azure OpenAI
llm:
  base_url: "https://my-resource.openai.azure.com/openai/deployments/gpt-4o"
  api_key: "${AZURE_OPENAI_KEY}"
  model: "gpt-4o"

# vLLM
llm:
  base_url: "http://localhost:8000/v1"
  api_key: "not-needed"
  model: "meta-llama/Llama-3.1-70B-Instruct"
```

## Snowflake IAM / RBAC

The PAT token carries the user's role. To create a dedicated service role:

```sql
CREATE ROLE cortex_agent_role;
GRANT DATABASE ROLE SNOWFLAKE.CORTEX_AGENT_USER TO ROLE cortex_agent_role;
GRANT USAGE ON DATABASE ECOMMERCE_DB TO ROLE cortex_agent_role;
GRANT USAGE ON SCHEMA ECOMMERCE_DB.ECOMMERCE TO ROLE cortex_agent_role;
GRANT SELECT ON ALL TABLES IN SCHEMA ECOMMERCE_DB.ECOMMERCE TO ROLE cortex_agent_role;
GRANT USAGE ON WAREHOUSE COMPUTE_WH TO ROLE cortex_agent_role;
GRANT ROLE cortex_agent_role TO USER my_service_user;
```

All these SQL statements can be executed remotely via the Snowflake SQL API.
