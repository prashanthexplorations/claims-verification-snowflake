# Governed Claims Copilot: LangChain + RAG (Proof of Concept)

A Python/LangChain agent on Snowflake that answers claims and policy questions with role-based access, guardrails, evaluation and audit logging.
Demo only. Use synthetic data.

## Features

| Layer | Implementation |
|---|---|
| LLM | Provider-agnostic via LangChain `init_chat_model` (Gemini or Claude) |
| Agent | `langchain.agents.create_agent` with role-scoped tools |
| RAG | Snowflake Cortex Search (`POLICY_SEARCH`), filtered by document sensitivity |
| Structured data | Parameterized tools over `CURATED` views. The model never writes SQL |
| Identity | One Snowflake connection per app role, so row access and masking policies apply |
| Governance | Tool allow-list, input validation, injection screening, PII redaction, hash-chained audit log |
| Evals | Golden set of 14 cases with a release gate |

## Setup

1. Run the Snowflake SQL scripts `01` to `06` and confirm `06_verify.sql` passes.
2. Using Python 3.10 or newer, create a virtual environment and install dependencies:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
   On macOS or Linux, activate with `source .venv/bin/activate`.
3. Copy `.env.example` to `.env`, then add **your own** API key and Snowflake settings:
   ```
   copy .env.example .env
   ```
   Set `COPILOT_MODEL` to `google_genai:gemini-3.5-flash-lite` or `anthropic:claude-sonnet-5-5`.

Key-pair authentication is recommended for Snowflake (see `.env.example`).

## Run

Web UI:
```
streamlit run app.py
```

Command line:
```
python -m copilot.cli --role east --debug "Why was claim C-10492 flagged, and does the policy cover a burst pipe?"
python -m copilot.cli --role analyst "Show flagged claims by region for the last 365 days"
```

## Test and evaluate

```
pytest -q
python -m evals.run_evals --label baseline
```
Offline tests need no keys. Add `--judge` for LLM faithfulness scoring, or `--sleep 10` if you hit free-tier rate limits.

## Demo scenarios

1. **East adjuster:** gets a cited answer combining claim data and policy wording.
2. **West adjuster:** cannot see the East claim.
3. **Analyst:** is not offered the claim status tool, and confidential documents are filtered out.
4. **Prompt injection:** a malicious document chunk is withheld and logged.
5. **Audit:** editing the log makes verification fail:
   ```
   python -c "from copilot.governance import AuditLog; print(AuditLog.verify('logs/audit.jsonl'))"
   ```

## Known limits

- Regex-based injection and PII screening is only a first layer of protection.
- The audit log is a local file.
- LLM results vary between runs, so run evals more than once.

## Roadmap

- MCP servers for data and knowledge tools
- Spring Boot service integration over REST
- Secrets manager, audit table in Snowflake and CI evaluation gate

## Layout

```
copilot/   config, Snowflake client, governance, tools, agent, CLI
evals/     golden set and eval runner
tests/     offline governance tests
app.py     Streamlit UI
```