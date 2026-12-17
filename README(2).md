# Local AI Claims Intelligence System

A locally operated health-insurance claims intelligence application that combines PostgreSQL, a Streamlit interface, local language-model processing, and a Model Context Protocol (MCP) server for controlled analytical database access.

The application is designed to help users explore claims data, identify patterns and anomalies, investigate claims, and generate evidence-oriented analytical outputs.

## Key capabilities

- Natural-language interaction with claims data.
- SQL generation and analytical query execution.
- Claims investigation and evidence-building workflows.
- County, facility, status, and other claims-data analysis.
- Anomaly-detection and analytical feature modules.
- A Streamlit user interface.
- MCP-mediated access to PostgreSQL for analytical/read queries.
- Local LLM integration through Ollama.

> **Architecture note:** Query complexity assessment, intent recognition, and query routing are handled locally by the application. The system does not require external API-integrated agents for complexity scoring. The exact implementation of each routing and scoring component is defined by the application code.

## Architecture

The intended analytical/read-query path is:

```text
Streamlit (app.py)
        |
        v
Agent and feature modules
(agent.py and supporting engines)
        |
        v
MCP client (mcp_client.py)
        |
        v
MCP server (mcp_server.py)
        |
        v
Database functions (tools.py)
        |
        v
PostgreSQL (claims_db)
```

The MCP server exposes controlled database operations, including schema discovery, SQL validation, query execution, and query explanation. Analytical modules receive a query executor and use the MCP client to request database reads.

### Separate claims-generation path

The claims generator is separate from the analytical read-query path. The `agentfor.py` module is used to generate and insert claims into PostgreSQL. Its direct database write behaviour is intentional and should not be confused with the MCP-mediated analytical query path.

### Local language model

The application can communicate with a local Ollama model through Ollama's OpenAI-compatible API endpoint. The OpenAI Python SDK is used as a client library for that local endpoint; its presence does **not** mean that the application must call OpenAI-hosted services.

Example local configuration:

- Ollama endpoint: `http://localhost:11434/v1`
- Model example: `qwen3.5:4b`

The model name and endpoint must match the local Ollama installation and the configuration read by the application.

## Technology stack

- **Python** — application and analytical logic
- **Streamlit** — user interface
- **PostgreSQL** — claims database
- **MCP** — controlled interface between analytical modules and database operations
- **Ollama** — local model serving
- **Qwen** — example local language model
- **Pandas and Plotly** — data handling and visualisation
- **SQLGlot** — SQL parsing and validation support
- **scikit-learn** — anomaly detection and machine-learning utilities
- **FastAPI and Uvicorn** — API components
- **SQLite** — local investigation/workflow persistence where used by the application
- **Redis** — optional caching or distributed storage when configured

## Important project files

| File | Purpose |
|---|---|
| `app.py` | Streamlit application entry point |
| `agent.py` | Main natural-language claims agent |
| `query_engine.py` | Query intent, interpretation, and SQL-generation logic |
| `mcp_client.py` | Connects application modules to the MCP server |
| `mcp_server.py` | Exposes controlled database tools through MCP |
| `tools.py` | Database functions used by the MCP server |
| `agentfor.py` | Claims generation and database insertion |
| `robust_anomaly.py` | Robust claims anomaly-analysis functions |
| `advanced_anomaly.py` | Advanced anomaly-analysis functionality |
| `anomaly_investigator.py` | Anomaly investigation support |
| `benchmark_engine.py` | Benchmark analysis |
| `claim_investigation_engine.py` | Claim investigation logic |
| `claim_case_engine.py` | Claim case construction |
| `claim_decision_engine.py` | Claim decision workflow |
| `claim_evidence_engine.py` | Evidence package construction |
| `investigation_workflow.py` | Investigation workflow orchestration |
| `investigation_repository.py` | Local investigation persistence |

The table describes the roles of key modules; individual modules and available features may evolve as the project changes.

## Requirements

- Linux, macOS, or Windows with the required services installed.
- Python version compatible with the dependencies in `requirements.txt`.
- PostgreSQL.
- Ollama, if using the local LLM functionality.
- The configured local model downloaded in Ollama.
- MCP Python package and its dependencies, installed through `requirements.txt`.

## Setup

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd <REPOSITORY_DIRECTORY>
```

Replace the placeholders with your repository URL and directory.

### 2. Create and activate a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

On Windows PowerShell:

```powershell
venv\Scripts\Activate.ps1
```

### 3. Install Python dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure PostgreSQL

Create or configure the PostgreSQL database used by the application (for example, `claims_db`), and ensure the database schema and required tables are available.

Set the database connection and other required application settings in your local `.env` file using the variable names expected by the project code. Do not commit `.env` or place database passwords, API keys, or other secrets in source control.

### 5. Configure Ollama (local LLM)

Install and start Ollama, then download the model configured for the application. For the example model:

```bash
ollama pull qwen3.5:4b
```

Ensure the Ollama service is running and that the application is configured to use the local OpenAI-compatible endpoint:

```text
http://localhost:11434/v1
```

No hosted OpenAI API key or paid external LLM service is required for the local Ollama setup. The `openai` Python package is retained because it can communicate with Ollama's compatible API.

### 6. Start the application

From the project directory, with the virtual environment active:

```bash
streamlit run app.py
```

## MCP and database access

For the analytical/read-query workflow:

1. The application interprets the user's request.
2. Local intent and complexity logic determines how the request is handled.
3. The agent prepares an analytical query.
4. The MCP client sends the request to the MCP server.
5. The MCP server validates the SQL and invokes its database functions.
6. Results are returned to the application for analysis and display.

The MCP server is the intended controlled boundary for analytical database reads. Database functions in `tools.py` may be used internally by the MCP server; this does not mean that application feature modules should bypass the MCP client.

Claims generation is a separate workflow and may write generated records directly to PostgreSQL through `agentfor.py`.

## Security and configuration

- Keep `.env` out of Git.
- Never commit database credentials, access tokens, or private data.
- Use a database account with only the permissions required by each component.
- Keep analytical SQL validation enabled.
- Restrict database access to trusted application components.
- Avoid exposing the PostgreSQL server or Ollama service publicly unless access is properly secured.
- Treat claims and health-insurance data as sensitive information.

## Troubleshooting

### MCP connection or tool errors

- Confirm that the virtual environment is active.
- Confirm that dependencies were installed from `requirements.txt`.
- Confirm that the MCP client and server files are present.
- Check the application logs for MCP startup and tool-execution errors.

### PostgreSQL connection errors

- Confirm that PostgreSQL is running.
- Check the database name, host, port, username, and password in the local configuration.
- Confirm that the required database and tables exist.
- Confirm that the database user has the necessary permissions.

### Local model errors

- Confirm that Ollama is running.
- Confirm that the configured model is downloaded (`ollama list`).
- Check that the application is using the correct local endpoint and model name.

### Missing Python modules

Activate the project virtual environment and run:

```bash
pip install -r requirements.txt
```

## Development notes

- Keep analytical database access routed through the MCP client and server.
- When adding a new analytical feature, pass the MCP query executor into functions that need database reads.
- Keep claims generation/write operations clearly separated from analytical read operations.
- Back up files before making broad changes and run syntax checks or focused tests after edits.
- Update this README when the actual architecture, configuration variables, or setup process changes.
