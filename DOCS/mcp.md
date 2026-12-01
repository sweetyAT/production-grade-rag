# MCP server

Back to the [README](../README.md).

`mcp_server/server.py` exposes the assistant as tools for MCP clients:

| Tool | What it does |
|---|---|
| `search_docs` | Passages with source file and relevance score via `POST /search` (no LLM call) |
| `ask_docs` | Full RAG answer via `POST /query`, including the steps taken |
| `api_status` | Readiness of the API via `GET /ready` |

The server is a thin HTTP client of the API, so it works with the local or the deployed backend.
Tested in VS Code Copilot Chat (Agent mode) with all three tools.

## Setup (VS Code or Claude Desktop)
Install the MCP SDK (`uv pip install -r mcp_server/requirements.txt`) and start the backend.

**VS Code (GitHub Copilot Chat):** the repository contains `.vscode/mcp.json`. Open the project in VS Code,
start the server from that file ("Start" above the server entry), then use Copilot Chat in **Agent** mode;
the tools `search_docs`, `ask_docs` and `api_status` appear in its tool list.

**Claude Desktop:** add the server to Claude Desktop's configuration (Settings → Developer → Edit Config, `claude_desktop_config.json`):
```json
{
  "mcpServers": {
    "enterprise-rag-docs": {
      "command": "C:\\path\\to\\project\\.venv\\Scripts\\python.exe",
      "args": ["C:\\path\\to\\project\\mcp_server\\server.py"],
      "env": {
        "RAG_API_URL": "http://127.0.0.1:8000",
        "RAG_API_KEY": ""
      }
    }
  }
}
```
Restart Claude Desktop; the tools then appear in the chat.
To use the deployed API instead, set `RAG_API_URL` to the Render URL and `RAG_API_KEY` to its key.
