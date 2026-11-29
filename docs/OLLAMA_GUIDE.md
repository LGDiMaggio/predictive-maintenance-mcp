# Using predictive-maintenance-mcp with Ollama

This guide explains how to use the Predictive Maintenance MCP Server with **[Ollama](https://ollama.com/)**, so that the server and the language model both run on your own computer. Offline operation of this setup has not been verified end to end.

> **Why Ollama?** All signal data stays on your machine. No API keys needed. Full privacy for sensitive industrial data.

---

## Prerequisites

- **Ollama** installed and running ([download](https://ollama.com/download))
- **predictive-maintenance-mcp** installed (see [INSTALL.md](../INSTALL.md))
- A model with tool-calling support (see below)

---

## Step 1: Install a Compatible Model

MCP requires **tool calling** (function calling) support. Not all Ollama models support this. The Ollama library lists the models that do under the **Tools** filter at [ollama.com/search?c=tools](https://ollama.com/search?c=tools). No model has been verified with this server, so this guide does not recommend one.

```bash
# Pull a model that the library lists under Tools
ollama pull <model>
```

Verify it's running:
```bash
ollama list
```

---

## Step 2: Connect via an MCP Client

Ollama itself does not natively speak the MCP protocol. You need an **MCP client** that can bridge Ollama's API with MCP servers. None of the options below has been verified end to end with this server.

### Option A: Open WebUI

[Open WebUI](https://github.com/open-webui/open-webui) supports Ollama backends. From version 0.6.31 it connects natively to MCP servers over streamable HTTP only, not stdio ([Open WebUI MCP documentation](https://docs.openwebui.com/features/extensibility/mcp)), so this server must run with its streamable HTTP transport.

1. Install Open WebUI:
   ```bash
   pip install open-webui
   open-webui serve
   ```

2. Start this server with the streamable HTTP transport, from the environment where it is installed:
   ```bash
   predictive-maintenance-mcp --transport streamable-http
   ```
   By default it listens on `http://127.0.0.1:8000/mcp`. The `--port` option changes the port.

3. As an administrator, add the server in Open WebUI:
   - Open the admin settings, go to **Integrations**, and under **External Tool Servers** choose **+ Add Connection**
   - Set **Type** to **MCP (Streamable HTTP)**
   - Enter `http://127.0.0.1:8000/mcp` as the URL, leave authentication set to **None**, and save

4. Select your Ollama model and start analyzing.

These steps assume Open WebUI runs on the same computer as the server and outside a container, as installed above. When the server is reached from a container or from another machine, it does not read signal files unless the operator opts in: see [Signal Files over a Network Connection](DEPLOYMENT.md#signal-files-over-a-network-connection).

### Option B: Claude Code (CLI) with Ollama Backend

If you use [Claude Code](https://docs.anthropic.com/en/docs/claude-code) with Ollama models through Ollama's Anthropic-compatible API ([Ollama's Claude Code guide](https://docs.ollama.com/integrations/claude-code)), configure the MCP server in your project's `.mcp.json`:

```json
{
  "mcpServers": {
    "predictive-maintenance": {
      "command": "/path/to/.venv/bin/python",
      "args": ["-m", "predictive_maintenance_mcp"]
    }
  }
}
```

### Option C: Custom Python Client

For programmatic access, use the MCP Python SDK directly with Ollama's OpenAI-compatible API:

```python
import asyncio
import json
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
import httpx

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen2.5:14b"

async def main():
    # Connect to MCP server
    server_params = StdioServerParameters(
        command="python",
        args=["-m", "predictive_maintenance_mcp"]
    )
    
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            
            # List available tools
            tools = await session.list_tools()
            
            # Convert MCP tools to Ollama format
            ollama_tools = []
            for tool in tools.tools:
                ollama_tools.append({
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.inputSchema
                    }
                })
            
            # Chat with Ollama
            messages = [
                {"role": "user", "content": "List available vibration signals"}
            ]
            
            response = httpx.post(OLLAMA_URL, json={
                "model": MODEL,
                "messages": messages,
                "tools": ollama_tools,
                "stream": False
            })
            
            result = response.json()
            
            # Handle tool calls from Ollama
            if result["message"].get("tool_calls"):
                for call in result["message"]["tool_calls"]:
                    tool_result = await session.call_tool(
                        call["function"]["name"],
                        arguments=call["function"]["arguments"]
                    )
                    print(f"Tool: {call['function']['name']}")
                    print(f"Result: {tool_result.content}")

asyncio.run(main())
```

---

## Step 3: Verify the Connection

Once connected, ask the model to list available signals:

```
List available vibration signals
```

Expected: The model calls `list_signals()` and returns a list of `.csv` files from `data/signals/`.

Then try a quick screening:

```
Analyze statistics for real_train/baseline_1.csv
```

---

## Performance Considerations

| Aspect | Recommendation |
|--------|---------------|
| **Model size** | Not measured with this server; see the limitations below |
| **RAM** | Model size × 1.2 + 4 GB for the MCP server and data |
| **GPU** | Strongly recommended for models ≥14B |
| **Quantization** | Q4_K_M is a good balance (default in Ollama) |
| **Context window** | As large as your hardware allows; the server's tool descriptions and instructions are long |

### Limitations with Local Models

- **Tool calling reliability**: Smaller models (<7B) may format tool calls incorrectly or hallucinate tool names.
- **Multi-step workflows**: Complex workflows like the `diagnose_bearing` prompt chain several tool calls. With a local model, consider running the tool calls one at a time.
- **Evidence-based inference**: Local models may not follow the evidence-based inference policy as strictly as Claude. Always verify diagnostic conclusions against the raw tool outputs.

---

## Troubleshooting

### Model doesn't call tools
- Ensure your model supports tool calling (`ollama show <model>` to check capabilities)
- Try a larger model (14B+)
- Some models need explicit prompting: "Use the `analyze_statistics` tool to..."

### Connection refused
- Verify Ollama is running: `ollama serve`
- Check the port: default is `http://localhost:11434`

### MCP server not starting
- Use absolute paths in the configuration
- Verify the venv: `.venv/Scripts/python.exe -c "import mcp; print('ok')"`
- Check [INSTALL.md](../INSTALL.md) troubleshooting section

### Out of memory
- Use a smaller model or increase swap
- Close other applications  
- Try a smaller or more heavily quantized variant of your model, if the library offers one

---

## Security Note

Running everything locally (Ollama + MCP server) means:
- **Signals and analysis results stay on your network**: ideal for proprietary industrial data
- **No API keys** — no cloud dependency
- **Local execution**: the server and the model run on your computer. Offline operation has not been verified end to end, and interactive HTML reports load their charting library from a public CDN when opened

See [SECURITY.md](../SECURITY.md) for the full privacy architecture.
