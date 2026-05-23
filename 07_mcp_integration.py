"""
Tutorial 07 — MCP Integration (Model Context Protocol)
=========================================================
Requirements:
    pip install "hembramagenticcore[mcp]"

This tutorial:
  1. Serves sample tools from an in-process MCP JSON-RPC server (background thread)
  2. Auto-discovers tools via the MCP tools/list endpoint
  3. Creates thin @ag.tool wrappers (sync httpx.Client) that call the MCP server
     — avoiding event-loop binding issues with async clients
  4. Runs an agent that calls the tools through the MCP protocol over HTTP
"""

import asyncio
import json
import threading

import hembramagenticcore as ag

MCP_HOST = "127.0.0.1"
MCP_PORT = 8089
MCP_URL  = f"http://{MCP_HOST}:{MCP_PORT}/mcp"


def make_vllm_llm():
    from hembramagenticcore.llm.vllm import VllmLLM
    return VllmLLM(
        model="meta-llama/Llama-3.1-8B-Instruct",
        base_url="http://localhost:8000/v1",
        temperature=0.7,
        max_tokens=4096,
        api_key="vllm",
        timeout=120,
    )


_SYSTEM_PROMPT = """You are a helpful assistant with access to external tools via MCP.
Always call the appropriate tool to answer the user's request.
Do NOT guess or fabricate results -- use the tools provided.
"""

# ── 1. Tool implementations (server-side) ─────────────────────────────────

def _get_weather(city: str) -> dict:
    mock = {
        "Chennai":   {"temp_c": 34, "condition": "Sunny"},
        "Mumbai":    {"temp_c": 31, "condition": "Humid"},
        "Bangalore": {"temp_c": 25, "condition": "Cloudy"},
    }
    return mock.get(city, {"temp_c": 20, "condition": "Unknown"})


def _celsius_to_fahrenheit(celsius: float) -> float:
    return celsius * 9 / 5 + 32


def _echo(message: str) -> str:
    return f"[MCP echo] {message}"


_TOOLS = {
    "get_weather": {
        "fn": _get_weather,
        "description": "Get the current weather for a city",
        "inputSchema": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
    "celsius_to_fahrenheit": {
        "fn": _celsius_to_fahrenheit,
        "description": "Convert temperature from Celsius to Fahrenheit",
        "inputSchema": {
            "type": "object",
            "properties": {"celsius": {"type": "number"}},
            "required": ["celsius"],
        },
    },
    "echo": {
        "fn": _echo,
        "description": "Echo a message back",
        "inputSchema": {
            "type": "object",
            "properties": {"message": {"type": "string"}},
            "required": ["message"],
        },
    },
}

# ── 2. MCP server in a background THREAD (own event loop) ─────────────────

def _run_server_thread() -> None:
    import uvicorn
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse
    from fastapi.middleware.cors import CORSMiddleware

    app = FastAPI(title="Tutorial MCP Server")
    app.add_middleware(CORSMiddleware, allow_origins=["*"],
                       allow_methods=["*"], allow_headers=["*"])

    _HDR = {
        "MCP-Session-Id": "tutorial-session",
        "MCP-Protocol-Version": "2025-11-25",
        "Content-Type": "application/json",
    }

    def _ok(rid, result):
        return {"jsonrpc": "2.0", "id": rid, "result": result}

    def _err(rid, code, msg):
        return {"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": msg}}

    @app.post("/mcp")
    async def mcp_endpoint(request: Request):
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(_err(None, -32700, "Parse error"), headers=_HDR)
        rid    = body.get("id")
        method = body.get("method", "")
        params = body.get("params") or {}

        if method == "initialize":
            return JSONResponse(_ok(rid, {
                "protocolVersion": "2025-11-25",
                "serverInfo": {"name": "tutorial-mcp", "version": "1.0.0"},
                "capabilities": {"tools": {}},
            }), headers=_HDR)

        if method.startswith("notifications/"):
            return JSONResponse(_ok(rid, {}), headers=_HDR)

        if method == "tools/list":
            tools = [
                {"name": k, "description": v["description"],
                 "inputSchema": v["inputSchema"]}
                for k, v in _TOOLS.items()
            ]
            return JSONResponse(_ok(rid, {"tools": tools}), headers=_HDR)

        if method == "tools/call":
            name = params.get("name", "")
            args = params.get("arguments") or {}
            if name not in _TOOLS:
                return JSONResponse(_err(rid, -32601, f"Unknown tool: {name}"),
                                    headers=_HDR)
            try:
                out  = _TOOLS[name]["fn"](**args)
                text = json.dumps(out) if not isinstance(out, str) else out
                return JSONResponse(_ok(rid, {
                    "content": [{"type": "text", "text": text}], "isError": False,
                }), headers=_HDR)
            except Exception as exc:
                return JSONResponse(_ok(rid, {
                    "content": [{"type": "text", "text": str(exc)}], "isError": True,
                }), headers=_HDR)

        return JSONResponse(_err(rid, -32601, f"Method not found: {method}"),
                            headers=_HDR)

    @app.get("/mcp/health")
    async def health():
        return {"status": "ok"}

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    config = uvicorn.Config(app, host=MCP_HOST, port=MCP_PORT, log_level="warning")
    server = uvicorn.Server(config)
    loop.run_until_complete(server.serve())


# ── 3. Sync MCP caller (one httpx.Client per call — no event-loop binding) ─

def _sync_mcp_call(tool_name: str, arguments: dict):
    import httpx
    payload = {
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": tool_name, "arguments": arguments},
    }
    with httpx.Client(timeout=10) as client:
        r = client.post(MCP_URL, json=payload)
        r.raise_for_status()
        text = r.json()["result"]["content"][0]["text"]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


# ── 4. Discover tools and build @ag.tool wrappers ─────────────────────────

def discover_and_build_tools() -> list:
    """
    Fetch tool definitions from the MCP server (tools/list) and return
    a list of @ag.tool-decorated sync functions — one per discovered tool.
    """
    import httpx

    # Initialize session, then list tools
    init_payload = {
        "jsonrpc": "2.0", "id": 0, "method": "initialize",
        "params": {
            "protocolVersion": "2025-11-25",
            "capabilities": {},
            "clientInfo": {"name": "tutorial", "version": "1.0"},
        },
    }
    list_payload = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}

    with httpx.Client(timeout=10) as client:
        client.post(MCP_URL, json=init_payload)
        r = client.post(MCP_URL, json=list_payload)
        r.raise_for_status()
        tools_list = r.json()["result"]["tools"]

    print(f"Discovered {len(tools_list)} MCP tools:")
    for t in tools_list:
        print(f"  - {t['name']}: {t['description']}")

    native_tools = []
    for tool_def in tools_list:
        name        = tool_def["name"]
        description = tool_def["description"]
        # Pass the MCP inputSchema explicitly — _build_schema would produce
        # an empty schema for **kwargs wrappers, leaving the LLM without
        # parameter info and causing it to loop without calling tools correctly.
        input_schema = tool_def.get("inputSchema", {"type": "object", "properties": {}})

        # Closure captures 'name' per iteration via default argument
        def _make_wrapper(tool_name):
            def _wrapper(**kwargs):
                return _sync_mcp_call(tool_name, kwargs)
            _wrapper.__name__ = tool_name
            _wrapper.__doc__  = description
            return _wrapper

        wrapper    = _make_wrapper(name)
        registered = ag.tool(description=description, schema=input_schema)(wrapper)
        native_tools.append(registered)

    return native_tools


# ── 5. Agent ──────────────────────────────────────────────────────────────

async def run_agent() -> None:
    import httpx

    # Wait for server health
    for _ in range(40):
        try:
            async with httpx.AsyncClient() as c:
                r = await c.get(f"http://{MCP_HOST}:{MCP_PORT}/mcp/health", timeout=2)
                if r.status_code == 200:
                    break
        except Exception:
            pass
        await asyncio.sleep(0.25)

    mcp_tools = discover_and_build_tools()

    llm   = make_vllm_llm()
    agent = (
        ag.AgentBuilder()
        .name("MCPAgent")
        .llm(llm)
        .system_prompt(_SYSTEM_PROMPT)
        .reasoning(ag.ReAct)
        .tools(mcp_tools)
        .max_steps(10)
        .build()
    )

    result = await agent.run(
        "Do both of the following steps:\n"
        "1. Get the weather in Chennai.\n"
        "2. Convert that temperature (in Celsius) to Fahrenheit.\n"
        "Use the appropriate MCP tool for each step."
    )
    print("\nOutput:", result.output)
    for step in result.trace:
        tool = step.get("tool") or "---"
        print(f"  Step {step['step']}: tool={tool}")


# ── 6. Main ───────────────────────────────────────────────────────────────

def main():
    t = threading.Thread(target=_run_server_thread, daemon=True)
    t.start()
    asyncio.run(run_agent())


main()
