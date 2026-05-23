"""
Tutorial 08 — A2A Integration (Agent-to-Agent Protocol)
=========================================================
A2A lets agents from different frameworks communicate over HTTP using a
shared JSON protocol (Google / Linux Foundation Agent2Agent spec v1.0).

Requirements:
    pip install "hembramagenticcore[a2a]"

This tutorial:
  - Runs a MathWorker agent as an A2A HTTP server (background thread)
  - An Orchestrator calls it via an @ag.tool wrapper that speaks the
    A2A protocol over plain HTTP (fresh httpx.Client each call, no
    event-loop binding issues)
"""

import asyncio
import json
import time
import threading
import uuid

import hembramagenticcore as ag
from hembramagenticcore.a2a import A2AServer, A2AAgentCard, A2ASkill

A2A_HOST = "127.0.0.1"
A2A_PORT = 9001
A2A_BASE  = f"http://{A2A_HOST}:{A2A_PORT}"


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


_SYSTEM_PROMPT = """\
You are a helpful assistant. Complete every task fully and accurately.
Do NOT skip steps or give partial answers.
When you have received a tool result that answers the user's question,
you MUST immediately give your FINAL answer — do NOT call the tool again.
"""

# ── 1. A2A server in a background thread (isolated event loop) ────────────
# Running in a daemon thread with asyncio.new_event_loop() keeps the server's
# httpx clients and asyncio primitives isolated from the orchestrator's loop.

def _run_a2a_server_thread() -> None:
    import uvicorn
    from fastapi import FastAPI

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    llm    = make_vllm_llm()
    worker = (
        ag.AgentBuilder()
        .name("MathWorker")
        .description("Solves math problems step by step")
        .llm(llm)
        .system_prompt(_SYSTEM_PROMPT)
        .reasoning(ag.ReAct)
        .max_steps(5)
        .build()
    )

    card = A2AAgentCard(
        name="MathWorker",
        description="Solves math problems via the A2A protocol",
        skills=[A2ASkill(id="math", name="Math Solver",
                         description="Arithmetic, algebra, factorial")],
    )
    a2a    = A2AServer(agent=worker, agent_card=card)
    app    = FastAPI(title="MathWorker A2A Server")
    a2a.mount(app, base_url=A2A_BASE)

    config = uvicorn.Config(app, host=A2A_HOST, port=A2A_PORT, log_level="warning")
    srv    = uvicorn.Server(config)
    loop.run_until_complete(srv.serve())


# ── 2. Sync A2A client helper ─────────────────────────────────────────────
# A2AClient reuses an httpx.AsyncClient bound to one event loop — it fails
# when called from asyncio.run() (which creates a new loop each time).
# Using a fresh httpx.Client (sync) per call avoids this entirely and lets
# us control Content-Type as application/json, which Starlette parses cleanly.

def _a2a_send(text: str, base_url: str = f"{A2A_BASE}/a2a", timeout: int = 120) -> str:
    """
    Send a message to an A2A agent over HTTP and wait for the result.
    Returns the first text artifact, or the agent's status message.
    """
    import httpx

    headers = {"Content-Type": "application/json"}

    # ── Send message ──────────────────────────────────────────────────────
    payload = {
        "message": {
            "role": "ROLE_USER",
            "parts": [{"text": text}],
            "messageId": str(uuid.uuid4()),
        },
        "configuration": {"returnImmediately": True},
    }
    with httpx.Client(timeout=10) as c:
        r = c.post(f"{base_url}/message:send", json=payload, headers=headers)
        r.raise_for_status()
        data    = r.json()
        task_id = data.get("task", data)["id"]

    # ── Poll until terminal ───────────────────────────────────────────────
    deadline = time.time() + timeout
    task: dict = {}
    while time.time() < deadline:
        with httpx.Client(timeout=10) as c:
            r = c.get(f"{base_url}/tasks/{task_id}", headers=headers)
            r.raise_for_status()
            task = r.json().get("task", r.json())
        state = task.get("status", {}).get("state", "")
        if state in ("TASK_STATE_COMPLETED", "TASK_STATE_FAILED", "TASK_STATE_CANCELED"):
            break
        time.sleep(1)

    # ── Extract text ──────────────────────────────────────────────────────
    for artifact in task.get("artifacts", []):
        for part in artifact.get("parts", []):
            if "text" in part:
                return part["text"]
    # Fallback: status message
    status_msg = task.get("status", {}).get("message") or {}
    for part in status_msg.get("parts", []):
        if "text" in part:
            return part["text"]
    return json.dumps(task)


# ── 3. Thin @ag.tool wrapper for the remote A2A agent ─────────────────────

@ag.tool(
    description="A remote agent that solves math problems step by step",
    schema={
        "type": "object",
        "properties": {"task": {"type": "string",
                                "description": "The math problem to solve"}},
        "required": ["task"],
    },
)
def math_worker(task: str) -> str:
    """Delegate a math task to the remote A2A MathWorker agent."""
    return _a2a_send(task)


# ── 4. Orchestrator agent ─────────────────────────────────────────────────

async def run_orchestrator() -> None:
    import httpx

    # Wait for the A2A server's agent-card endpoint to respond
    card_url = f"{A2A_BASE}/.well-known/agent-card.json"
    for _ in range(40):
        try:
            async with httpx.AsyncClient() as c:
                r = await c.get(card_url, timeout=2)
                if r.status_code == 200:
                    card = r.json()
                    print(f"A2A server ready — agent: {card.get('name')}")
                    print(f"  Description: {card.get('description')}")
                    print(f"  Skills: {[s.get('name') for s in card.get('skills', [])]}")
                    break
        except Exception:
            pass
        await asyncio.sleep(0.25)

    llm          = make_vllm_llm()
    orchestrator = (
        ag.AgentBuilder()
        .name("Orchestrator")
        .llm(llm)
        .system_prompt(_SYSTEM_PROMPT)
        .reasoning(ag.ReAct)
        .tools([math_worker])
        .max_steps(8)
        .build()
    )

    result = await orchestrator.run(
        "Use the math_worker tool to compute the factorial of 7. "
        "Show the final numeric answer."
    )
    print("\nOrchestrator result:", result.output)
    for step in result.trace:
        tool = step.get("tool") or "---"
        print(f"  Step {step['step']}: tool={tool}")


# ── 5. Main ───────────────────────────────────────────────────────────────

def main():
    t = threading.Thread(target=_run_a2a_server_thread, daemon=True)
    t.start()
    asyncio.run(run_orchestrator())


main()
