"""
Tutorial 03 — Building Custom Tools
======================================
Tools are functions the agent can call. Use the @ag.tool decorator to
register any Python function as a tool with automatic schema generation.

Requirements:
    pip install "hembramagenticcore[openai]"
    export OPENAI_API_KEY="sk-..."
"""

import asyncio
import os
import hembramagenticcore as ag


def make_vllm_llm():
    from hembramagenticcore.llm.vllm import VllmLLM

    return VllmLLM(
        model="meta-llama/Llama-3.1-8B-Instruct",  # must match vllm serve arg
        base_url="http://localhost:8000/v1",         # change host if remote GPU
        temperature=0.7,
        max_tokens=4096,
        api_key="vllm",                              # set if --api-key was used
        timeout=120,                                 # vLLM can be slow on first call
    )

# ── 1. Define tools with @ag.tool ─────────────────────────────────────────

@ag.tool(description="Add two numbers together")
def add(a: float, b: float) -> float:
    return a + b


@ag.tool(description="Multiply two numbers together")
def multiply(a: float, b: float) -> float:
    return a * b


@ag.tool(description="Get the current weather for a city (mock)")
def get_weather(city: str) -> dict:
    # In real usage, call a weather API here
    mock_data = {
        "Chennai":   {"temp_c": 34, "condition": "Sunny"},
        "Mumbai":    {"temp_c": 31, "condition": "Humid"},
        "Bangalore": {"temp_c": 25, "condition": "Cloudy"},
    }
    return mock_data.get(city, {"temp_c": 20, "condition": "Unknown"})


@ag.tool(description="Search a knowledge base for information about a topic")
def search_kb(query: str, max_results: int = 3) -> list[str]:
    # Mock knowledge base
    kb = {
        "python": ["Python is a high-level programming language.",
                   "Python was created by Guido van Rossum in 1991."],
        "agent":  ["An AI agent perceives its environment and takes actions.",
                   "Agents can use tools to interact with external systems."],
    }
    results = []
    for key, docs in kb.items():
        if key in query.lower():
            results.extend(docs[:max_results])
    return results or ["No results found."]


# ── 2. Build agent with tools ─────────────────────────────────────────────
# vLLM (and smaller models in general) need an explicit system prompt to
# reliably call every required tool.  GPT-4o handles ambiguity gracefully;
# smaller models need the steps spelled out.
_SYSTEM_PROMPT = """\
You are a helpful assistant with access to tools.
Always call EVERY tool that is needed to answer the user's request.
Do NOT skip any step, even if you think you already know the answer.
Use tools in a logical order and only emit a final answer once all
requested operations have been completed.
"""

agent = (
    ag.AgentBuilder()
    .name("ToolAgent")
    .llm(make_vllm_llm())
    .system_prompt(_SYSTEM_PROMPT)
    .reasoning(ag.ReAct)
    .tools([add, multiply, get_weather, search_kb])
    .max_steps(10)
    .build()
)

# ── 3. Run ────────────────────────────────────────────────────────────────
async def main():
    result = await agent.run(
        "Do all three of the following steps:\n"
        "1. Get the weather in Chennai.\n"
        "2. Add 15 and 37, then multiply the result by 2.\n"
        "3. Search the knowledge base for 'agent'.\n"
        "Use the appropriate tool for each step."
    )
    print("Output:", result.output)
    for step in result.trace:
        tool = step.get("tool") or "—"
        print(f"  Step {step['step']}: tool={tool}")

asyncio.run(main())


