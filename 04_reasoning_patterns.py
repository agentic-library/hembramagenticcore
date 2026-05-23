"""
Tutorial 04 — Reasoning Patterns
===================================
hembramagenticcore ships with 3 built-in reasoning engines.
Switch between them by changing a single line in AgentBuilder.

Requirements:
    pip install "hembramagenticcore[openai]"
    export OPENAI_API_KEY="sk-..."
"""

import asyncio
import os
import hembramagenticcore as ag
from hembramagenticcore.llm.openai import OpenAILLM  # optional: see comment below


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


# To use OpenAI instead: llm = OpenAILLM(api_key=os.environ["OPENAI_API_KEY"], model="gpt-4o")
llm = make_vllm_llm()

TASK = "Explain the pros and cons of using microservices vs monolithic architecture."

_SYSTEM_PROMPT = """\
You are a knowledgeable software architect. Provide thorough, well-structured answers.
Do NOT truncate your response — always complete every section of your answer.
"""

# ── Pattern 1: ReAct ──────────────────────────────────────────────────────
# Think → Act (call tool or answer) → Observe → repeat
# Best for: tool-heavy tasks, web search, data retrieval
react_agent = (
    ag.AgentBuilder()
    .name("ReActAgent")
    .llm(llm)
    .system_prompt(_SYSTEM_PROMPT)
    .reasoning(ag.ReAct)
    .max_steps(8)
    .build()
)

# ── Pattern 2: Plan-Execute ───────────────────────────────────────────────
# First create a full plan, then execute each step in order
# Best for: multi-step tasks with known sub-problems
plan_agent = (
    ag.AgentBuilder()
    .name("PlanAgent")
    .llm(llm)
    .system_prompt(_SYSTEM_PROMPT)
    .reasoning(ag.PlanExecute)
    .max_steps(10)
    .build()
)

# ── Pattern 3: Reflection ─────────────────────────────────────────────────
# Generate answer → critique it → revise until good
# Best for: writing, analysis, quality-sensitive outputs
reflection_agent = (
    ag.AgentBuilder()
    .name("ReflectionAgent")
    .llm(llm)
    .system_prompt(_SYSTEM_PROMPT)
    .reasoning(ag.Reflection)
    .max_steps(6)
    .build()
)

async def main():
    for agent, label in [
        (react_agent,      "ReAct"),
        (plan_agent,       "Plan-Execute"),
        (reflection_agent, "Reflection"),
    ]:
        print(f"\n{'='*50}")
        print(f"Reasoning: {label}")
        print('='*50)
        result = await agent.run(TASK)
        print(result.output[:600], "...")
        print(f"Steps: {len(result.trace)} | Tokens: {result.total_tokens}")

asyncio.run(main())
