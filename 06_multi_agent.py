"""
Tutorial 06 — Multi-Agent Patterns
=====================================
Coordinate multiple agents to solve complex tasks together.

Patterns available:
  - OrchestratorAgent  : supervisor that delegates to workers
  - PipelineAgent      : chain agents sequentially (output → input)
  - ParallelFanOut     : run multiple agents in parallel, merge results
  - DebateCouncil      : agents debate to reach consensus
  - CriticAgent        : one agent critiques another's output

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

_SYSTEM_PROMPT = """\
You are a specialist agent. Complete your assigned role thoroughly and completely.
Do NOT give partial or truncated responses — always finish what you start.
"""

# ── Helper: build a named worker agent ────────────────────────────────────
def make_agent(name: str, description: str = ""):
    return (
        ag.AgentBuilder()
        .name(name)
        .description(description)
        .llm(llm)
        .system_prompt(_SYSTEM_PROMPT)
        .reasoning(ag.ReAct)
        .max_steps(5)
        .build()
    )

# ── Pattern 1: Pipeline ───────────────────────────────────────────────────
# researcher → writer → editor (output of each feeds into the next)
researcher = make_agent("Researcher", "Research facts about a topic")
writer     = make_agent("Writer",     "Write a draft based on research")
editor     = make_agent("Editor",     "Polish and improve the draft")

pipeline = (
    ag.PipelineAgent()
    .stages([researcher, writer, editor])
    .build()
)

# ── Pattern 2: Parallel Fan-Out ───────────────────────────────────────────
# All agents run the same task in parallel; results are merged
analyst1 = make_agent("TechAnalyst",    "Analyze technical aspects")
analyst2 = make_agent("BusinessAnalyst","Analyze business aspects")
analyst3 = make_agent("RiskAnalyst",    "Analyze risk aspects")

fanout = (
    ag.ParallelFanOut()
    .agents([analyst1, analyst2, analyst3])
    .build()
)

# ── Pattern 3: Debate Council ─────────────────────────────────────────────
# Agents debate a topic and a moderator picks the best answer
debater1 = make_agent("Optimist",  "Argue for the positive case")
debater2 = make_agent("Pessimist", "Argue for the negative case")
judge    = make_agent("Judge",     "Evaluate arguments and pick the best answer")

council = (
    ag.DebateCouncil()
    .proposer(debater1)
    .opposer(debater2)
    .judge(judge)
    .rounds(2)
    .build()
)

async def main():
    # Pipeline example
    print("=== Pipeline ===")
    r = await pipeline.run("Write a short blog post about AI agents")
    print(r.output[:400], "...")

    # Fan-out example
    print("\n=== Parallel Fan-Out ===")
    r = await fanout.run("Analyze launching an AI startup in 2026")
    print(r.output[:400], "...")

    # Debate example
    print("\n=== Debate Council ===")
    r = await council.run("Is Python the best language for AI development?")
    print(r.output[:400], "...")

asyncio.run(main())
