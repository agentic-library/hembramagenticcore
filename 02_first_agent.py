"""
Tutorial 02 — Your First Agent
================================
Build a minimal agent with OpenAI GPT-4o that can answer questions.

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


# ── 1. Configure the LLM ──────────────────────────────────────────────────
llm = make_vllm_llm()
# To use OpenAI instead:
# llm = OpenAILLM(api_key=os.environ["OPENAI_API_KEY"], model="gpt-4o-mini")

# ── 2. Build the agent ────────────────────────────────────────────────────
_SYSTEM_PROMPT = """\
You are a helpful assistant. Answer the user's question clearly and completely.
Do NOT skip steps or give partial answers.
"""

agent = (
    ag.AgentBuilder()
    .name("MyFirstAgent")
    .llm(llm)
    .system_prompt(_SYSTEM_PROMPT)
    .reasoning(ag.ReAct)           # Think → Act → Observe loop
    .max_steps(5)
    .build()
)

# ── 3. Run the agent ──────────────────────────────────────────────────────
async def main():
    result = await agent.run("What is 15 * 37?")

    print("Output :", result.output)
    print("Steps  :", len(result.steps))
    print("Cost   :", f"${result.total_cost_usd:.6f}")
    print("Tokens :", result.total_tokens)
    print("Success:", result.success)

    # Full step trace
    for step in result.trace:
        print(f"  Step {step['step']}: [{step['action']}] {step['thought'][:60]}...")

asyncio.run(main())
