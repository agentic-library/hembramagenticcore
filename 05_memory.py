"""
Tutorial 05 — Memory System
=============================
Agents can remember things across turns using different memory backends.

Backends:
  - WorkingMemory   : in-process, lost when agent stops (default)
  - InMemoryStore   : simple key-value, persists within a session
  - QdrantMemory    : semantic/vector search (RAG)   — pip install hembramagenticcore[qdrant]
  - PostgresMemory  : episodic long-term memory      — pip install hembramagenticcore[postgres]

Requirements:
    pip install "hembramagenticcore[openai]"
    export OPENAI_API_KEY="sk-..."
"""

import asyncio
import os
import hembramagenticcore as ag
from hembramagenticcore.llm.openai import OpenAILLM  # optional: see comment below
from hembramagenticcore.memory.working import WorkingMemory
from hembramagenticcore.memory.inmemory import InMemoryBackend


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
You are a helpful assistant with memory.
When the user tells you something personal (like their name), acknowledge it clearly.
When asked to recall something, ALWAYS check the MEMORY CONTEXT section in this prompt
first and answer from it DIRECTLY.
If the MEMORY CONTEXT contains the answer, state it confidently — do NOT say you don't know.
Example: If memory says 'User said their name is Manoj', answer 'Your name is Manoj.'
"""

# ── Example 1: Working Memory (default, ephemeral) ────────────────────────
agent_working = (
    ag.AgentBuilder()
    .name("WorkingMemAgent")
    .llm(llm)
    .system_prompt(_SYSTEM_PROMPT)
    .reasoning(ag.ReAct)
    .max_steps(5)
    .build()
)

# ── Example 2: In-Memory Store (persists within session) ──────────────────
store = InMemoryBackend()

agent_store = (
    ag.AgentBuilder()
    .name("StoreMemAgent")
    .llm(llm)
    .system_prompt(_SYSTEM_PROMPT)
    .reasoning(ag.ReAct)
    .memory(store)
    .max_steps(5)
    .build()
)

# ── Example 3: Qdrant (semantic/vector search) ────────────────────────────
# Uncomment if you have Qdrant running locally (docker run -p 6333:6333 qdrant/qdrant)
#
# from hembramagenticcore.memory.qdrant import QdrantMemory
# from hembramagenticcore.llm.openai import OpenAIEmbedder
#
# qdrant_mem = QdrantMemory(
#     url="http://localhost:6333",
#     collection="agent_memory",
#     embedder=OpenAIEmbedder(api_key=os.environ["OPENAI_API_KEY"]),
# )
# agent_qdrant = (
#     ag.AgentBuilder()
#     .name("QdrantAgent")
#     .llm(llm)
#     .reasoning(ag.ReAct)
#     .memory(qdrant_mem)
#     .build()
# )

async def main():
    # Run agent with working memory
    print("--- Working Memory ---")
    r1 = await agent_working.run("My name is Manoj. Remember that.")
    print(r1.output)

    r2 = await agent_working.run("What is my name? (Check your memory context for anything I told you earlier.)")
    print(r2.output)   # expected: does NOT remember — working memory is per-run (each run is isolated)

    # Run agent with persistent in-memory store
    print("\n--- In-Memory Store ---")
    r3 = await agent_store.run("My name is Manoj. Remember that.")
    print(r3.output)

    # ── Verify memory is saved BEFORE the recall call ────────────────────
    # This proves the framework saved the episode correctly.
    print("\n[Framework check] Episodes in memory before recall:")
    eps_before = await store.get_recent_episodes("StoreMemAgent", limit=5)
    for ep in eps_before:
        print(f"  STORED: {ep.content}")
    # If the episode appears above, the memory backend is working correctly.
    # Whether the LLM recalls it depends on model quality — GPT-4o is reliable;
    # smaller vLLM models may still say "I don't know" despite the context.

    r4 = await agent_store.run("In a previous message I told you my name. Look it up in your memory context and tell me what my name is.")
    print(r4.output)

    # ── Final verification ────────────────────────────────────────────────
    print("\n--- Memory Backend Contents (after all runs) ---")
    episodes = await store.get_recent_episodes("StoreMemAgent", limit=5)
    print(f"Episodes stored: {len(episodes)}")
    for ep in episodes:
        print(f"  {ep.content}")

asyncio.run(main())
