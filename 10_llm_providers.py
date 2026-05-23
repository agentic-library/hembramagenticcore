"""
Tutorial 10 — LLM Providers
==============================
hembramagenticcore supports multiple LLM backends out of the box.
This tutorial shows how to configure and swap between them:

    Provider     | Class          | Requires
    -------------|----------------|--------------------------------------
    OpenAI       | OpenAILLM      | pip install hembramagenticcore[openai]
    Anthropic    | AnthropicLLM   | pip install hembramagenticcore[anthropic]
    Ollama       | OllamaLLM      | ollama running locally (free)
    vLLM         | VllmLLM        | vllm server running (GPU recommended)

All providers share the same BaseLLM interface — you can swap any one for
another without changing any other agent code.

────────────────────────────────────────────────────────────────────────────
QUICK START — pick ONE section below and run it
────────────────────────────────────────────────────────────────────────────
"""

import asyncio
import os

import hembramagenticcore as ag


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — OpenAI  (cloud)
# ══════════════════════════════════════════════════════════════════════════════
# Install: pip install "hembramagenticcore[openai]"
# Set env:  export OPENAI_API_KEY="sk-..."
#
# Available models:
#   gpt-4o            — best quality
#   gpt-4o-mini       — fast & cheap
#   gpt-4-turbo       — large context
#   o1-preview        — advanced reasoning (no tool calls)
# ─────────────────────────────────────────────────────────────────────────────
def make_openai_llm():
    from hembramagenticcore.llm.openai import OpenAILLM

    return OpenAILLM(
        model="gpt-4o-mini",                     # swap model here
        api_key=os.environ.get("OPENAI_API_KEY", "sk-..."),
        temperature=0.7,
        max_tokens=4096,
    )


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — Anthropic Claude  (cloud)
# ══════════════════════════════════════════════════════════════════════════════
# Install: pip install "hembramagenticcore[anthropic]"
# Set env:  export ANTHROPIC_API_KEY="sk-ant-..."
#
# Available models:
#   claude-3-5-sonnet-20241022   — best all-round (default)
#   claude-3-opus-20240229       — most capable, slower
#   claude-3-haiku-20240307      — fastest, cheapest
# ─────────────────────────────────────────────────────────────────────────────
def make_anthropic_llm():
    from hembramagenticcore.llm.anthropic import AnthropicLLM

    return AnthropicLLM(
        model="claude-3-5-sonnet-20241022",
        api_key=os.environ.get("ANTHROPIC_API_KEY", "sk-ant-..."),
        temperature=0.7,
        max_tokens=4096,
    )


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — Ollama  (local, free, no GPU required for small models)
# ══════════════════════════════════════════════════════════════════════════════
# Install Ollama: https://ollama.com/download
# Pull a model:   ollama pull llama3.1
# Start server:   ollama serve          (runs on http://localhost:11434)
#
# No extra pip packages needed beyond hembramagenticcore[openai]
#
# Tool-calling capable models:
#   llama3.1, llama3.2, llama3.3
#   mistral-nemo, mistral-small
#   qwen2.5, qwen2.5-coder
#   phi4, gemma3
# ─────────────────────────────────────────────────────────────────────────────
def make_ollama_llm():
    from hembramagenticcore.llm.ollama import OllamaLLM

    return OllamaLLM(
        model="llama3.1",                        # must be pulled first
        base_url="http://localhost:11434/v1",    # change host if remote
        temperature=0.7,
        max_tokens=4096,
    )


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — vLLM  (local, high-throughput, GPU recommended)
# ══════════════════════════════════════════════════════════════════════════════
# Install vLLM:   pip install vllm
# Start server:   vllm serve meta-llama/Llama-3.1-8B-Instruct --port 8000
#                 vllm serve Qwen/Qwen2.5-7B-Instruct --port 8000
#
# No extra pip packages needed beyond hembramagenticcore[openai]
# vLLM exposes an OpenAI-compatible API at http://localhost:8000/v1
#
# Commonly used models (HuggingFace IDs):
#   meta-llama/Llama-3.1-8B-Instruct       — general purpose, 8B params
#   meta-llama/Llama-3.1-70B-Instruct      — higher quality, needs ~40GB VRAM
#   meta-llama/Llama-3.3-70B-Instruct      — latest Llama 3.3
#   mistralai/Mistral-7B-Instruct-v0.3     — fast, good at instructions
#   Qwen/Qwen2.5-7B-Instruct               — excellent coding + tool use
#   Qwen/Qwen2.5-Coder-32B-Instruct        — best open-source coding model
#   microsoft/Phi-4                         — very capable small model
#
# With API key protection:
#   vllm serve meta-llama/Llama-3.1-8B-Instruct --api-key mysecret
#   VllmLLM(model="...", api_key="mysecret")
# ─────────────────────────────────────────────────────────────────────────────
def make_vllm_llm():
    from hembramagenticcore.llm.vllm import VllmLLM

    return VllmLLM(
        model="meta-llama/Llama-3.1-8B-Instruct",          # must match vllm serve arg
        base_url="http://localhost:8000/v1",
        temperature=0.7,
        max_tokens=4096,
        api_key="vllm",                              # set if --api-key was used
        timeout=120,                                 # vLLM can be slow on first call
    )


# ══════════════════════════════════════════════════════════════════════════════
# BUILD & RUN — works identically with any provider above
# ══════════════════════════════════════════════════════════════════════════════

# ── Define a simple tool ───────────────────────────────────────────────────
@ag.tool(description="Multiply two numbers together")
def multiply(a: float, b: float) -> float:
    return a * b


async def run_with_provider(provider_name: str, llm):
    """Build an agent with the given LLM and run a test prompt."""

    agent = (
        ag.AgentBuilder()
        .name(f"Agent-{provider_name}")
        .llm(llm)
        .reasoning(ag.ReAct)
        .tools([multiply])
        .max_steps(5)
        .build()
    )

    print(f"\n{'='*60}")
    print(f"Provider : {provider_name}")
    print(f"Model    : {llm.model_name}")
    print(f"{'='*60}")

    result = await agent.run("What is 123 multiplied by 456?")

    print(f"Output   : {result.output}")
    print(f"Steps    : {len(result.steps)}")
    print(f"Tokens   : {result.total_tokens}")
    print(f"Cost USD : ${result.total_cost_usd:.6f}")
    print(f"Success  : {result.success}")


async def main():
    # ── Choose which provider to use ──────────────────────────────────────
    # Uncomment ONE of the following:

    # provider, llm = "OpenAI",    make_openai_llm()
    # provider, llm = "Anthropic", make_anthropic_llm()
    # provider, llm = "Ollama",    make_ollama_llm()
    provider, llm = "vLLM",      make_vllm_llm()

    await run_with_provider(provider, llm)


# ══════════════════════════════════════════════════════════════════════════════
# PROVIDER COMPARISON REFERENCE
# ══════════════════════════════════════════════════════════════════════════════
#
#  Provider   | Cost        | Privacy | Speed  | Tool calling | Requires
#  -----------|-------------|---------|--------|--------------|------------------
#  OpenAI     | Pay-per-use | Cloud   | Fast   | ✓ All models | API key
#  Anthropic  | Pay-per-use | Cloud   | Fast   | ✓ All models | API key
#  Ollama     | Free        | Local   | Medium | ✓ Many models| ollama installed
#  vLLM       | Free        | Local   | Fast   | ✓ Many models| GPU + vllm pkg
#
# ══════════════════════════════════════════════════════════════════════════════
# SWAPPING PROVIDERS — it's just one line change
# ══════════════════════════════════════════════════════════════════════════════
#
#   # Before (OpenAI)
#   llm = OpenAILLM(model="gpt-4o")
#
#   # After (vLLM with Llama — zero other code changes)
#   llm = VllmLLM(model="meta-llama/Llama-3.1-8B-Instruct")
#
#   # After (Ollama — zero other code changes)
#   llm = OllamaLLM(model="llama3.1")
#
#   Everything else — AgentBuilder, tools, memory, reasoning — stays the same.
# ══════════════════════════════════════════════════════════════════════════════


if __name__ == "__main__":
    asyncio.run(main())
