"""
Tutorial 01 — Installation & Setup
===================================
Learn how to install hembramagenticcore and verify it works.

Install commands:
    pip install hembramagenticcore                        # base (no LLM)
    pip install "hembramagenticcore[openai]"              # + OpenAI
    pip install "hembramagenticcore[anthropic]"           # + Anthropic
    pip install "hembramagenticcore[mcp]"                 # + MCP integration
    pip install "hembramagenticcore[a2a]"                 # + A2A integration
    pip install "hembramagenticcore[all]"                 # everything

Local LLM providers (no extra pip install needed beyond [openai]):
    Ollama — https://ollama.com/download  → ollama pull llama3.1 → ollama serve
    vLLM   — pip install vllm            → vllm serve meta-llama/Llama-3.1-8B-Instruct
"""

import hembramagenticcore as ag

# ── Verify installation ────────────────────────────────────────────────────
print("hembramagenticcore imported successfully!")

# Check available reasoning engines
print("Reasoning engines:", ag.ReAct, ag.PlanExecute, ag.Reflection)

# Check LLM constants
llm_constants = {k: v for k, v in vars(ag.LLM).items() if not k.startswith("_")}
print("LLM options:", llm_constants)

# Check tool registry is empty to start
print("Registered tools:", ag.tool_registry.names())
print("Registered agents:", ag.agent_registry.names())
