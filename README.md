# hembramagenticcore Tutorials

Step-by-step tutorials for learning to build AI agents with `hembramagenticcore`.

## Setup

```bash
pip install "hembramagenticcore[openai]"
export OPENAI_API_KEY="<your-openai-api-key>"
```

## Tutorials

| File | Topic |
|------|-------|
| [01_installation.py](01_installation.py) | Install and verify the library |
| [02_first_agent.py](02_first_agent.py) | Build your first agent |
| [03_custom_tools.py](03_custom_tools.py) | Create and register custom tools |
| [04_reasoning_patterns.py](04_reasoning_patterns.py) | ReAct vs Plan-Execute vs Reflection |
| [05_memory.py](05_memory.py) | Working memory, in-memory store, Qdrant, Postgres |
| [06_multi_agent.py](06_multi_agent.py) | Pipeline, Fan-Out, Debate, Critic patterns |
| [07_mcp_integration.py](07_mcp_integration.py) | Connect to MCP tool servers |
| [08_a2a_integration.py](08_a2a_integration.py) | Agent-to-Agent cross-framework communication |
| [09_observability_evals.py](09_observability_evals.py) | Events, cost tracking, eval suites |
| [10_llm_providers.py](10_llm_providers.py) | OpenAI, Anthropic, Ollama, vLLM — swap any provider |

## Run a Tutorial

```bash
python tutorials/02_first_agent.py
```

## Install Extras by Tutorial

```bash
# Tutorials 01–04 (base + OpenAI)
pip install "hembramagenticcore[openai]"

# Tutorial 05 with Qdrant
pip install "hembramagenticcore[qdrant]"

# Tutorial 07 (MCP)
pip install "hembramagenticcore[mcp,openai]"

# Tutorial 08 (A2A)
pip install "hembramagenticcore[a2a,openai]"

# Tutorial 10 — Anthropic
pip install "hembramagenticcore[anthropic]"

# Tutorial 10 — Ollama (local, free)
# 1. Install Ollama: https://ollama.com/download
# 2. Pull a model:   ollama pull llama3.1
# 3. Start server:   ollama serve
# No extra pip package needed beyond hembramagenticcore[openai]

# Tutorial 10 — vLLM (local, high-throughput, GPU recommended)
# 1. pip install vllm
# 2. vllm serve meta-llama/Llama-3.1-8B-Instruct --port 8000
# No extra hembramagenticcore package needed beyond hembramagenticcore[openai]

# Everything
pip install "hembramagenticcore[all]"
```
# hembramagenticcore
# hembramagenticcore
# hembramagenticcore
