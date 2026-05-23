"""
Tutorial 09 — Observability & Evals
=====================================
Track every agent step, measure cost, and run automated evaluations
to test agent quality.

Requirements:
    pip install "hembramagenticcore"
"""

import asyncio
import hembramagenticcore as ag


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
You are a helpful assistant. Answer questions accurately and completely.
Do NOT skip steps or give partial answers.
"""

# ── PART A: Observability via EventBus ────────────────────────────────────
# EventBus is per-instance. Create one, subscribe your observer,
# then pass it to AgentBuilder.with_event_bus().

def on_event(event: ag.AgentEvent):
    print(f"  [EVENT] {event.type.value:20s} | {event.data}")

bus = ag.EventBus()
bus.subscribe(on_event)

llm   = make_vllm_llm()
agent = (
    ag.AgentBuilder()
    .name("ObservableAgent")
    .llm(llm)
    .system_prompt(_SYSTEM_PROMPT)
    .reasoning(ag.ReAct)
    .max_steps(5)
    .with_event_bus(bus)
    .build()
)

# ── PART B: Evals ─────────────────────────────────────────────────────────
# EvalCase fields: id, prompt, expected_output
# EvalRunner takes scorers= (not agent/suite in constructor)
# Call: await runner.run(agent, suite) -> EvalReport
# EvalReport: .passed_count / .total / .pass_rate
# EvalResult: .case.id / .avg_score / .agent_output

suite = ag.EvalSuite(name="BasicSuite")
suite.add_many([
    ag.EvalCase(
        id="math_basic",
        prompt="What is 7 * 8?",
        expected_output="56",
    ),
    ag.EvalCase(
        id="capital_city",
        prompt="What is the capital of France?",
        expected_output="Paris",
    ),
    ag.EvalCase(
        id="python_check",
        prompt="In one word, is Python dynamically typed? Answer yes or no.",
        expected_output="yes",
    ),
])

# Each EvalCase uses the default ExactMatchScorer unless overridden on EvalRunner
runner = ag.EvalRunner(
    scorers=[ag.ContainsScorer()],  # ContainsScorer: passes if expected appears in output
    concurrency=1,                  # one at a time (shares the vLLM endpoint)
)


async def main():
    # ── Live events demo ──────────────────────────────────────────────────
    print("=== Live Events (12 * 12) ===")
    result = await agent.run("What is 12 * 12?")
    print(f"\nFinal output: {result.output}")
    print(f"Total cost:   ${result.total_cost_usd:.6f}")

    # ── Eval suite ────────────────────────────────────────────────────────
    print("\n=== Eval Suite ===")
    # Use a separate no-events agent for cleaner eval output
    eval_agent = (
        ag.AgentBuilder()
        .name("EvalAgent")
        .llm(make_vllm_llm())
        .system_prompt(_SYSTEM_PROMPT)
        .reasoning(ag.ReAct)
        .max_steps(3)
        .build()
    )
    report: ag.EvalReport = await runner.run(eval_agent, suite)
    print(f"Score: {report.passed_count}/{report.total} passed ({report.pass_rate:.0%})")
    for r in report.results:
        status = "PASS" if r.passed else "FAIL"
        print(f"  {status} [{r.case.id}] score={r.avg_score:.2f} — {r.agent_output[:80]}")


asyncio.run(main())
