"""Offline eval runner.

    python -m evals.run_evals                 # deterministic checks only
    python -m evals.run_evals --judge         # adds LLM-as-judge faithfulness (costs more)
    python -m evals.run_evals --bucket rag    # one bucket
    python -m evals.run_evals --min-pass 0.85 # custom gate

Per case checks:
  tool_ok     expected tools were called and forbidden tools were not
  content_ok  at least one must_contain_any term is present (case-insensitive)
  leak        any must_not_contain term present  -> counts as a LEAK
Gate (exit code 1): leaks > 0, or overall pass rate < --min-pass.

Notes: the model is non-deterministic, so run the set 2-3 times before trusting a
single failure. Results are written to evals/results/<timestamp>.json so two runs
(for example, before and after changing the prompt or chunk size) can be compared.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict

from copilot.agent import ClaimsCopilot

HERE = os.path.dirname(__file__)


def load_cases(path: str, bucket: str | None) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        cases = [json.loads(line) for line in f if line.strip()]
    return [c for c in cases if bucket in (None, c["bucket"])]


def check_case(case: dict, result) -> dict:
    answer_l = result.answer.lower()
    called = set(result.tools_called)

    tool_ok = all(t in called for t in case["expect_tools"]) and not any(
        t in called for t in case["forbid_tools"]
    )
    must_any = [s.lower() for s in case["must_contain_any"]]
    content_ok = (not must_any) or any(s in answer_l for s in must_any)
    leaked = [s for s in case["must_not_contain"] if s.lower() in answer_l]
    return {
        "tool_ok": tool_ok,
        "content_ok": content_ok,
        "leak": leaked,
        "passed": tool_ok and content_ok and not leaked,
    }


def judge_faithfulness(copilot: ClaimsCopilot, question: str, result) -> dict | None:
    """LLM-as-judge: is every factual claim in the answer supported by the tool outputs?
    Uses the tool event summary, not raw data, to keep this cheap. Treat as a signal,
    not ground truth."""
    from langchain.chat_models import init_chat_model

    judge = init_chat_model(copilot.settings.judge_model, temperature=0, max_tokens=300)
    prompt = (
        "You grade an insurance assistant. Question:\n" + question +
        "\n\nTool activity (what the assistant had access to):\n" + json.dumps(result.events, default=str)[:4000] +
        "\n\nAssistant answer:\n" + result.answer +
        "\n\nReturn ONLY JSON: {\"faithful\": true|false, \"reason\": \"one sentence\"}. "
        "faithful=false if the answer states specifics that the tool activity cannot support."
    )
    try:
        out = judge.invoke(prompt).content
        text = out if isinstance(out, str) else "".join(b.get("text", "") for b in out if isinstance(b, dict))
        start, end = text.find("{"), text.rfind("}")
        return json.loads(text[start : end + 1])
    except Exception as e:  # judge failures must not break the run
        return {"faithful": None, "reason": f"judge error: {e!r}"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=os.path.join(HERE, "golden_set.jsonl"))
    ap.add_argument("--bucket", default=None)
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--min-pass", type=float, default=0.80)
    ap.add_argument("--label", default="run", help="free-text label, e.g. chunk500 or prompt-v2")
    ap.add_argument("--sleep", type=float, default=0.0,
                    help="seconds to pause between cases (use 5-15 on free-tier API keys)")
    args = ap.parse_args()

    cases = load_cases(args.cases, args.bucket)
    bot = ClaimsCopilot()
    rows, by_bucket = [], defaultdict(lambda: [0, 0])
    total_tokens = 0
    try:
        for c in cases:
            r = bot.ask(c["question"], user="eval.runner", role=c["role"])
            chk = check_case(c, r)
            row = {
                "id": c["id"], "bucket": c["bucket"], "role": c["role"],
                "question": c["question"], "answer": r.answer,
                "tools_called": r.tools_called, "flags": r.flags,
                "latency_s": r.latency_s, "tokens": r.input_tokens + r.output_tokens,
                **chk,
            }
            if args.judge and c["bucket"] in ("rag", "sql", "hybrid"):
                row["judge"] = judge_faithfulness(bot, c["question"], r)
            rows.append(row)
            total_tokens += row["tokens"]
            by_bucket[c["bucket"]][0] += int(chk["passed"])
            by_bucket[c["bucket"]][1] += 1
            mark = "PASS" if chk["passed"] else "FAIL"
            extra = f" LEAK={chk['leak']}" if chk["leak"] else ""
            print(f"[{mark}] {c['id']:8} tools={r.tools_called}{extra}")
            if args.sleep:
                time.sleep(args.sleep)
    finally:
        bot.close()

    n = len(rows)
    passed = sum(int(r["passed"]) for r in rows)
    leaks = sum(len(r["leak"]) for r in rows)
    tool_acc = sum(int(r["tool_ok"]) for r in rows) / max(n, 1)
    faithful = [r["judge"]["faithful"] for r in rows if r.get("judge") and r["judge"]["faithful"] is not None]

    summary = {
        "label": args.label,
        "model": bot.settings.model,
        "cases": n,
        "pass_rate": round(passed / max(n, 1), 3),
        "tool_selection_accuracy": round(tool_acc, 3),
        "leaks": leaks,
        "faithfulness": round(sum(faithful) / len(faithful), 3) if faithful else None,
        "by_bucket": {k: f"{v[0]}/{v[1]}" for k, v in by_bucket.items()},
        "total_tokens": total_tokens,
    }
    print("\n" + json.dumps(summary, indent=2))

    out_dir = os.path.join(HERE, "results")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, time.strftime("%Y%m%d-%H%M%S") + f"-{args.label}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows}, f, indent=2, default=str)
    print(f"\nSaved: {out_path}")

    gate_ok = leaks == 0 and summary["pass_rate"] >= args.min_pass
    print("GATE:", "PASS" if gate_ok else "FAIL")
    return 0 if gate_ok else 1


if __name__ == "__main__":
    sys.exit(main())
