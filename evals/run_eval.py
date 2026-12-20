"""Offline evaluation: intent routing accuracy and memory retrieval quality.

    python evals/run_eval.py            # prints a report, writes evals/results.json

Routing: every line of routing.jsonl names the expected tool (or null for "no tool") and,
optionally, exact arguments. Compound lines list several tools in order.
Memory: memory_set.json holds facts and questions; we report Hit@1 / Hit@3 / MRR.
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

from jarvis.brain.router import route
from jarvis.memory.store import MemoryStore

HERE = Path(__file__).parent


def routing_eval(path: Path) -> dict:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    tool_ok = args_total = args_ok = 0
    failures = []
    timings = []
    for row in rows:
        start = time.perf_counter()
        routes = route(row["text"])
        timings.append((time.perf_counter() - start) * 1e6)
        got = [r.tool for r in routes]
        expected = row.get("tools") or [row.get("tool")]
        hit = got == expected
        tool_ok += hit
        if hit and "args" in row:
            args_total += 1
            if routes[0].args == row["args"]:
                args_ok += 1
            else:
                failures.append(
                    {
                        "text": row["text"],
                        "problem": "args",
                        "got": routes[0].args,
                        "expected": row["args"],
                    }
                )
        elif not hit:
            failures.append(
                {"text": row["text"], "problem": "tool", "got": got, "expected": expected}
            )
    return {
        "cases": len(rows),
        "tool_accuracy": round(tool_ok / len(rows), 4),
        "arg_exact_match": round(args_ok / max(args_total, 1), 4),
        "arg_cases": args_total,
        "median_route_us": round(statistics.median(timings), 1),
        "failures": failures,
    }


def memory_eval(path: Path) -> dict:
    data = json.loads(path.read_text())
    store = MemoryStore(":memory:")
    ids = {}
    for key, text in data["facts"].items():
        fact, _ = store.remember(text)
        ids[key] = fact.id
    hit1 = hit3 = 0
    rr = []
    misses = []
    for q in data["questions"]:
        results = [f.id for f in store.recall(q["q"], k=5)]
        target = ids[q["fact"]]
        rank = results.index(target) + 1 if target in results else None
        hit1 += rank == 1
        hit3 += bool(rank and rank <= 3)
        rr.append(1 / rank if rank else 0.0)
        if rank != 1:
            misses.append({"q": q["q"], "expected": data["facts"][q["fact"]], "rank": rank})
    n = len(data["questions"])
    return {
        "facts": len(ids),
        "questions": n,
        "hit@1": round(hit1 / n, 4),
        "hit@3": round(hit3 / n, 4),
        "mrr": round(sum(rr) / n, 4),
        "misses": misses,
    }


SPLITS = {
    # dev: used while building the router/memory (failures were inspected and fixed)
    "dev": ("routing.jsonl", "memory_set.json"),
    # holdout: written before the fixes and never tuned on; this is the headline number
    "holdout": ("routing_holdout.jsonl", "memory_holdout.json"),
}


def main() -> int:
    report = {}
    for split, (routing_file, memory_file) in SPLITS.items():
        r, m = routing_eval(HERE / routing_file), memory_eval(HERE / memory_file)
        report[split] = {"routing": r, "memory": m}
        print(
            f"[{split}] Routing: {r['tool_accuracy']:.1%} tool accuracy on {r['cases']} "
            f"utterances, {r['arg_exact_match']:.1%} exact args on {r['arg_cases']}, "
            f"median {r['median_route_us']} µs/route"
        )
        for f in r["failures"]:
            print(f"    ✗ [{f['problem']}] {f['text']!r}: got {f['got']} expected {f['expected']}")
        print(
            f"[{split}] Memory:  Hit@1 {m['hit@1']:.1%}, Hit@3 {m['hit@3']:.1%}, "
            f"MRR {m['mrr']:.3f} ({m['questions']} questions over {m['facts']} facts)"
        )
        for miss in m["misses"]:
            print(f"    ✗ {miss['q']!r} -> rank {miss['rank']} ({miss['expected']})")
    (HERE / "results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
