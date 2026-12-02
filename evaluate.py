"""Offline evaluation and release gates for QA prediction files."""

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import mean


def tokens(text):
    return re.findall(r"\w+", text.casefold())


def overlap(left, right):
    return sum((Counter(left) & Counter(right)).values())


def answer_scores(answer, reference):
    predicted, expected = tokens(answer), tokens(reference)
    denominator = len(predicted) + len(expected)
    return float(predicted == expected), (
        2 * overlap(predicted, expected) / denominator if denominator else 0.0
    )


def read_rows(path):
    rows = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("expected an object")
            key = row.get("id")
            if not isinstance(key, str) or not key.strip() or key in rows:
                raise ValueError("missing or duplicate ID")
            rows[key] = row
        except ValueError as exc:
            raise ValueError(f"{path}:{line_number}: {exc}") from exc
    if not rows:
        raise ValueError(f"{path}: no rows")
    return rows


def nonnegative(value, field):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{field} must be a finite nonnegative number")
    return value


def score_case(case, prediction):
    question = case["question"]
    references = case["answers"]
    sources = case["sources"]
    answer = prediction["answer"]
    citations = prediction["citations"]
    if (
        not isinstance(question, str)
        or not tokens(question)
        or not isinstance(references, list)
        or not references
        or any(not isinstance(ref, str) or not tokens(ref) for ref in references)
        or not isinstance(sources, dict)
        or any(not isinstance(v, str) for v in sources.values())
        or not isinstance(answer, str)
        or not isinstance(citations, list)
        or any(not isinstance(c, str) for c in citations)
        or len(citations) != len(set(citations))
    ):
        raise ValueError("invalid case or prediction fields")
    answer_tokens = tokens(answer)
    cited_tokens = [tokens(sources[c]) for c in citations if c in sources]
    grounded = set(word for source in cited_tokens for word in source)
    relevant = len(set(tokens(question)) & set(answer_tokens)) / len(set(tokens(question)))
    scores = [answer_scores(answer, ref) for ref in references]
    return {
        "exact_match": max(exact for exact, _ in scores),
        "answer_f1": max(f1 for _, f1 in scores),
        "question_term_overlap": relevant,
        "cited_token_coverage": (
            sum(word in grounded for word in answer_tokens) / len(answer_tokens)
            if answer_tokens
            else 0.0
        ),
        "citation_support": (
            sum(bool(set(answer_tokens) & set(tokens(sources.get(c, "")))) for c in citations)
            / len(citations)
            if citations
            else 0.0
        ),
        "latency_ms": nonnegative(prediction["latency_ms"], "latency_ms"),
        "cost_usd": nonnegative(prediction["cost_usd"], "cost_usd"),
    }


def evaluate(cases, predictions):
    missing = sorted(cases.keys() - predictions.keys())
    extra = sorted(predictions.keys() - cases.keys())
    if missing or extra:
        raise ValueError(
            f"prediction IDs must match cases; missing={missing[:10]}, extra={extra[:10]}"
        )
    details = {}
    for key, case in cases.items():
        try:
            details[key] = score_case(case, predictions[key])
        except (KeyError, ValueError) as exc:
            raise ValueError(f"case {key}: {exc}") from exc
    rows = list(details.values())
    metrics = {name: mean(row[name] for row in rows) for name in rows[0]}
    latencies = sorted(row["latency_ms"] for row in rows)
    metrics["p95_latency_ms"] = latencies[math.ceil(0.95 * len(latencies)) - 1]
    metrics["total_cost_usd"] = math.fsum(row["cost_usd"] for row in rows)
    return {"metrics": metrics, "cases": details}


def compare(baseline, candidate, policy):
    rules = ("minimum", "maximum", "maximum_drop")
    if (
        not isinstance(policy, dict)
        or not policy
        or set(policy) - set(rules)
        or any(not isinstance(limits, dict) for limits in policy.values())
        or not any(policy.values())
    ):
        raise ValueError("policy requires at least one supported threshold")
    failures = []
    for rule in rules:
        for metric, limit in policy.get(rule, {}).items():
            nonnegative(limit, f"{rule}.{metric}")
            value = candidate["metrics"][metric]
            observed = baseline["metrics"][metric] - value if rule == "maximum_drop" else value
            if observed < limit if rule == "minimum" else observed > limit:
                failures.append(
                    {"rule": rule, "metric": metric, "observed": observed, "limit": limit}
                )
    regressions = [
        {"id": key, "answer_f1_delta": scores["answer_f1"] - baseline["cases"][key]["answer_f1"]}
        for key, scores in candidate["cases"].items()
        if scores["answer_f1"] < baseline["cases"][key]["answer_f1"]
    ]
    return {
        "passed": not failures,
        "failures": failures,
        "case_regressions": regressions,
        "baseline": baseline,
        "candidate": candidate,
    }


def export_squad(output, limit, revision):
    if limit <= 0:
        raise ValueError("limit must be positive")
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ValueError("install the optional dependencies from requirements-squad.txt") from exc
    dataset = load_dataset("rajpurkar/squad", split=f"validation[:{limit}]", revision=revision)
    with output.open("w", encoding="utf-8") as handle:
        for row in dataset:
            item = {
                "id": row["id"],
                "question": row["question"],
                "answers": row["answers"]["text"],
                "sources": {"context": row["context"]},
            }
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    run = subcommands.add_parser("compare")
    for name in ("cases", "baseline", "candidate", "policy", "output"):
        run.add_argument("--" + name, required=True, type=Path)
    export = subcommands.add_parser("export-squad")
    export.add_argument("--limit", default=100, type=int)
    export.add_argument("--revision", required=True, help="Hugging Face dataset commit SHA")
    export.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "export-squad":
            export_squad(args.output, args.limit, args.revision)
            return 0
        cases = read_rows(args.cases)
        report = compare(
            evaluate(cases, read_rows(args.baseline)),
            evaluate(cases, read_rows(args.candidate)),
            json.loads(args.policy.read_text(encoding="utf-8")),
        )
        args.output.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        return 0 if report["passed"] else 1
    except (OSError, ValueError, KeyError, AttributeError) as exc:
        print(f"Evaluation error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
