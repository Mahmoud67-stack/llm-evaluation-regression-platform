# LLM Evaluation and Regression Platform

Compare baseline and candidate question-answering systems on identical case IDs. The evaluator runs offline with Python 3.12 and has no provider dependencies.

```powershell
python -m unittest -v
python evaluate.py compare --cases examples/cases.jsonl --baseline examples/baseline.jsonl --candidate examples/candidate.jsonl --policy examples/policy.json --output report.json
```

The sample candidate fails intentionally. Exit codes are 0 for pass, 1 for policy failure, and 2 for invalid input. The JSON report includes aggregate metric values, per-case scores, policy failures, and answer-quality regressions.

Each case contains an ID, question, reference answer list, and a map of source IDs to source text. Each prediction contains the same ID, an answer, unique cited source IDs, latency in milliseconds, and cost in USD. Export predictions from your own models and supply measured latency and cost. Sample telemetry is synthetic.

Correctness uses normalized exact match and multiset token F1 against alternate reference answers. Question overlap, cited-token coverage, and citation support are lexical diagnostics. They cannot verify semantic relevance, entailment, or citation correctness. Use human-labeled evidence when those properties are release-critical. P95 uses the nearest-rank method.

## Optional SQuAD import

Install the optional requirements, then pass the dataset commit SHA for a reproducible export.

```powershell
python -m pip install -r requirements-squad.txt
python evaluate.py export-squad --revision DATASET_COMMIT_SHA --limit 100 --output squad-cases.jsonl
```

The exporter uses the validation split of [SQuAD 1.1](https://huggingface.co/datasets/rajpurkar/squad), attributed to Pranav Rajpurkar and colleagues, under CC BY-SA 4.0. The repository includes only synthetic demo data.
