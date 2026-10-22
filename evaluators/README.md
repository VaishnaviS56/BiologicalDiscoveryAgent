# GEA Agent LangSmith Evaluations

Set LangSmith credentials before running:

```powershell
$env:LANGSMITH_API_KEY = "..."
$env:LANGSMITH_TRACING = "true"
```

The first run creates or updates these LangSmith datasets from the text files:

- `TargetDiscovery-SingleTurn` from `singleQs.txt`
- `TargetDiscovery-MultiTurn` from `MultiTurnQs.txt`

Reload datasets without running evaluations:

```powershell
.\.venv\Scripts\python.exe -m evaluators.load_datasets single
.\.venv\Scripts\python.exe -m evaluators.load_datasets multi
.\.venv\Scripts\python.exe -m evaluators.load_datasets all
```

If you removed or renamed question IDs locally, add `--prune-removed` so the
LangSmith dataset exactly matches the text files:

```powershell
.\.venv\Scripts\python.exe -m evaluators.load_datasets all --prune-removed
```

Run every metric in one evaluation pass. These runners include tool selection,
precision, recall, ordering, groundedness, evidence validity, prompt/completion/
total tokens, prompt/completion/total cost, and latency:

```powershell
.\.venv\Scripts\python.exe -m evaluators.run_singleturn_all_metrics
.\.venv\Scripts\python.exe -m evaluators.run_multiturn_all_metrics
```

By default every selected case is placed in one LangSmith experiment. Run one
case, resume from a case, or use positive-size batches with:

```powershell
.\.venv\Scripts\python.exe -m evaluators.run_singleturn_all_metrics --case ST-003
.\.venv\Scripts\python.exe -m evaluators.run_multiturn_all_metrics --case MT-003
.\.venv\Scripts\python.exe -m evaluators.run_multiturn_all_metrics --from-case MT-010
.\.venv\Scripts\python.exe -m evaluators.run_multiturn_all_metrics --batch-size 5
```

Both runners write one complete CSV row per case. Their default outputs are
`singleturn_all_metrics_results.csv` and `multiturn_all_metrics_results.csv`.
Use `--add-to-human-review` when the completed experiments should also be added
to the LangSmith annotation queue.

