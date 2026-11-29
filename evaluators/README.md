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

## All-metrics runner arguments

The single-turn and multi-turn runners support the same command-line arguments:

| Argument | Value | Default | Description |
| --- | --- | --- | --- |
| `-h`, `--help` | None | N/A | Show the runner's help message and exit. |
| `--no-seed` | None | Disabled | Use the existing LangSmith dataset without creating or updating it from the local question file. |
| `--max-concurrency` | Integer | `0` | Set the concurrency value passed to the LangSmith evaluation. |
| `--batch-size` | Non-negative integer | `0` | Set the number of examples in each LangSmith experiment. A value of `0` places every selected case in one experiment. Positive values create numbered batch experiments. |
| `--results-file` | File path | Runner-specific; see below | Write the CSV checkpoint to this path. |
| `--case` | Case ID | All cases | Run only one case. Use an `ST-` ID for the single-turn runner or an `MT-` ID for the multi-turn runner. |
| `--from-case` | Case ID | Start with the first case | Run the specified case and every case after it. Use an `ST-` ID for the single-turn runner or an `MT-` ID for the multi-turn runner. |
| `--experiment-prefix` | Text | Runner-specific; see below | Set the prefix used for LangSmith experiment names. |
| `--add-to-human-review` | None | Disabled | Add each completed LangSmith experiment to the annotation queue. |

The runner-specific defaults are:

| Runner | `--results-file` | `--experiment-prefix` |
| --- | --- | --- |
| `evaluators.run_singleturn_all_metrics` | `evaluators/singleturn_all_metrics_results.csv` | `target-discovery-single-turn-all-metrics` |
| `evaluators.run_multiturn_all_metrics` | `evaluators/multiturn_all_metrics_results.csv` | `target-discovery-multi-turn-all-metrics` |

`--case` and `--from-case` are mutually exclusive. The runners reject a
negative `--batch-size` and case IDs with the wrong `ST-` or `MT-` prefix.

Arguments can be combined. For example:

```powershell
.\.venv\Scripts\python.exe -m evaluators.run_singleturn_all_metrics `
  --from-case ST-010 `
  --batch-size 5 `
  --max-concurrency 2 `
  --results-file .\results\singleturn.csv `
  --experiment-prefix singleturn-validation `
  --add-to-human-review

.\.venv\Scripts\python.exe -m evaluators.run_multiturn_all_metrics `
  --case MT-003 `
  --no-seed `
  --results-file .\results\multiturn.csv
```

