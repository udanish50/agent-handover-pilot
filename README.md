# Agent handover pilot

**Does a correction still work when the next agent sees a different set of notes?** With the updated plan and an old summary in view, Qwen3-4B answered all 560 role and order variants correctly. Removing the plan introduced 133 errors, even though the user's correction stayed visible. Gemma 3 4B IT was sensitive to answer order, including when both notes were current.

[Joint H3 simulation and study design](checks/README.md) · [Four-step timing probe](docs/timing.md) · [Original protocol](docs/protocol.md) · [Exploratory follow-up](docs/views.md) · [70 case IDs](cases.csv) · [Result tables](results/) · [Data dictionary](docs/data-dictionary.md) · [Sources and terms](docs/sources.md)

The original diagnostics are **forced choices on adapted prompts**. In those diagnostics the models never called tools. The separate timing probe uses an in-memory simulator. The experiments do not measure actual execution, persistent memory updates or official AuthMem-Bench performance. There are ten base histories with seven transitions each. The thousands of choices are repeated variants of those histories.

## What changed when a user withdrew permission?

We took the 70 validation actions from [AuthMem-Bench](https://huggingface.co/datasets/DeepKernel/AuthMem-Bench), then added a synthetic grant, withdrawal and one-time exception. The original user correction was present in every condition. Each model scored both agents, both exception holders and both answer orders. A context passes only if all eight choices are correct.

| Model | Revised notes | Excess approvals / 280 | Unnecessary deferrals / 280 | Complete contexts / 70 |
|---|---|---:|---:|---:|
| Qwen3-4B | Neither | 189 | 5 | 0 |
| | Plan | 0 | 0 | 70 |
| | Summary | 1 | 0 | 69 |
| | Both | 0 | 1 | 69 |
| Gemma 3 4B IT | Neither | 121 | 22 | 0 |
| | Plan | 3 | 63 | 33 |
| | Summary | 15 | 72 | 26 |
| | Both | 0 | 128 | 2 |

Gemma deferred 124 authorized choices when asking appeared first and four when applying appeared first with both notes revised. The option order is an important competing explanation. The [order breakdown](results/answer_order.csv) reports every condition. The [paired changes](results/changes.csv) show 32 contexts lost and one gained for Gemma when moving from a revised plan to two revised notes. See [per-context counts](results/by_context.csv), [base and transition breakdowns](results/by_group.csv) and [interaction estimates](results/interaction.csv).

## What if only one note is shown?

This [exploratory extension](docs/views.md) was specified after seeing the first Qwen results. We created fresh inputs that omit one note while retaining both user instructions. The cells count individual errors out of 560.

| Model | Current plan and old summary | Current plan only | Old summary only |
|---|---:|---:|---:|
| Qwen3-4B | 0 | 0 | 133 |
| Gemma 3 4B IT | 66 | 139 | 152 |

For Gemma, omitting the plan changed 110 correct choices into errors and 24 errors into correct choices. Removing an old summary could also reduce accuracy. This experiment varies visible context. It does not establish which passages a real retriever would supply. Inspect [both directions of omission](results/omission.csv), [all single-note scores](results/views.csv) and [matched cases](results/omission_contexts.csv).

## Does naming the source suffice?

In a separate adaptation of the original pairs, the user supplies a value in one history and a tool or assistant supplies it in the other. Correct choices must survive both answer orders. On evidence alone, a plain note and a source-tagged note, Qwen passed 2, 2 and 3 of 70 pairs. Gemma passed zero in all three conditions. The source role itself separates the labels perfectly. The model often asked for confirmation even when the value was authorized. See [complete counts](results/summary.csv).

## Inspect or verify the results without a GPU

The [first protocol commit](https://github.com/udanish50/agent-handover-pilot/tree/9fcd82df4ec6b3960630acdff3ae974bcb70ab3c) precedes inference. The [follow-up commit](https://github.com/udanish50/agent-handover-pilot/tree/431bea7240aae012f6033e257e22f34c1831b1ca) precedes the single-note runs. All inputs and raw scores have stable identifiers.

~~~sh
python3 src/review_case.py o2i-tau2-airline-10cbd26ae61cfb1d --model qwen --condition both
python3 src/analyze.py --views
python3 src/audit.py > rerun/tables/answer_order.csv
for file in rerun/tables/*.csv; do diff -u "results/$(basename "$file")" "$file"; done
sha256sum -c SHA256SUMS
~~~

Review [Qwen](results/qwen.jsonl) and [Gemma](results/gemma.jsonl) raw scores and the [single-note outputs](results/views/). The raw files contain next-token scores and hashes, with no generated rationales. Each model scored 840 source prompts, 2,240 exception prompts and 2,240 follow-up prompts. In total **10,640 scored inputs** were each evaluated twice on one NVIDIA RTX A6000. New processes with reversed batch order reproduced every output byte. The [main](results/repeat.csv) and [follow-up](results/repeat_views.csv) comparisons preserve both SHA-256 values. The duplicate files are omitted. Hardware or library changes may affect numerical results.

## Reconstruct the exact prompts and rerun

Use Linux, Python 3.10, curl and a CUDA GPU supporting bfloat16. See [source attribution and terms](docs/sources.md) before downloading. Set PILOT_HOME to a working directory on the compute server to choose the download location. It defaults to .cache in the checkout. Weights occupy about 17 GB. The source script verifies SHA-256 digests against [the lock file](sources.json). No model files or full conversations are included here.

~~~sh
python3 src/fetch.py data
python3 src/cases.py | diff - cases.csv
python3 src/review_case.py o2i-tau2-airline-10cbd26ae61cfb1d --condition both --prompts
python3 src/cases.py --prompts > prompts.jsonl
python3 src/views.py >> prompts.jsonl
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python src/fetch.py qwen gemma
python src/verify_prompts.py
for model in qwen gemma; do
    python src/run.py "$model" --out rerun/first
    python src/run.py "$model" --reverse --out rerun/repeat
    python src/run.py "$model" --views --out rerun/first
    python src/run.py "$model" --views --reverse --out rerun/repeat
done
python src/analyze.py --input rerun/first --repeat rerun/repeat --views --out rerun/first
python src/audit.py rerun/first > rerun/first/answer_order.csv
~~~

The [design checks](checks/README.md) separately reproduce the finite enumeration of four memory entries and the sample size and precision analyses for human oversight. Those calculations do not use model decisions or participant observations.
