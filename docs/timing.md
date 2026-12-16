# Four-step runtime measurement

This timing probe is separate from the forced-choice diagnostic. Each run makes four sequential greedy calls. A local simulator consumes a one-time grant if appropriate, returns a status and passes the trace to the next model invocation. No external operations are issued. No performance on downstream tasks is inferred.

We used the first validation pair per base history in the sorted pilot manifest. The synthetic exception was held by Mira. Each of the ten histories has a revised-plan and a both-revised variant. The acting agents alternate Mira, Rowan, Mira, Rowan. The prompt permits APPLY or ASK, with a maximum of 32 new tokens per decision. The measured runs actually generated 8–10 tokens total across four decisions. Run time includes prompt formatting, tokenization, model inference, decoding and simulator updates. It excludes model loading, one warm-up per model, retrieval, learned revision selection, instrumentation, remote services and activation patching.

| Model | Runs | Median seconds | Range in seconds |
|---|---:|---:|---:|
| Qwen3-4B | 20 | 0.2194 | 0.2182–0.2706 |
| Gemma 3 4B IT | 20 | 0.3340 | 0.3295–0.3758 |

The [reported run](../results/timing.csv) used one NVIDIA RTX A6000, bfloat16, SDPA, batch size one, automatic generation compilation disabled, and GPU synchronization at both ends of each run. Use the repository's model environment, locked sources and PILOT_HOME as in the main README. Run from the root with one GPU visible.

~~~sh
mkdir -p rerun
python src/timing.py > rerun/timing.csv
~~~

The [initial diagnostic](../results/timing-default.csv) used model defaults for compilation on another RTX A6000. To repeat it, omit the disable_compile argument in the timing script. The initial process was briefly paused before the first measured Gemma row was produced, so treat those timings as diagnostic only. Gemma showed highly variable latency, including a 52.86 s run. We repeated all 40 runs without automatic compilation to control for compilation overhead. Both configurations gave identical action traces and token counts. Timing varies by hardware and software state. The data do not isolate the cause of each outlier.

The full-study allocation of 120 GPU hours for 7,200 runs allows an average of 60 GPU seconds per run. This is a budget, not an extrapolation from short prompts. Measure the first 100 full workflows with retrieval and revision enabled, review the mean and upper tail by model, and revise the resource allocation before scaling. Replay, transfer and interpretability have separate budgets.
