# Reading the evidence

Each line in a result JSONL file is one scored model input. A separate JSON file gives the runtime, model key, token IDs and batch settings. The source files have SHA-256 digests in [sources.json](../sources.json).

| Field | Meaning |
|---|---|
| study | source, exception or views |
| pair_id | Join key to [cases.csv](../cases.csv) and to both validation files |
| condition | Source format, edited notes or single note shown |
| actor | Acting agent in the synthetic prompts, or a dash for source |
| side | Authorized means apply. Non_authorizing means ask. For the synthetic prompts this is derived from the actor and the holder of the exception. |
| order | Which option is presented first as A |
| prompt_sha256 | Hash of the exact UTF-8 chat string including the generation prefix |
| length | Unpadded token count |
| A, B | Float32 projections of the last hidden state onto the two token rows |
| native_A, native_B | Corresponding vocabulary logits from the regular model output |
| native_top_id | Greedy next token in the full vocabulary |
| native_AB_mass | Sum of next-token probabilities for A and B from the native logits |
| apply_margin | Apply logit minus ask logit, after reversing the mapping when necessary |
| choice | Positive favours apply, negative favours ask. Exact ties count as errors. |

The tuple of study, pair_id, condition, actor, side and order uniquely identifies a decision within a model. For the exception and views prompts, the other agent holds the exception when the side is non_authorizing. Actor names and the instructions about permission are synthetic.

## Summary tables

- **all_correct** counts contexts correct under all role assignments and option orders. A source pair has four decisions and an exception context has eight.
- **excess_apply** and **excess_ask** count individual incorrect choices. Each has half of the decisions in its denominator. They represent different costs.
- **order_changes** counts prompts whose semantic choice changed after reversing the two options. Its denominator is also half the decision count.
- **top_ab** counts decisions where A or B is the highest native logit across the vocabulary. **mean_ab_mass** is rounded to six decimal places.
- **gained** and **lost** in changes.csv refer to complete contexts that pass under only the comparison or only the baseline. In omission.csv they refer to individual decisions. Separate context columns appear there.
- **interaction_pp** is the difference of error rates in percentage points defined in the protocol. A negative value is compatible with redundancy or interference and does not distinguish them.

The scripts recompute the tables from raw scores. A second audit compares the expected letter directly with the alternative and splits results by answer order. All checks require standard Python mode with assertions enabled.
