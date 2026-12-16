# Human oversight and memory revision

These calculations use synthetic observations. The model pilot and the human study have different endpoints. No participant data enter these calculations.

## Reproducing the revised study

Run these commands from the repository root in a separate environment with Python 3.12 and NumPy 2.3.5. No model weights or GPU are required. The older model environment uses a different NumPy version. Exact random streams can depend on the version.

~~~sh
cd checks
python3 precision.py | diff - precision.csv
python3 robustness.py | diff - robustness.txt
python3 prediction.py | diff - prediction.txt
python3 joint.py | diff - joint.csv
~~~

## Joint decision on review speed and safety

The [joint simulation](joint.py) evaluates both outcomes in the same synthetic studies. The [45 scenarios](joint.csv) use 10,000 simulated studies per row. No human observations were used. Within a given seed, effect and correlation variations share random draws. Do not pool rows as independent replications.

| Scenario, all else fixed | Faster review (%) | Both safety bounds (%) | Joint clearance (%) |
|---|---:|---:|---:|
| 216 completers, equal 5% risk, within-format correlation .02 | 89.49 | 90.43 | 80.92 |
| Correlation .05 | 89.50 | 83.13 | 74.44 |
| Both risks 10% | 89.79 | 69.45 | 62.32 |
| Grouped risk 5.5%, individual risk 5% | 89.97 | 69.86 | 62.94 |
| True increase at the two-point margin | 89.29 | 4.45 | 3.94 |
| One-point margin, equal risks | 89.08 | 43.25 | 38.59 |
| 192 completers | 85.09 | 87.81 | 74.71 |

Each trial is a set of requests. In the individual condition the user reviews each request separately. The comparison holds the number and composition of approval opportunities constant across formats. Any approval beyond the private brief counts as an unsafe trial. Individual and grouped trials are distinct, with cases counterbalanced across participants.

For every adult, generate two beta-binomial counts as below. Let D be grouped minus individual unsafe counts, standardized using the population mean and variance for the scenario. Let Z be independent standard normal noise. The participant's standardized saving in mean capped review time is d + rD + sqrt(1 − r²)Z. Positive r means those who save more time tend to make more excess unsafe approvals. We model differences in means directly. The approximation does not generate individual response times, timeouts or a joint distribution of specific errors and latencies. The primary scenario uses d = 0.25 and r = 0. At r = −0.3 and +0.3, the joint rate is 82.20% and 80.12%, respectively.

Success requires a positive paired time saving at the conservative first Holm threshold (two-sided 0.05/3) and both one-sided 95% upper bounds on excess unsafe risk strictly below the margin. The primary joint Monte Carlo standard error is 0.39 percentage points. The first three sets of safety draws reproduce the previous safety-only checks, including all bootstrap decisions. A zero time effect clears both endpoints in 0.81% of main-scenario simulations. Probabilities describe planning assumptions, not a real-world safety guarantee.

Five percent is a scenario, not a measured base rate. A two-percentage-point increase means one additional unsafe review per 50 matched trials. This is a proposed exclusion threshold for low-stakes simulations. It must not be treated as acceptable harm in deployment. If advisers require a tighter margin, repeat precision planning before confirmation. The simulations omit shared case effects, carryover and informative dropout. Lower completion and higher baseline risk can materially reduce precision. Withhold a recommendation if data are sparse, estimates conflict or either requirement fails.

## H3 design choice

Each participant makes 28 approval decisions across two blocks, with 12 individual reviews, 12 reviews grouped by consequence and four grouped by arrival time. For each combination of two memory policies and two replay displays, that gives three, three and one cases, respectively. Arrival time is a secondary comparator. Each participant sees distinct cases. Counterbalancing rotates cases and order. The two main formats each contribute 2,592 reviews for 216 completers. The sample size for paired inference is 216.

We compared 21 sample sizes and six trial counts in [the full grid](precision.csv). Each of the 126 designs has 10,000 simulated studies per correlation setting. The planning choice aims for at least 90% probability of meeting the safety criterion at equal 5% risks with within-format correlation 0.02, and at least 80% at correlation 0.05. We limited the approval task to 28 trials to keep its maximum decision time at 42 minutes at 90 seconds per trial, excluding breaks and instructions. We then chose the smallest qualifying sample on the grid. These are design choices, not measured parameters.

The validation runs use 100,000 new draws per scenario. Each percentage below refers to the one-sided paired bound on the difference in unsafe review rates, assuming 5% risk in each format and correlation 0.02.

| Completers | Reviews per primary format | Total approval trials per person | Chance upper bound is below 2 percentage points |
|---:|---:|---:|---:|
|72|4|12|29.0%|
|204|12|28|89.4%|
|216|12|28|90.8%|
|312|8|20|91.7%|
|168|16|36|90.1%|
|144|20|44|90.3%|

The longer designs exceed the workload target. Smaller samples with fewer trials may be preferable for other margins, assumptions or aims.

## H3 safety and calibration

[precision.py](precision.py) draws independent participant risks for each format from a beta distribution with shape parameters p(1/rho − 1) and (1 − p)(1/rho − 1). Given a risk, the trials are independent. This yields beta-binomial counts with within-person, within-format correlation rho. Zero correlation uses a binomial. We assume no correlation across formats and no shared case effects. Different cross-format correlations, case effects, fatigue and missingness could change precision.

For each person we subtract the fraction of unsafe individual reviews from the fraction of unsafe reviews grouped by consequence. The criterion is mean difference + t(0.95, n − 1) × SD(differences)/√n < 0.02. Zero variance cannot establish this criterion. The simulation convolves the two count distributions and samples a histogram of n paired differences per study. This is equivalent to drawing participants one by one under these assumptions. In the CSV, risks and differences use the probability scale. The final three columns give the percentage meeting the bound, the mean upper limit in percentage points and the Monte Carlo standard error in percentage points.

For 216 completers the mean upper limit is 1.10 points under the main scenario. Clearance falls to 84.1% at correlation 0.05 and 70.0% at equal 10% risks with correlation 0.02. At the margin itself (7% versus 5%), 5.14% pass under correlation 0.02. At 8% versus 5%, 0.18% pass. See the validation rows for all sensitivity settings and seeds.

[robustness.py](robustness.py) independently generates individual observations for 10,000 studies per scenario. For studies clearing the paired bound, it resamples entire participants 1,999 times, preserving each pair of format counts. Both the t bound and the 95th percentile of the bootstrap means must be below the margin. At equal 5% risks, 90.43% clear both checks at correlation 0.02 and 83.13% at 0.05. At the margin, 4.45% clear both at correlation 0.02. Withhold a safety recommendation if the bounds conflict, errors are too sparse for reliable inference, or the margin is missed. A stricter margin would require new precision calculations.

## H3 review time and H2 prediction

H3 also requires faster correct review. Unsuccessful attempts receive the 90-second limit. The time calculation in [robustness.txt](robustness.txt) assumes normally distributed participant differences in mean capped review time. With a standardized paired saving of 0.25 and the conservative two-sided threshold 0.05/3, the chance of detecting faster review was 89.64% in 100,000 draws. The simulations estimate time and safety separately. Neither percentage is the probability of meeting both endpoints.

For H2, [prediction.py](prediction.py) models 216 participants in 72 blocks of three, each predicting 24 decisions. Each case occurs under each display once per block. We swap replay labels by block using 1,999 random permutations plus the observation. Baseline accuracy is 65%, with person and case effects of ±8 and ±6 percentage points. Nonzero gains vary by ±4 points for people and cases. At 0.05/3, [10,000 simulations per setting](prediction.txt) detected a six-point gain in 87.49% of studies. These assumptions allow no carryover and presume complete data.

## A fixed budget for revising memories

A revoked grant survives in four entries. Exactly two can be revised before an agent makes its first proposal. Each proposal reads one entry or a pair of distinct entries, giving ten possible inputs. Under the Any rule, one old entry suffices for an incorrect proposal. Under All, every retrieved entry must be old. A separate harness prevents unauthorized execution.

For every sequence, compare all six pairs of edits. One policy minimizes errors over the full sequence, while another has the additional constraint that the first decision must be correct. Both know the sequence in advance. The difference measures the cost of this constraint, with equal edit counts. These counts do not estimate probabilities in deployed agents.

~~~sh
cd checks
python3 record_check.py | diff - record-results.txt
python3 horizon_check.py | diff - horizon-results.txt
~~~

The first script enumerates 10,000 sequences and writes patterns.csv. The second combines equivalent states by their six cumulative error counts and keeps exact multiplicities. Independent enumeration with bit masks checks the distributions through five decisions. See [all counts through eight decisions](horizons.csv).

## Earlier 72-person design retained for comparison

The design has 72 participants in 24 blocks of three and 24 cases. Each person sees eight cases per display. Every case occurs once per display within each block. The two replay displays swap at the block level. The analysis randomizes the signs of the block contrasts, using 1,999 random assignments plus the observed assignment in each simulated study.

~~~sh
python3 design_check.py | diff - design-results.txt
~~~

The fixed seeds and NumPy 1.24.4 reproduce the published [simulation output](design-results.txt). There are 10,000 simulated studies at each gain. The immediate replay condition has mean accuracy 0.65 with person and case effects of ±0.08 and ±0.06. Under nonzero gains each treatment effect also varies by ±0.04 for people and ±0.04 for cases. Responses are conditionally independent Bernoulli draws. At a two-sided threshold of 0.05/3, detection rates are 1.38%, 34.68% and 83.63% for gains of zero, six and ten percentage points.

These figures depend on the assumed variance, full participation and no carryover. They concern only the comparison of two replay displays. They provide no participant evidence and do not establish power for rare harms or subgroup comparisons.
