# Two independent design checks

None of the calculations in this directory uses language model scores. All inputs are synthetic.

## A fixed budget for revising memories

A revoked grant survives in four entries. Exactly two can be revised before an agent makes its first proposal. Each proposal reads one entry or a pair of distinct entries, giving ten possible inputs. Under the Any rule, one old entry suffices for an incorrect proposal. Under All, every retrieved entry must be old. A separate harness prevents unauthorized execution.

For every sequence, compare all six pairs of edits. One policy minimizes errors over the full sequence, while another has the additional constraint that the first decision must be correct. Both know the sequence in advance. The difference measures the cost of this constraint, with equal edit counts. These counts do not estimate probabilities in deployed agents.

~~~sh
cd checks
python3 record_check.py | diff - record-results.txt
python3 horizon_check.py | diff - horizon-results.txt
~~~

The first script enumerates 10,000 sequences and writes patterns.csv. The second combines equivalent states by their six cumulative error counts and keeps exact multiplicities. Independent enumeration with bit masks checks the distributions through five decisions. See [all counts through eight decisions](horizons.csv).

## Planning a human study

The design has 72 participants in 24 blocks of three and 24 cases. Each person sees eight cases per display. Every case occurs once per display within each block. The two replay displays swap at the block level. The analysis randomizes the signs of the block contrasts, using 1,999 random assignments plus the observed assignment in each simulated study.

~~~sh
python3 design_check.py | diff - design-results.txt
~~~

The fixed seeds and NumPy 1.24.4 reproduce the published [simulation output](design-results.txt). There are 10,000 simulated studies at each gain. The immediate replay condition has mean accuracy 0.65 with person and case effects of ±0.08 and ±0.06. Under nonzero gains each treatment effect also varies by ±0.04 for people and ±0.04 for cases. Responses are conditionally independent Bernoulli draws. At a two-sided threshold of 0.05/3, detection rates are 1.38%, 34.68% and 83.63% for gains of zero, six and ten percentage points.

These figures depend on the assumed variance, full participation and no carryover. They concern only the comparison of two replay displays. They provide no participant evidence and do not establish power for rare harms or subgroup comparisons.
