# Fulfillment Policy Lab

On 773,633 held-out ZOZOTOWN impressions, I estimated that showing items uniformly would earn **5.175 clicks per 1,000**. A separate randomized arm measured **5.111** after matching the four days’ traffic mix. The largest importance weight was 5,882.

![Daily estimates and observed randomized clicks per 1,000 impressions, November 27–30, 2019](results/open-bandit/daily-ctr.png)

I picked the leftmost slot of the men's campaign because the dataset records the probability of showing an item in a particular position. There were 34 eligible items. ZOZOTOWN ran both recommendation policies at the same time, so I could check an estimate from the Thompson-sampling arm against clicks from people who actually saw uniform recommendations. [Open Bandit Dataset](https://research.zozo.com/data.html) · [Study and estimators](docs/open-bandit.md)

The four-day average hides what went wrong on November 27. The estimate was 6.11 clicks per 1,000 that day. The randomized arm recorded 88 clicks in 22,052 impressions, or 3.99 per 1,000. Across the full test period, reweighting left an effective sample size of just 2,484. I’d want more randomized traffic for the rarely shown items before relying on this comparison to choose a policy. [Daily counts and estimates](results/open-bandit/metrics.json) · [Aggregated data](results/open-bandit/counts.csv)

## What happens with fulfillment offers?

For grocery offers I can choose which counterfactuals to hide and then check the answer. The simulator records 9,600 fictional offers across 240 zone-days. I fit a reward model, ranked five offer policies on validation and froze the winner before evaluating the final 60 zone-days.

The selected modest offer improved estimated utility by 0.1533 over sending no incentive (95% paired zone-day interval 0.1071 to 0.1946). The simulator's hidden outcomes exposed a selection miss. The high offer had expected utility 0.7056, ahead of the selected offer's 0.6718. For a premium offer that the logger never sent, the evaluator refused to produce an estimate. Utility combines completion and an assumed cost. These numbers apply to the simulator. [Experiment design](docs/case-study.md) · [Selection record](results/selection.json) · [Test scores](results/test_scores.csv)

## Reproduce the runs

The retail analysis uses Python 3.11's standard library. To recompute it offline from the published aggregate counts, run:

~~~sh
python scripts/open_bandit.py --counts results/open-bandit/counts.csv
~~~

To repeat the extraction from ZOZO's full archive (413 MB), run the command below. It checks the SHA-256 digest, streams the two campaign files, and saves day, item, propensity and click counts. The archive stays in the local cache. The daily figure can be regenerated with Python and Matplotlib 3.7.3.

~~~sh
python scripts/open_bandit.py --fetch
python -m pip install matplotlib==3.7.3
python scripts/plot_open_bandit.py
~~~

The fulfillment simulation trains its reward model in memory from the seed and pinned dependencies. Set OMP_NUM_THREADS and OPENBLAS_NUM_THREADS to 1 for a predictable CPU runtime.

~~~sh
python -m pip install -r requirements.txt
python scripts/run.py
python scripts/verify_artifacts.py
python -m unittest discover -s tests -v
~~~

[Data sources, credits and project history](docs/provenance.md) · [MIT code license](LICENSE)
