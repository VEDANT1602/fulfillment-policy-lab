# Recovering an observed recommendation policy from a different log

ZOZOTOWN showed clothing items under two policies at the same time. In the men's campaign, the uniform policy chose among 34 items. Bernoulli Thompson sampling favored some items heavily. The outcome here is a click on the leftmost item. The public data give each shown item's probability in that position. The neighboring items may still affect clicks. Evaluating a whole three-item display would require joint display probabilities and a different design. [Dataset and study](https://research.zozo.com/data.html)

## Time split and comparison

I used November 24–26, 2019 UTC to fit an item click model on 585,245 Thompson-arm impressions. Each item's click rate is shrunk toward the traffic-wide training rate using 20 prior impressions. The uniform policy was specified from the dataset design. Neither the model nor the choice of policy uses test clicks.

For November 27–30, each held-out Thompson impression has weight 1 / (34 × logged propensity). IPS averages weighted clicks. Self-normalized IPS divides weighted clicks by total weight. Direct prediction averages the 34 fitted item rates. The doubly robust estimate starts with that average and adds the weighted difference between observed clicks and the shown item's prediction. The clipped sensitivity calculation limits each IPS weight to 20 and still divides by the number of impressions.

For the observed reference, I calculated click rate separately on each UTC day in the randomized arm, then averaged those four rates using Thompson-arm impression counts as weights. This aligns the day mix. The two arms still contain different visits. The randomized arm recorded 441 clicks in 86,266 impressions. The Thompson arm recorded 5,416 in 773,633.

| Held-out measurement | Clicks per 1,000 left-slot impressions |
|---|---:|
| Randomized arm, standardized to Thompson traffic by day | 5.111 |
| Thompson arm, observed under its own policy | 7.001 |
| Uniform target, IPS | 5.491 |
| Uniform target, self-normalized IPS | 5.283 |
| Uniform target, IPS with weights capped at 20 | 5.249 |
| Uniform target, direct prediction | 5.986 |
| Uniform target, doubly robust | 5.175 |

## Where the weighted average breaks down

All 34 items appeared in held-out Thompson traffic. Some had very little exposure. Of 773,633 impressions, 3,557 had weights above 20. The largest observed weight was 5,882. The usual effective sample size, (sum of weights)² / sum of squared weights, was 2,484, or 0.32% of the nominal count. Observing every item overall cannot establish overlap for every individual context. Only the chosen action's propensity is available in these logs.

The daily estimates are useful checks on the aggregate. On November 29 the DR estimate was 3.27 clicks per 1,000 and the randomized arm recorded 4.33. November 27 missed in the other direction. The four-day average therefore understates the variation a live decision would face. With four held-out days and no stable identifier for independent customers in the published fields, I report daily counts and point estimates. I would collect a longer randomized reference before treating a small difference as a policy win. These outcomes concern recommendation clicks in one fashion campaign. Fulfillment outcomes are measured separately in the simulator.

## Audit the inputs

The runner reads position 1 in both men's campaign files from version 1.0 of the full public archive. It checks the archive digest and keeps the raw files local. The CSV in this repository has one row per policy, day, item and propensity with impression and click totals. That grouping retains the quantities needed for the estimators and excludes user fields. The JSON includes daily weight sums, squared sums, weighted clicks and randomized counts. A second run can reproduce all the estimates from these aggregates without fetching the archive. [Input aggregates](../results/open-bandit/counts.csv) · [Measurements](../results/open-bandit/metrics.json) · [Runner](../scripts/open_bandit.py) · [Data license and credits](provenance.md)
