# Sources and authorship

Vedant Thaker directs this independent portfolio project. Its implementation, documentation and review included AI assistance. The synthetic fulfillment study and the public recommendation study answer different questions. Neither experiment measures an employer's or client's results.

A practice résumé and an [Instacart fulfillment engineering role](https://www.instacart.careers/job?gh_jid=8240305) informed the choice of the offer problem. All 9,600 offers, rewards and operating conditions in that study come from the seeded simulator.

The recommendation experiment uses ZOZO Research's Open Bandit Dataset, version 1.0. Yuta Saito, Shunsuke Aihara, Megumi Matsutani and Yusuke Narita describe the original data collection. The released counts aggregate the authors' impression records by logging policy, UTC day, item and chosen-action propensity. ZOZO's data and those derived counts are available under CC BY 4.0. [Original study](https://arxiv.org/abs/2008.07146) · [Dataset](https://research.zozo.com/data.html) · [Data license](https://creativecommons.org/licenses/by/4.0/)

The repository's code is MIT licensed. Dependencies carry their own licenses. The estimators use the definitions in [Dudík, Langford and Li](https://arxiv.org/abs/1103.4601), [Swaminathan and Joachims](https://proceedings.mlr.press/v37/swaminathan15.html), and [their self-normalized estimator paper](https://papers.nips.cc/paper/2015/hash/39027dfad5138c9ca0c474d71db915c3-Abstract.html).
