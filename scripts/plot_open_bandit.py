"""Render the daily figures from the public-data result. Requires matplotlib."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1] / "results/open-bandit"


def main():
    result = json.loads((ROOT / "metrics.json").read_text())
    days = result["daily"]
    labels = [d["day"][5:].replace("-", "/") for d in days]
    random = [1000 * d["random_clicks"] / d["random_impressions"] for d in days]
    dr = [1000 * d["sum_dr"] / d["impressions"] for d in days]
    fig, ax = plt.subplots(figsize=(7.1, 3.15), layout="constrained")
    ax.plot(labels, random, "o-", color="#066055", label="Observed in randomized arm")
    ax.plot(labels, dr, "s--", color="#9d431c", label="DR estimate from Thompson arm")
    ax.set_ylabel("Clicks per 1,000 impressions")
    ax.set_xlabel("UTC date in 2019   ·   ZOZOTOWN men's campaign, left slot")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.set_ylim(bottom=min(0, *dr))
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("How closely did the estimate follow observed clicks?", loc="left")
    ax.legend(loc="best", framealpha=0.95, fontsize=8)
    fig.savefig(ROOT / "daily-ctr.png", dpi=160, metadata={"Software": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
