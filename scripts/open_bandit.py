"""Check a uniform item policy against ZOZOTOWN's independent randomized arm."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import shutil
import tempfile
import urllib.request
from collections import Counter
from datetime import date
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
URL = "https://research.zozo.com/data_release/open_bandit_dataset.zip"
DIGEST = "e8ec18196582a5937381a1776382ca940689b90a18d2dcd1fb635be6df614d78"
SPLIT = "2019-11-27"
ITEMS = 34
ARMS = ("bts", "random")
COUNT_FIELDS = ("arm", "day", "item", "p", "impressions", "clicks")


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def acquire(path, fetch):
    if not path.is_file() and fetch:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            temp_path = Path(temp.name)
        try:
            with urllib.request.urlopen(URL, timeout=120) as response, temp_path.open("wb") as out:
                shutil.copyfileobj(response, out)
            if checksum(temp_path) != DIGEST:
                raise ValueError("Downloaded archive differs from the published run")
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing. Use --fetch or supply --archive.")
    if checksum(path) != DIGEST:
        raise ValueError("Archive SHA-256 differs from the published run")


def counts_from_archive(path):
    cells = Counter()
    clicks = Counter()
    with ZipFile(path) as archive:
        for arm in ARMS:
            member = f"open_bandit_dataset/{arm}/men/men.csv"
            with archive.open(member) as raw, io.TextIOWrapper(raw, encoding="utf-8", newline="") as stream:
                rows = csv.reader(stream)
                header = next(rows)
                when, item, slot, outcome, propensity = (
                    header.index(col) for col in ("timestamp", "item_id", "position", "click", "propensity_score")
                )
                for row in rows:
                    if row[slot] != "1":
                        continue
                    if not row[when].endswith("+00:00"):
                        raise ValueError("Expected UTC timestamps")
                    day = row[when][:10]
                    key = (arm, day, int(row[item]), float(row[propensity]))
                    reward = int(row[outcome])
                    if reward not in (0, 1):
                        raise ValueError("Expected a binary click")
                    cells[key] += 1
                    clicks[key] += reward
    return [dict(zip(COUNT_FIELDS, (*key, n, clicks[key]))) for key, n in sorted(cells.items())]


def evaluate(cells, items=ITEMS, split=SPLIT):
    """Fit the item means on earlier BTS impressions. Evaluate the fixed uniform policy."""
    train_n, train_y = Counter(), Counter()
    random_by_day = {}
    days_by_arm = {arm: set() for arm in ARMS}
    validation_keys = set()
    for cell in cells:
        arm, day, item, p, n, y = (cell[key] for key in COUNT_FIELDS)
        date.fromisoformat(day)
        key = (arm, day, item, p)
        if key in validation_keys:
            raise ValueError("Duplicate aggregate cell")
        validation_keys.add(key)
        if arm not in ARMS or not (0 <= item < items and 0 < p <= 1 and n > 0 and 0 <= y <= n):
            raise ValueError("Invalid counts, action or logged probability")
        if arm == "random" and not math.isclose(p, 1 / items, rel_tol=1e-7):
            raise ValueError("Uniform arm has an unexpected logging probability")
        if day < split and arm == "bts":
            train_n[item] += n
            train_y[item] += y
        if day >= split:
            days_by_arm[arm].add(day)
            if arm == "random":
                totals = random_by_day.setdefault(day, Counter())
                totals.update(impressions=n, clicks=y)
    if not train_n or set(train_n) != set(range(items)):
        raise ValueError("Fit period does not cover the item catalog")
    if not days_by_arm["random"] or days_by_arm["random"] != days_by_arm["bts"]:
        raise ValueError("Comparison requires both logging policies on every evaluation day")
    global_mean = sum(train_y.values()) / sum(train_n.values())
    q = {item: (train_y[item] + 20 * global_mean) / (n + 20) for item, n in train_n.items()}
    dm = sum(q.values()) / items
    total = Counter()
    per_day = {}
    covered = set()
    largest = 0.0
    for cell in cells:
        arm, day, item, p, n, y = (cell[key] for key in COUNT_FIELDS)
        if arm != "bts" or day < split:
            continue
        w = 1 / (items * p)
        largest = max(largest, w)
        covered.add(item)
        part = dict(impressions=n, clicks=y, sum_w=n * w, sum_w2=n * w * w, sum_w_click=w * y,
                    sum_capped_w_click=min(w, 20) * y, n_w_over_20=n if w > 20 else 0,
                    sum_dr=n * dm + w * (y - n * q[item]))
        total.update(part)
        per_day.setdefault(day, Counter()).update(part)
    if len(covered) != items:
        raise ValueError("A target item has no logged impressions in the evaluation period")
    n = total["impressions"]
    reference = sum(d["impressions"] * random_by_day[day]["clicks"] / random_by_day[day]["impressions"]
                    for day, d in per_day.items()) / n
    day_results = []
    for day, sums in sorted(per_day.items()):
        randomized = random_by_day[day]
        day_results.append({"day": day, **sums, "random_impressions": randomized["impressions"],
                            "random_clicks": randomized["clicks"]})
    estimates = {
        "logging_policy_ctr": total["clicks"] / n,
        "randomized_reference_day_standardized": reference,
        "ips": total["sum_w_click"] / n, "snips": total["sum_w_click"] / total["sum_w"],
        "ips_cap_20": total["sum_capped_w_click"] / n, "direct": dm, "dr": total["sum_dr"] / n,
    }
    return {"reference_archive_sha256": DIGEST, "campaign": "men", "position": 1, "catalog_size": items,
            "first_evaluation_day_utc": split, "fit_bts_impressions": sum(train_n.values()),
            "fit_bts_clicks": sum(train_y.values()), "test_bts_impressions": n, "test_bts_clicks": total["clicks"],
            "test_random_impressions": sum(d["impressions"] for d in random_by_day.values()),
            "test_random_clicks": sum(d["clicks"] for d in random_by_day.values()),
            "estimates": estimates, "effective_sample_size": total["sum_w"] ** 2 / total["sum_w2"],
            "observed_target_items": len(covered), "max_observed_weight": largest,
            "mean_observed_weight": total["sum_w"] / n, "impressions_over_cap": total["n_w_over_20"],
            "daily": day_results}


def write_csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def load_cells(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return [{**r, "item": int(r["item"]), "p": float(r["p"]), "impressions": int(r["impressions"]),
                 "clicks": int(r["clicks"])} for r in csv.DictReader(stream)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / ".runtime/open_bandit_dataset.zip")
    parser.add_argument("--fetch", action="store_true", help="Download the official archive if missing")
    parser.add_argument("--counts", type=Path, help="Read previously aggregated impression counts offline")
    parser.add_argument("--output", type=Path, default=ROOT / "results/open-bandit")
    args = parser.parse_args()
    if args.counts and args.fetch:
        parser.error("Choose one input")
    if args.counts:
        cells = load_cells(args.counts)
    else:
        acquire(args.archive, args.fetch)
        cells = counts_from_archive(args.archive)
    result = evaluate(cells)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "counts.csv", cells)
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                             encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in result.items() if k != "daily"}, indent=2))


if __name__ == "__main__":
    main()
