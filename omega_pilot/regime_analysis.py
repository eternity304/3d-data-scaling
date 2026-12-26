"""Offline analysis of paired camera scoring with the scene pool as sampling unit."""

import json
import sys
from math import comb, fsum
from pathlib import Path
from random import Random
from statistics import mean, quantiles

from .balance import ORDERS, PAIRS
from .balanced_analysis import decision
from .regimes import EVALUATE, POLICIES, REGIMES, STUDIES


def paired_summary(values: list[float]) -> dict:
    """Two-sided sign test and a descriptive percentile interval for the mean."""
    if len(values) < 2:
        raise ValueError("multiple independent pools required")
    pos, neg = sum(x > 0 for x in values), sum(x < 0 for x in values)
    n = pos + neg
    tail = sum(comb(n, k) for k in range(min(pos, neg) + 1))
    rng = Random(73001)
    draws = [fsum(rng.choices(values, k=len(values))) / len(values) for _ in range(20000)]
    cuts = quantiles(draws, n=40, method="inclusive")
    leave_one_out = [mean(values[:i] + values[i+1:]) for i in range(len(values))]
    return dict(pools=values, mean=mean(values), positive=pos, negative=neg,
                sign_p=min(1.0, 2 * tail / 2**n), interval=[cuts[0], cuts[-1]],
                leave_one_out=[min(leave_one_out), max(leave_one_out)])


def cells(prediction: dict, outcome: dict) -> dict:
    """Read evaluation errors in scene-major order, alternating narrow and wide."""
    angles = outcome["angles"]
    if len(angles) != 2 * PAIRS or any(len(row) != EVALUATE for row in angles):
        raise ValueError("invalid evaluation matrix")
    result = {}
    for baseline, label in enumerate(REGIMES):
        errors = [mean(row[baseline::2]) for row in angles]
        choices = {}
        for policy in POLICIES:
            scores = prediction["scores"][label if policy == "match" else policy]
            regret, accuracy, gap = decision(scores, errors)
            choices[policy] = dict(regret=regret, accuracy=accuracy)
        choices["random"] = dict(regret=gap/2, accuracy=0.5)
        result[label] = choices
    return result


def summarize(root: Path) -> dict:
    def rows(name):
        return [json.loads(line) for line in (root / name).read_text().splitlines()]

    keys = [(p, order) for p in STUDIES for order in ORDERS]
    predictions, outcomes = rows("predictions.jsonl"), rows("outcomes.jsonl")
    for dataset in (predictions, outcomes):
        if [(r["pool"], tuple(r["order"])) for r in dataset] != keys:
            raise ValueError("unexpected pool or order")
    results = {key: cells(p, y) for key, p, y in zip(keys, predictions, outcomes, strict=True)}

    def average(policy, metric, labels=REGIMES, pools=STUDIES, orders=ORDERS):
        return mean(results[p, order][label][policy][metric]
                    for p in pools for label in labels for order in orders)

    policies = {}
    for policy in (*POLICIES, "random"):
        policies[policy] = dict(
            regret=average(policy, "regret"), accuracy=average(policy, "accuracy"),
            pools=[average(policy, "regret", pools=[p]) for p in STUDIES],
            by_order=[average(policy, "regret", orders=[o]) for o in ORDERS],
            by_regime={label: average(policy, "regret", [label]) for label in REGIMES},
        )
    primary, narrow, wide = [], [], []
    for p in STUDIES:
        def cost(rule, labels=REGIMES):
            return average(rule, "regret", labels, pools=[p])

        primary.append(cost("wide") - cost("match"))
        narrow.append(cost("wide", ["narrow"]) - cost("narrow", ["narrow"]))
        wide.append(cost("narrow", ["wide"]) - cost("wide", ["wide"]))
    interaction = [x + y for x, y in zip(narrow, wide, strict=True)]
    return dict(policies=policies, wide_minus_match=paired_summary(primary),
                narrow_benefit=paired_summary(narrow), wide_benefit=paired_summary(wide),
                interaction=paired_summary(interaction))


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2, allow_nan=False))
