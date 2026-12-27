"""Separate changes in reconstruction and support benefit under paired interventions."""

import json
import sys
from pathlib import Path

import numpy as np

from .drone_data import sha
from .reference_points import losses
from .reference_report import read
from .support_panel import CONTROLS, LAYOUTS, WIDTH, checkpoints

PAIRS = (("random", "balanced"), ("fixed", "diverse"))


def effects(base: np.ndarray, changed: np.ndarray) -> dict[str, np.ndarray]:
    """Input axes end with query and (intact, repeat). Positive means harm.

    The motion contrast uses opposing then reinforcing query pairs, as in v1.
    Pair the two policies before averaging over seeds or ranking interventions.
    """
    a, b = (np.asarray(x, dtype=np.float64) for x in (base, changed))
    if (a.shape != b.shape or a.ndim < 2 or a.shape[-1] != 2
            or not a.shape[-2] or a.shape[-2] % 2):
        raise ValueError("expected matched query pairs and two errors per query")
    if not all(np.isfinite(x).all() and (x >= 0).all() for x in (a, b)):
        raise ValueError("invalid point error")
    intact, repeat = np.moveaxis(b-a, -1, 0)
    motion = intact[..., 1::2]-intact[..., ::2]
    return dict(intact_change=intact, repeat_change=repeat,
                benefit_lost=intact-repeat, reinforcing_minus_opposing=motion)


def paired_summary(errors: np.ndarray, states: list[dict], before: str, after: str) -> dict:
    indices = {}
    for i, state in enumerate(states):
        key = state["family"], state["seed"]
        if key in indices:
            raise ValueError("duplicate state")
        indices[key] = i
    seeds = sorted(s for name, s in indices if name == before)
    if not seeds or seeds != sorted(s for name, s in indices if name == after):
        raise ValueError("incomplete seed pairs")
    arms = [errors[[indices[name, s] for s in seeds], :2].transpose(0, 2, 1)
            for name in (before, after)]
    changes = effects(*arms)
    per_seed = {k: a.mean(-1).tolist() for k, a in changes.items()}
    return dict(base=before, changed=after, seeds=seeds, per_seed=per_seed,
                mean={k: float(np.mean(v)) for k, v in per_seed.items()})


def report(source: Path) -> dict:
    states = checkpoints(source)
    pred, truth = read(source/"reference-29654", "proxy", dict(states=states), len(states))
    archive = source/"support-29643"
    meta = json.loads((archive/"manifest.json").read_text())
    path = archive/"errors.npz"
    if (sha(path) != meta["sha256"] or meta["states"] != states
            or meta["controls"] != list(CONTROLS) or meta["layouts"] != list(LAYOUTS)
            or meta["arms"] != [-1, 1] or meta["metrics"][0] != "point"):
        raise ValueError("incompatible proxy measurements")
    with np.load(path, allow_pickle=False) as data:
        raw = data["errors"][..., 0]
    if raw.shape != (len(states), len(CONTROLS), len(LAYOUTS), WIDTH):
        raise ValueError("wrong dimensions")
    banks = dict(unaligned=raw.reshape(len(states), len(CONTROLS), -1),
                 scale_fitted=losses(pred, truth)["point"])
    return {name: [paired_summary(bank, states, *pair) for pair in PAIRS]
            for name, bank in banks.items()}


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), allow_nan=False, indent=2))
