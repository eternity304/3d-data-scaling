"""Measure the paired change in support benefit when the same frames lose detail."""

import json
import sys
from pathlib import Path

import numpy as np

from .detail_panel import FILTER, INPUTS, LAYOUTS, LOW_SIDE
from .drone_data import sha
from .omega_diagnostic import SIDE, WEIGHTS_SHA
from .reference_frozen import BATCH
from .reference_points import losses
from .reference_report import compare, read
from .support_panel import CONTROLS, WIDTH


def estimate(values: np.ndarray, draws: np.ndarray) -> dict:
    if values.shape != (draws.shape[1],) or not np.isfinite(values).all():
        raise ValueError("expected one finite difference per layout")
    ci = np.quantile(values[draws].mean(1), [.025, .975])
    return dict(mean=float(values.mean()), ci=ci.tolist(), positive=int((values > 0).sum()),
                by_layout=values.tolist())


def contrast(error: np.ndarray, plane: np.ndarray, draws: np.ndarray) -> dict:
    """Axes are input, support condition and layout. Positive favors native."""
    if error.shape != (2, len(CONTROLS), draws.shape[1]) or plane.shape != error.shape[2:]:
        raise ValueError("incompatible layout panel")
    cost = error[1]-error[0]
    change = {c: estimate(cost[i], draws) for i, c in enumerate(CONTROLS)}
    # Native (control - intact) minus degraded (control - intact).
    interaction = {c: estimate(cost[0]-cost[i], draws)
                   for i, c in enumerate(CONTROLS[1:], start=1)}
    against_plane = {name: estimate(plane-error[i, 0], draws) for i, name in enumerate(INPUTS)}
    return dict(degraded_minus_native=change, native_gain_minus_degraded=interaction,
                plane_minus_intact=against_plane)


def report(root: Path) -> dict:
    manifest = root/"panel.json"
    info = json.loads(manifest.read_text())
    required = dict(checkpoint=WEIGHTS_SHA, layouts=list(LAYOUTS), side=SIDE, low_side=LOW_SIDE,
                    inputs=list(INPUTS), controls=list(CONTROLS), filter=FILTER)
    if any(info[k] != v for k, v in required.items()):
        raise ValueError("incompatible source or resize settings")
    expected = dict(inputs=list(INPUTS), checkpoint=WEIGHTS_SHA, panel=sha(manifest), batch=BATCH)
    pred, truth = read(root, "frozen", expected, len(INPUTS), layouts=LAYOUTS)
    n = len(LAYOUTS)
    draws = np.random.default_rng(881501).integers(n, size=(5000, n))
    groups = {name: compare(pred[i:i+1], truth, ["release"], draws)
              for i, name in enumerate(INPUTS)}
    values = losses(pred, truth)
    plane = losses(np.ones_like(pred[0, 0]), truth)["point"].reshape(n, WIDTH).mean(1)
    effects = {}
    for key in ("point", "true_focal"):
        error = values[key].reshape(2, len(CONTROLS), n, WIDTH).mean(-1)
        effects[key] = contrast(error, plane, draws)
    main = effects["point"]["native_gain_minus_degraded"]["repeat"]
    return dict(primary_positive=main["ci"][0] > 0, plane_error=float(plane.mean()),
                groups=groups, effects=effects)


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), allow_nan=False, indent=2))
