"""
Train an empirical recovery-time model:  hazard + asset  ->  days to reopen.

    features   local flood depth, distance to the flood, asset class,
               facility class, bridge indicator
    target     observed days from closure to reopening
    optional   observed capacity fraction while degraded

WHY THIS SCRIPT REFUSES TO RUN WITHOUT DATA
-------------------------------------------
The whole point of a learned recovery model is that the numbers come from
observation.  Fitting one to assumed or simulated durations would take the
modeller's assumptions, push them through a regressor, and hand them back
looking empirical -- which is worse than an honest lookup table, because
the assumption is now hidden.  So this script trains only on a real
labelled file, and stops with an explanatory message if there isn't one.

GETTING THE LABELS
------------------
Observed closure durations for road segments come from RITIS (Regional
Integrated Transportation Information System, CATT Lab / U. Maryland).  It
is the dataset this literature uses for closure duration, and it needs an
account:

    1. register at https://ritis.org/access  (free; research affiliation
       qualifies), or get added to an existing institutional account
    2. pull either
         - Event Query Tool: closure start and reopen timestamps, or
         - Probe Data Analytics: 15-minute segment speeds plus a
           reference speed, over the event window
    3. run  scripts/ingest_ritis.py  to turn that into durations
    4. join those to hazard exposure to make the training file below

EXPECTED TRAINING FILE
----------------------
    data_raw/recovery/recovery_training.csv

    depth_m              modelled or observed flood depth at the asset
    distance_to_flood_m  distance to the flood extent (0 if inside it)
    asset_class          rail_embankment | rail_bridge | road_link | ...
    facility_class       optional free text (interstate, arterial, ...)
    is_bridge            0/1
    recovery_days        TARGET: observed days closed
    capacity_fraction    optional TARGET: mean capacity while degraded

Usage
    python3 scripts/train_recovery_model.py
    python3 scripts/train_recovery_model.py --template   # write a
                                                            # blank file
Outputs
    outputs/recovery_model/  metrics, feature importances, model.joblib
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from lib import config as C

TRAINING_FILE = C.RECOVERY_DIR / "recovery_training.csv"
OUT_DIR = C.OUTPUTS / "recovery_model"

# Below this many observations a flexible model will fit noise and report a
# flattering in-sample score.  The literature on rail flood outages is thin
# enough that this is a live risk, not a formality.
MIN_SAMPLES = 40
MIN_SAMPLES_PER_CLASS = 8

FEATURES_NUM = ["depth_m", "distance_to_flood_m", "is_bridge"]
FEATURES_CAT = ["asset_class", "facility_class"]


def write_template():
    OUT = TRAINING_FILE
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        columns=FEATURES_NUM + FEATURES_CAT
        + ["recovery_days", "capacity_fraction", "source_event", "notes"]
    ).to_csv(OUT, index=False)
    print(f"Wrote empty training template: {OUT}")
    print("Fill it with observed closures, then re-run this script.")


def load_training():
    if not TRAINING_FILE.exists():
        print("=" * 70)
        print("NO TRAINING DATA -- NOTHING WAS TRAINED")
        print("=" * 70)
        print(f"\nExpected: {TRAINING_FILE}\n")
        print("This script will not fabricate recovery observations. Without")
        print("real labels, a fitted model would only re-express assumptions")
        print("as if they were measurements.\n")
        print("To get labels:")
        print("  1. RITIS account            https://ritis.org/access")
        print("  2. pull closure timestamps or 15-min probe speeds")
        print("  3. python3 scripts/ingest_ritis.py --speeds <export.csv>")
        print("  4. join to hazard exposure -> recovery_training.csv")
        print("\nRun with --template to write the empty file with the right")
        print("columns.\n")
        print("Until then the model uses the documented lookup tables in")
        print("data_raw/recovery/, and every run states which source it used.")
        return None

    d = pd.read_csv(TRAINING_FILE)
    if "recovery_days" not in d.columns:
        raise SystemExit("training file has no 'recovery_days' column")
    d = d[pd.to_numeric(d["recovery_days"], errors="coerce").notna()]
    d["recovery_days"] = d["recovery_days"].astype(float)
    return d[d["recovery_days"] > 0]


def train(d: pd.DataFrame):
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.dummy import DummyRegressor
    from sklearn.metrics import mean_absolute_error, r2_score
    from sklearn.model_selection import KFold, cross_val_predict
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    n = len(d)
    print(f"\n{n} labelled observations")
    if n < MIN_SAMPLES:
        print(f"\nSTOPPING: fewer than {MIN_SAMPLES} observations.")
        print("A flexible regressor on this little data will look accurate")
        print("in-sample and generalise badly. With a sample this small, a")
        print("parametric fit or the existing lookup table is the honest")
        print("choice -- see the limitations note in REPORT.md.")
        return None

    by_class = d["asset_class"].value_counts()
    thin = by_class[by_class < MIN_SAMPLES_PER_CLASS]
    if len(thin):
        print(f"\nWARNING: thin asset classes (will be poorly estimated):")
        for k, v in thin.items():
            print(f"  {k}: {v} observations")

    num = [c for c in FEATURES_NUM if c in d.columns]
    cat = [c for c in FEATURES_CAT if c in d.columns]
    X = d[num + cat].copy()
    for c in cat:
        X[c] = X[c].fillna("unknown").astype(str)
    for c in num:
        X[c] = pd.to_numeric(X[c], errors="coerce").fillna(0.0)
    y = d["recovery_days"].to_numpy()

    pipe = Pipeline([
        ("prep", ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
        ], remainder="passthrough")),
        ("model", GradientBoostingRegressor(random_state=0)),
    ])

    cv = KFold(n_splits=min(5, n // 8), shuffle=True, random_state=0)
    pred = cross_val_predict(pipe, X, y, cv=cv)

    # A model that cannot beat "always predict the mean" is not a model.
    base = cross_val_predict(DummyRegressor(strategy="mean"), X, y, cv=cv)

    metrics = {
        "n": int(n),
        "cv_mae_days": float(mean_absolute_error(y, pred)),
        "cv_r2": float(r2_score(y, pred)),
        "baseline_mae_days": float(mean_absolute_error(y, base)),
        "baseline_r2": float(r2_score(y, base)),
        "median_observed_days": float(np.median(y)),
    }
    metrics["beats_baseline"] = bool(
        metrics["cv_mae_days"] < metrics["baseline_mae_days"]
    )

    print("\nCross-validated performance (out of sample):")
    print(f"  MAE            {metrics['cv_mae_days']:.2f} days")
    print(f"  R^2            {metrics['cv_r2']:.3f}")
    print(f"  mean-only MAE  {metrics['baseline_mae_days']:.2f} days")
    if not metrics["beats_baseline"]:
        print("\n  The model does NOT beat predicting the mean. Report the")
        print("  lookup table instead; a model that loses to its own mean")
        print("  adds complexity and no information.")

    pipe.fit(X, y)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        import joblib
        joblib.dump(pipe, OUT_DIR / "recovery_model.joblib")
    except Exception as exc:                                # noqa: BLE001
        print(f"  (model not saved: {exc})")

    names = pipe.named_steps["prep"].get_feature_names_out()
    imp = pipe.named_steps["model"].feature_importances_
    fi = pd.DataFrame({"feature": names, "importance": imp})
    fi = fi.sort_values("importance", ascending=False)
    fi.to_csv(OUT_DIR / "feature_importance.csv", index=False)
    print("\nFeature importance:")
    print(fi.head(10).to_string(index=False))

    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    pd.DataFrame({"observed": y, "predicted_cv": pred}).to_csv(
        OUT_DIR / "cv_predictions.csv", index=False
    )
    print(f"\nWritten to {OUT_DIR}")
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", action="store_true",
                    help="write an empty training file with the right columns")
    args = ap.parse_args()

    if args.template:
        write_template()
        return

    d = load_training()
    if d is None:
        return
    train(d)


if __name__ == "__main__":
    main()
