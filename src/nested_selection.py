"""Frozen candidate comparison using nested guest/scaffold group validation."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut

import data_contract as original
from enhanced_model import build_enhanced_model as build_model
from optimized_model import NUMERIC

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "outputs" / "optimization_20261003"
ALPHAS = (0.1, 1.0, 10.0, 100.0)
FAMILIES = ("host_mean", "mw", "additive", "interaction")
CANDIDATES = [(family, alpha) for family in FAMILIES for alpha in ((None,) if family == "host_mean" else ALPHAS)]
PROTOCOL_NAME = "native_cd_nested_local_optimization_20261003_v1"
FAMILIES = (*FAMILIES, "shape_interaction", "fingerprint_kernel")
CANDIDATES += [(f,a) for f in FAMILIES[-2:] for a in (1.,10.,100.)]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def grouped_splits(frame, field, *, outer=False):
    groups = frame[field].to_numpy()
    splitter = LeaveOneGroupOut() if outer else GroupKFold(n_splits=min(4, len(set(groups))))
    for train, test in splitter.split(frame, groups=groups):
        if set(frame.iloc[train].guest_id) & set(frame.iloc[test].guest_id):
            raise AssertionError("Guest leakage")
        if set(groups[train]) & set(groups[test]):
            raise AssertionError("Group leakage")
        yield train, test


def inner_predictions(train, field):
    predictions = np.full((len(CANDIDATES), len(train)), np.nan)
    y = train[original.TARGET].to_numpy()
    for a, b in grouped_splits(train, field):
        for i, (family, alpha) in enumerate(CANDIDATES):
            fitted = build_model(family, alpha).fit(train.iloc[a], y[a])
            predictions[i, b] = fitted.predict(train.iloc[b])
    assert np.isfinite(predictions).all()
    loss = np.mean(np.abs(predictions - y[None, :]), axis=1)
    return loss


def lowest(loss, indices=None):
    indices = list(range(len(loss))) if indices is None else indices
    minimum = min(loss[i] for i in indices)
    return next(i for i in indices if loss[i] <= minimum + 1e-12)


def scores(frame, prediction):
    y = frame.actual.to_numpy()
    p = frame[prediction].to_numpy()
    actual_best = frame.loc[frame.groupby("guest_id").actual.idxmin()].set_index("guest_id").cd_type
    predicted_best = frame.loc[frame.groupby("guest_id")[prediction].idxmin()].set_index("guest_id").cd_type
    actual_pivot=frame.pivot(index="guest_id",columns="cd_type",values="actual")
    predicted_pivot=frame.pivot(index="guest_id",columns="cd_type",values=prediction)
    contrasts={f"{h}-{reference}":float(np.mean(abs((predicted_pivot[h]-predicted_pivot[reference])-(actual_pivot[h]-actual_pivot[reference]))))
        for h,reference in [("beta","alpha"),("gamma","alpha"),("gamma","beta")]}
    return dict(mae=float(mean_absolute_error(y, p)), rmse=float(np.sqrt(mean_squared_error(y, p))),
        r2=float(r2_score(y, p)), best_host_accuracy=float((actual_best == predicted_best).mean()),
        per_host_mae={h: float(np.mean(abs(part.actual - part[prediction]))) for h, part in frame.groupby("cd_type")},
        pairwise_cd_gap_mae=contrasts)


def nested_evaluate(data, field):
    result = data[["pair_id", "guest_id", "scaffold", "cd_type"]].copy()
    result["actual"] = data[original.TARGET].to_numpy()
    for column in [*FAMILIES, "nested_selected"]:
        result[column] = np.nan
    folds = []
    for k, (a, b) in enumerate(grouped_splits(data, field, outer=True), 1):
        train, test = data.iloc[a].reset_index(drop=True), data.iloc[b]
        y = train[original.TARGET].to_numpy()
        loss = inner_predictions(train, field)
        choices = {f: lowest(loss, [i for i, candidate in enumerate(CANDIDATES) if candidate[0] == f]) for f in FAMILIES}
        selected = lowest(loss)
        fitted = {}
        for i in set([*choices.values(), selected]):
            family, alpha = CANDIDATES[i]
            fitted[i] = build_model(family, alpha).fit(train, y).predict(test)
        for family, i in choices.items():
            result.loc[b, family] = fitted[i]
        result.loc[b, "nested_selected"] = fitted[selected]
        selected_family, selected_alpha = CANDIDATES[selected]
        held_out = str(test[field].iloc[0])
        folds.append(dict(outer_group=held_out, train_guests=train.guest_id.nunique(), test_guests=test.guest_id.nunique(),
            selected_family=selected_family, selected_alpha=selected_alpha,
            inner_candidate_mae=[dict(family=f, alpha=alpha, mae=float(loss[i])) for i, (f, alpha) in enumerate(CANDIDATES)],
            family_selected_alpha={f: CANDIDATES[i][1] for f, i in choices.items()}))
        print(f"{field} fold{k}: held {held_out}; inner selected {selected_family}, alpha={selected_alpha}", flush=True)
    assert np.isfinite(result[["actual", *FAMILIES, "nested_selected"]]).all().all()
    return result, folds

