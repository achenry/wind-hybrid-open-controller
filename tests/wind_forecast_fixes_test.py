"""Tests for the fixes on branch fix/critical-forecasting-bugs.

SVR (wind_forecast_base._get_output_data / prepare_data):
  * windows never span two continuity groups;
  * the input/output scalers are fitted on the TRAIN split only and reused (not refitted)
    for val, so the scaler saved next to the model is the train scaler.
MLForecast:
  * test-time (de)normalization follows how the training data was prepared
    (dataset.normalize, TACTiS always un-normalized), not the model's internal `scaling`.

Run with:  python -m pytest tests/wind_forecast_fixes_test.py -q
(requires wind-forecasting and pytorch-transformer-ts on PYTHONPATH, as on Kestrel)
"""
import pickle
from collections import defaultdict

import numpy as np
import pandas as pd
import polars as pl
import pytest
from sklearn.preprocessing import StandardScaler

from whoc.wind_forecast.svr_forecast import SVRForecast
from whoc.wind_forecast.ml_forecast import uses_external_normalization

N_CONTEXT = 3
TIDS = ["wt001", "wt002"]


def _make_svr(tmp_path):
    """SVRForecast with only the attributes the data-preparation code needs
    (skips __post_init__, which needs FLORIS and trained models)."""
    svr = object.__new__(SVRForecast)
    svr.model_save_dir = str(tmp_path)
    svr.study_name = "tuning_svr_test"
    svr.turbine_signature = "wt\\d+"
    svr.tid2idx_mapping = {tid: i for i, tid in enumerate(TIDS)}
    svr.idx2tid_mapping = {i: tid for tid, i in svr.tid2idx_mapping.items()}
    svr.n_turbines = len(TIDS)
    svr.measurement_layout = np.array([[0.0, 0.0], [500.0, 0.0]])
    svr.cluster_turbines = [list(range(len(TIDS)))] * len(TIDS)
    svr.dataset_hparams = {"n_neighboring_turbines": 2}
    svr.outputs = ["ws_horz_wt001"]
    svr.n_prediction_interval = 1
    svr.n_prediction = 1
    svr.n_context = N_CONTEXT
    svr.measurements_timedelta = pd.Timedelta(seconds=60)
    svr.context_timedelta = N_CONTEXT * svr.measurements_timedelta
    svr.prediction_timedelta = pd.Timedelta(seconds=60)
    svr.scaler_input = defaultdict(StandardScaler)
    svr.scaler_output = defaultdict(StandardScaler)
    return svr


def _group(cg, values, offset):
    n = len(values)
    return pl.DataFrame(
        {
            "time": pl.datetime_range(pl.datetime(2024, 1, 1 + cg), pl.datetime(2024, 1, 1 + cg)
                                      + pl.duration(minutes=n - 1), "1m", eager=True),
            "continuity_group": [cg] * n,
            "ws_horz_wt001": np.asarray(values, dtype=float) + offset,
            "ws_horz_wt002": np.asarray(values, dtype=float) + offset + 0.5,
        }
    )


def test_svr_windows_stay_within_continuity_groups(tmp_path):
    svr = _make_svr(tmp_path)
    # group A: 0..9 (+0), group B: 0..7 (+1000) -> any window mixing them is detectable
    groups = [_group(0, np.arange(10), 0.0), _group(1, np.arange(8), 1000.0)]
    X, y = svr._get_output_data(output="ws_horz_wt001", reload=True, split="train",
                                measurements=groups, scale=False,
                                dataset_hparams=svr.dataset_hparams)
    expected_rows = (10 - N_CONTEXT) + (8 - N_CONTEXT)
    assert X.shape == (expected_rows, N_CONTEXT * len(TIDS))
    # within a group, the target is always the value right after the last context step
    last_ctx_wt001 = X[:, -len(TIDS)]  # last time step, first turbine (output turbine)
    np.testing.assert_allclose(y[:, 0], last_ctx_wt001 + 1)
    # no window has inputs from one group and a target from the other
    assert np.all((X < 500).all(axis=1) == (y[:, 0] < 500))


def test_svr_scaler_fitted_on_train_only(tmp_path):
    svr = _make_svr(tmp_path)
    rng = np.random.default_rng(0)
    train = [_group(0, rng.normal(8, 1, 50), 0.0)]
    val = [_group(1, rng.normal(20, 5, 50), 0.0)]  # very different distribution
    svr.prepare_data({"val": val, "train": train}, scale=True, reload=True,
                     multiprocessor=None, dataset_hparams=svr.dataset_hparams)

    suffix = "_n_neighboring_turbines2"
    with open(tmp_path / f"tuning_svr_test_scaler_output_ws_horz_wt001{suffix}_60.pkl", "rb") as f:
        saved_scaler = pickle.load(f)
    # the saved scaler must describe the TRAIN targets (mean ~8), not val (mean ~20)
    assert abs(saved_scaler.mean_[0] - 8) < 1

    X_tr, y_tr = svr._get_output_data(output="ws_horz_wt001", reload=False, split="train",
                                      dataset_hparams=svr.dataset_hparams)
    X_va, y_va = svr._get_output_data(output="ws_horz_wt001", reload=False, split="val",
                                      dataset_hparams=svr.dataset_hparams)
    # train is standardized by its own scaler; val is transformed with the train scaler,
    # so it is NOT zero-mean / unit-variance
    assert abs(float(np.mean(y_tr))) < 1e-4
    assert float(np.mean(y_va)) > 5


def test_svr_val_without_train_scaler_raises(tmp_path):
    svr = _make_svr(tmp_path)
    with pytest.raises(FileNotFoundError):
        svr._get_output_data(output="ws_horz_wt001", reload=True, split="val",
                             measurements=[_group(0, np.arange(10), 0.0)], scale=True,
                             dataset_hparams=svr.dataset_hparams)


@pytest.mark.parametrize(
    "model_key, normalize, expected",
    [
        ("informer", True, True),
        ("informer", False, False),   # previously normalized anyway (bug)
        ("autoformer", None, True),   # run_model.py default is normalize=True
        ("spacetimeformer", False, False),
        ("tactis", True, False),      # run_model.py forces raw data for TACTiS
        ("tactis", False, False),
    ],
)
def test_ml_external_normalization_matches_training(model_key, normalize, expected):
    dataset = {} if normalize is None else {"normalize": normalize}
    assert uses_external_normalization(model_key, {"dataset": dataset}) is expected
