"""Model registry.

Every model is a function with the same signature:

    fit_predict(train, val, test, features, target) -> (train_pred, val_pred, test_pred)

Adding a model means writing one function and decorating it. Nothing in the
training loop, the notebooks, or the pipeline changes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor

from . import config

MODELS: dict = {}


def register(name: str):
    def decorator(fn):
        MODELS[name] = fn
        return fn
    return decorator


# ---------------------------------------------------------------------------
# Baseline
# ---------------------------------------------------------------------------

@register("7-Day Rolling Sum Baseline")
def _baseline(train, val, test, features, target):
    """Predict the next X days as the sum of the previous 7.

    Uses no features and requires no fitting — the reference every model
    has to beat to justify its complexity.
    """
    return (
        train["rolling_sum_7"].to_numpy(),
        val["rolling_sum_7"].to_numpy(),
        test["rolling_sum_7"].to_numpy(),
    )


# ---------------------------------------------------------------------------
# Classical models
# ---------------------------------------------------------------------------

def _sklearn_fit_predict(model, train, val, test, features, target):
    model.fit(train[features], train[target])
    return (
        model.predict(train[features]),
        model.predict(val[features]),
        model.predict(test[features]),
    )


@register("Linear Regression")
def _linreg(train, val, test, features, target):
    return _sklearn_fit_predict(
        LinearRegression(), train, val, test, features, target
    )


@register("Random Forest")
def _rf(train, val, test, features, target):
    return _sklearn_fit_predict(
        RandomForestRegressor(
            n_estimators=200, random_state=config.RANDOM_STATE, n_jobs=-1
        ),
        train, val, test, features, target,
    )


@register("XGBoost")
def _xgb(train, val, test, features, target):
    return _sklearn_fit_predict(
        XGBRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=6,
            random_state=config.RANDOM_STATE,
            verbosity=0,
        ),
        train, val, test, features, target,
    )


# ---------------------------------------------------------------------------
# LightGBM — gradient boosting, same feature interface as RF/XGBoost
# ---------------------------------------------------------------------------

@register("LightGBM")
def _lgbm(train, val, test, features, target):
    """LightGBM regressor with the same hyperparameter profile as XGBoost.

    Often faster and sometimes more accurate on tabular data with many
    correlated features. Registered by default — requires lightgbm.
    """
    try:
        from lightgbm import LGBMRegressor
    except ImportError:
        raise ImportError("LightGBM not installed. Run: pip install lightgbm")
    return _sklearn_fit_predict(
        LGBMRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=6,
            num_leaves=31,
            random_state=config.RANDOM_STATE,
            verbose=-1,
        ),
        train, val, test, features, target,
    )


# ---------------------------------------------------------------------------
# Croston — intermittent-demand time series model
#
# Designed for series with many zero observations (e.g. Jewellery - Earrings
# with ~60 % zero-demand days). Fits on the sorted training target values
# and predicts a constant out-of-sample demand rate.
# ---------------------------------------------------------------------------

@register("Croston")
def _croston(train, val, test, features, target):
    """Croston's optimised method for intermittent demand.

    Decomposes the demand series into demand-occurrence frequency and
    demand-size components, each smoothed with exponential smoothing.
    Predictions are a single constant (the estimated demand rate) for all
    future dates — Croston has no time-varying component beyond the fitted
    mean.

    Training rows are sorted chronologically before fitting.  In-sample
    predictions use Croston's rolling one-step-ahead estimates.
    """
    try:
        from statsforecast.models import CrostonOptimized
    except ImportError:
        raise ImportError(
            "statsforecast not installed. Run: pip install statsforecast"
        )
    import warnings

    # Sort by date: Croston requires a temporal sequence.
    train_sorted = train.sort_values("Date").reset_index(drop=True)
    y_train = train_sorted[target].to_numpy(dtype=float)

    model = CrostonOptimized()
    fitted = model.fit(y_train)

    # In-sample rolling one-step-ahead estimates.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        in_sample = fitted.predict_in_sample()["fitted"]

    # First observation has no prior — backfill with first valid value.
    first_valid = in_sample[~np.isnan(in_sample)]
    fallback = float(first_valid[0]) if len(first_valid) else 0.0
    in_sample = np.where(np.isnan(in_sample), fallback, in_sample)

    # Map sorted in-sample values back to the original (possibly shuffled)
    # row order in train.
    date_to_pred = dict(zip(train_sorted["Date"], in_sample))
    train_pred = np.array([
        date_to_pred.get(d, fallback) for d in train["Date"]
    ])

    # Out-of-sample: constant for all val and test rows.
    constant = float(fitted.predict(h=1)["mean"][0])
    val_pred  = np.full(len(val),  constant)
    test_pred = np.full(len(test), constant)

    return (
        np.maximum(train_pred, 0.0),
        np.maximum(val_pred,   0.0),
        np.maximum(test_pred,  0.0),
    )


# ---------------------------------------------------------------------------
# TabFM — zero-shot tabular foundation model (Google Research)
#
# Registered only if the library imports and the weights load, so the rest
# of the project runs unchanged on a machine without it.
# ---------------------------------------------------------------------------

TABFM_MODEL = None
TABFM_AVAILABLE = False


def enable_tabfm(backend: str = "pytorch", max_context_rows: int = 2048,
                 n_estimators: int = 4) -> bool:
    """Load TabFM weights once and register it as a model.

    Call this explicitly from a notebook — loading downloads weights and is
    slow, so it should not happen on import.
    """
    global TABFM_MODEL, TABFM_AVAILABLE

    try:
        from tabfm import TabFMRegressor

        if backend == "pytorch":
            from tabfm import tabfm_v1_0_0_pytorch as tabfm_v1
        else:
            from tabfm import tabfm_v1_0_0_jax as tabfm_v1

        TABFM_MODEL = tabfm_v1.load()
    except Exception as exc:
        print(f"TabFM unavailable ({type(exc).__name__}: {exc})")
        return False

    def _prep(df, features):
        Xd = df[features].copy()
        for c in config.CATEGORICAL_FEATURES:
            if c in Xd.columns:
                Xd[c] = Xd[c].astype(str)
        return Xd

    @register("TabFM")
    def _tabfm(train, val, test, features, target):
        # TabFM does not train weights: .fit() stores the training rows as
        # context and .predict() runs one forward pass. The whole training
        # set must therefore fit inside the context window — the library
        # default of 100 rows would silently sample away most of it.
        if len(train) > max_context_rows:
            print(
                f"    [TabFM] {len(train)} training rows exceed "
                f"max_context_rows={max_context_rows}; context sampled."
            )
        reg = TabFMRegressor(
            model=TABFM_MODEL,
            max_num_rows=max_context_rows,
            n_estimators=n_estimators,
        )
        reg.fit(_prep(train, features), train[target])
        return (
            reg.predict(_prep(train, features)),
            reg.predict(_prep(val, features)),
            reg.predict(_prep(test, features)),
        )

    TABFM_AVAILABLE = True
    print("TabFM registered.")
    return True


# ---------------------------------------------------------------------------
# Prophet — additive time series model (trend + seasonality + holidays)
#
# Like TabFM, registration is opt-in: fitting Prophet is slow (~30 s per
# category on CPU) and the library is optional.  Call enable_prophet() once
# at the top of a notebook before running the pipeline.
# ---------------------------------------------------------------------------

PROPHET_AVAILABLE = False

# Holidays DataFrame built once, reused by every Prophet fit.
_PROPHET_HOLIDAYS = pd.DataFrame({
    "ds":            pd.to_datetime(sorted(config.HOLIDAY_DATES)),
    "holiday":       "uk_bank_holiday",
    "lower_window":  0,
    "upper_window":  1,
})


def enable_prophet() -> bool:
    """Register Prophet as a model.

    Prophet decomposes the target series into trend, weekly seasonality,
    yearly seasonality, and holiday effects. It can predict at any date —
    including dates interleaved with the training set — which makes it
    compatible with the stratified block split.

    Call once per session; repeated calls re-register (harmless).
    """
    global PROPHET_AVAILABLE

    try:
        from prophet import Prophet  # noqa: F401 — just verify availability
    except ImportError:
        print("Prophet unavailable (pip install prophet)")
        return False

    import logging
    logging.getLogger("prophet").setLevel(logging.WARNING)
    logging.getLogger("cmdstanpy").setLevel(logging.WARNING)

    @register("Prophet")
    def _prophet(train, val, test, features, target):
        from prophet import Prophet

        df_train = (
            train[["Date", target]]
            .rename(columns={"Date": "ds", target: "y"})
            .copy()
        )

        model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False,
            holidays=_PROPHET_HOLIDAYS,
            interval_width=0.80,
        )
        model.fit(df_train)

        def _predict(df):
            future = pd.DataFrame({"ds": pd.to_datetime(df["Date"].values)})
            yhat = model.predict(future)["yhat"].to_numpy()
            return np.maximum(yhat, 0.0)

        return _predict(train), _predict(val), _predict(test)

    PROPHET_AVAILABLE = True
    print("Prophet registered.")
    return True


# ---------------------------------------------------------------------------

def model_names() -> list[str]:
    return list(MODELS)


# Models whose train-set metrics are not comparable to the others.
# TabFM predicts training rows that are literally inside its context, so its
# Train WAPE measures recall, not fit.  Croston's in-sample values are
# rolling estimates, not independent hold-out predictions, so training
# metrics overstate its performance.  Judge both on validation and test only.
NO_MEANINGFUL_TRAIN_METRIC = {
    "7-Day Rolling Sum Baseline",
    "TabFM",
    "Croston",
}
