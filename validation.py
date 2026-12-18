"""Expanding-window test of whether volume adds information about direction."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TEST_YEARS = (2014, 2015, 2016)
PRICE = ["intraday", "range_pct", "prior_move"]
FEATURES = {
    "price_only": PRICE,
    "with_volume": PRICE + ["log1p_rel_volume", "volume_ge_2x"],
}


def _scores(y, predictions):
    """Report accuracy and AUC as fractions. Positive changes favor adding volume."""
    out = {"n": len(y), "up_rate": float(y.mean())}
    both_classes = y.min() != y.max()
    for name, prob in predictions.items():
        out[name] = {
            "accuracy": float(((prob >= 0.5) == y).mean()),
            "auc": float(roc_auc_score(y, prob)) if both_classes else None,
            "brier": float(np.mean((prob - y) ** 2)),
        }
    base, extended = out["price_only"], out["with_volume"]
    out["lift"] = {
        "accuracy_pp": 100 * (extended["accuracy"] - base["accuracy"]),
        "auc": extended["auc"] - base["auc"] if both_classes else None,
        "brier_reduction": base["brier"] - extended["brier"],
    }
    return out


def evaluate(df):
    """Predict a positive next-session open-to-close return. Flat days count as non-up.

    Input rows are eligible ticker-days with predictors observable at the signal
    close. Folds use the date the outcome becomes known, keeping entire sessions
    together. Every test prediction comes from a model fixed for that year.
    """
    columns = ["date", "next_date", "symbol", "next_return", "rel_volume", *PRICE]
    data = df[columns].sort_values(["next_date", "symbol"], ignore_index=True)
    if not (data.date < data.next_date).all() or data.duplicated(["symbol", "next_date"]).any():
        raise ValueError("Expected one earlier signal per ticker and outcome date")
    if not np.isfinite(data[["next_return", "rel_volume", *PRICE]]).all().all() or (data.rel_volume < 0).any():
        raise ValueError("Expected finite returns, features and nonnegative relative volume")

    data["log1p_rel_volume"] = np.log1p(data.rel_volume)
    data["volume_ge_2x"] = (data.rel_volume >= 2).astype(float)
    y = (data.next_return > 0).to_numpy(dtype=int)
    dates = data.next_date
    years = dates.dt.year.to_numpy()
    folds, held_out = {}, []
    for year in TEST_YEARS:
        train = (years >= 2010) & (years < year)
        test = years == year
        if not test.any() or np.unique(y[train]).size != 2:
            raise ValueError(f"{year} needs test rows and both classes in its training window")

        # The training up rate supplies a constant probability for Brier scoring.
        # Thresholding it at 0.5 predicts the training majority on every test row.
        predictions = {"majority": np.full(test.sum(), y[train].mean())}
        for name, features in FEATURES.items():
            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(solver="lbfgs", C=1.0, max_iter=200, tol=1e-8),
            )
            model.fit(data.loc[train, features], y[train])
            predictions[name] = model.predict_proba(data.loc[test, features])[:, 1]

        folds[str(year)] = {
            "n_train": int(train.sum()),
            "train_end": dates[train].max().date().isoformat(),
            "test_start": dates[test].min().date().isoformat(),
            "test_end": dates[test].max().date().isoformat(),
            **_scores(y[test], predictions),
        }
        held_out.append(pd.DataFrame({"actual": y[test], **predictions}))

    # Pool predictions, not fold metrics. The constant baseline changes by year.
    pooled = pd.concat(held_out, ignore_index=True)
    actual = pooled.pop("actual")
    return {
        "test_years": list(TEST_YEARS),
        "features": FEATURES,
        "by_year": folds,
        "pooled": _scores(actual, pooled),
    }
