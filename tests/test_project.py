"""Run from the project folder with: python -m pytest"""
import pickle
import sys
from pathlib import Path

import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import StratifiedShuffleSplit
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from house_price import FEATURES, TARGET, build_pipeline  # noqa: E402


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(ROOT / "Housing.csv")


@pytest.fixture(scope="module")
def saved():
    with open(ROOT / "linear_regression_model.pkl", "rb") as f:
        return pickle.load(f)


@pytest.fixture
def app():
    return AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60).run()


def split(df):
    X, y = df[FEATURES], df[TARGET]
    train, test = next(
        StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(X, X["hotwaterheating"])
    )
    return X.iloc[train], X.iloc[test], y.iloc[train], y.iloc[test]


def test_saved_scores_are_real(df, saved):
    _, x_test, _, y_test = split(df)
    r2 = r2_score(y_test, saved["model"].predict(x_test))
    assert r2 == pytest.approx(saved["metrics"]["r2"])
    assert r2 == pytest.approx(0.7026, abs=1e-3)


def test_saved_model_matches_a_fresh_fit(df, saved):
    x_train, x_test, y_train, _ = split(df)
    fresh = build_pipeline(("model", LinearRegression())).fit(x_train, y_train)
    assert saved["model"].predict(x_test) == pytest.approx(fresh.predict(x_test))


def test_area_cap_is_learned_from_training_data_only(df, saved):
    x_train, *_ = split(df)
    q1, q3 = x_train["area"].quantile([0.25, 0.75])
    capper = saved["model"].named_steps["prepare"].named_transformers_["area"]
    assert capper.upper_["area"] == pytest.approx(q3 + 1.5 * (q3 - q1))


def test_unknown_category_is_rejected(df, saved):
    house = df[FEATURES].head(1).assign(mainroad="maybe")
    with pytest.raises(ValueError):
        saved["model"].predict(house)


def test_app_prediction_matches_model(app, saved):
    app.button[0].click().run()
    assert not app.exception
    typical = pd.DataFrame(
        [[4600, 3, 1, 2, 0, "yes", "no", "no", "no", "no", "no", "semi-furnished"]], columns=FEATURES
    )
    assert f"{saved['model'].predict(typical)[0]:,.0f}" in app.success[0].value
    assert not app.info


def test_app_says_when_area_is_capped(app):
    app.number_input[0].set_value(16200).run()
    app.button[0].click().run()
    assert not app.exception
    assert "treats any area above" in app.info[0].value


def test_app_limits_match_the_data(app, df):
    for box, column in zip(app.number_input, ["area", "bedrooms", "bathrooms", "stories", "parking"]):
        assert (box.min, box.max) == (df[column].min(), df[column].max())
