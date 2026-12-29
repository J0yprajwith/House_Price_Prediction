"""Preprocessing and pipeline shared by the notebook and the Streamlit app.

Both import from here, so a house is prepared the same way in training and in the app.
"""
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

TARGET = "price"
AREA = ["area"]
COUNTS = ["bedrooms", "bathrooms", "stories", "parking"]
YES_NO = ["mainroad", "guestroom", "basement", "hotwaterheating", "airconditioning", "prefarea"]
FURNISHING = ["unfurnished", "semi-furnished", "furnished"]
FEATURES = AREA + COUNTS + YES_NO + ["furnishingstatus"]


class IQRCapper(BaseEstimator, TransformerMixin):
    """Cap values outside Q1 - 1.5*IQR and Q3 + 1.5*IQR, learned from training data only."""

    def fit(self, X, y=None):
        q1, q3 = X.quantile(0.25), X.quantile(0.75)
        self.lower_ = q1 - 1.5 * (q3 - q1)
        self.upper_ = q3 + 1.5 * (q3 - q1)
        return self

    def transform(self, X):
        return X.astype(float).clip(self.lower_, self.upper_, axis=1)

    def get_feature_names_out(self, input_features=None):
        return input_features


def build_pipeline(*steps):
    """Preprocessing followed by the given (name, estimator) steps."""
    prepare = ColumnTransformer(
        [
            ("area", IQRCapper(), AREA),
            ("counts", "passthrough", COUNTS),
            ("yes_no", OrdinalEncoder(categories=[["no", "yes"]] * len(YES_NO)), YES_NO),
            ("furnishing", OrdinalEncoder(categories=[FURNISHING]), ["furnishingstatus"]),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline([("prepare", prepare), *steps])
