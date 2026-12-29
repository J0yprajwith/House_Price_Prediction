# House Price Prediction

Predicts house prices from 12 features (area, bedrooms, air conditioning and so on) with linear regression, and serves the model in a small Streamlit app.

![The app showing a predicted price](docs/app.png)

## Results

The model explains about **two thirds of the variation in price**: R² averages **0.66** over 100 random train/test splits. On the single split below it scores 0.70, which is on the lucky side.

| Model | Cross-validated RMSE | Test RMSE | Test MAE | Test R² |
|---|---|---|---|---|
| Ridge (tuned) | 1,119,419 | 991,199 | 722,921 | 0.704 |
| **Linear regression (used)** | 1,121,663 | 993,619 | 730,847 | 0.703 |
| Lasso (tuned) | 1,121,721 | 993,550 | 730,397 | 0.703 |
| Random forest | 1,156,415 | 1,082,271 | 748,163 | 0.647 |
| Random forest (tuned) | 1,156,859 | 1,084,988 | 747,209 | 0.645 |
| Mean baseline | 1,868,730 | 1,824,694 | 1,429,611 | -0.003 |

Models were compared by 10-fold cross-validation on the training set. The three linear models are practically tied, so I kept the simplest. The random forests overfit.

> **Correction:** an earlier version of this notebook reported R² = 0.90. Its hand-written R² formula started from 1.2 instead of 1, which added 0.2 to every score. The correct value for that split is 0.70.

## Run it

You need Python 3.11 or newer. In PowerShell, from the project folder:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run streamlit_app.py
```

To run the notebook or the tests as well:

```powershell
pip install -r requirements-dev.txt
jupyter notebook
python -m pytest
```

Running the whole notebook recreates `linear_regression_model.pkl`.

## Files

| File | What it does |
|---|---|
| `house-price-prediction-using-linear-regression.ipynb` | Exploration, model comparison and error analysis |
| `house_price.py` | Preprocessing pipeline shared by the notebook and the app |
| `streamlit_app.py` | The app |
| `tests/` | Checks the saved scores, the preprocessing and the app |

## Limitations

- Only 545 houses, and no location or age, which matter a lot for price.
- Errors grow with price, and the most expensive houses tend to be underestimated.
- Areas above about 10,700 are treated as 10,700, because very few houses are that large.

The data is a housing dataset from Kaggle (`Housing.csv`).
