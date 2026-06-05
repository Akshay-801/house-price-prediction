# House Price Prediction

This project builds a basic regression model for the provided `Housing.csv` dataset.

## Files

- `Housing.csv` - dataset containing house features and target price.
- `house_price_model.py` - training script with preprocessing, model building, and evaluation.
- `requirements.txt` - Python dependencies.
- `.gitignore` - ignores generated artifacts.

## Setup

1. Create a virtual environment:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

## Train the model

Run the training script to fit the model and save it to `house_price_model.joblib`:

```powershell
python house_price_model.py
```

The script prints evaluation metrics for the test split.

## Predict with the saved model

Use the saved pipeline to predict new samples:

```python
from house_price_model import load_model, predict_price

model = load_model()

sample = {
    "area": 7500,
    "bedrooms": 4,
    "bathrooms": 2,
    "stories": 2,
    "mainroad": "yes",
    "guestroom": "no",
    "basement": "yes",
    "hotwaterheating": "no",
    "airconditioning": "yes",
    "parking": 2,
    "prefarea": "yes",
    "furnishingstatus": "furnished",
}

print(predict_price(model, sample))
```

## Web prediction interface

A lightweight Flask website is available in `app.py`.

Run it with:

```powershell
python app.py
```

Then open `http://127.0.0.1:5000` in your browser.

The web app loads the saved model, accepts house inputs, and displays the predicted price.

## Output

<img width="1917" height="1198" alt="Screenshot 2026-06-05 215855" src="https://github.com/user-attachments/assets/dacde5d9-59d6-4a64-ac12-97b689345f43" />

## Notes

- The model uses `RandomForestRegressor` with a preprocessing pipeline for numeric and categorical features.
- The dataset columns used are: `area`, `bedrooms`, `bathrooms`, `stories`, `mainroad`, `guestroom`, `basement`, `hotwaterheating`, `airconditioning`, `parking`, `prefarea`, `furnishingstatus`.
