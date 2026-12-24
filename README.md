# Bank Customer Churn Predictor

Streamlit app for the ANN churn model (3 hidden layers, tuned with KerasTuner) trained on the Bank Customers dataset.

## Files

| File | Purpose |
|---|---|
| `app.py` | The Streamlit app |
| `requirements.txt` | Packages installed on Streamlit Community Cloud |
| `churn_model.keras` | Trained model (you create this, see below) |
| `scaler_params.npz` | Mean and scale of the StandardScaler (you create this) |
| `feature_cols.json` | Column order used in training (you create this) |

## Create the three model files

Run this as a new cell at the end of `ANN_Bank_Churn.ipynb`, in the same session where the notebook already ran (Colab or local):

```python
import json
import numpy as np

best_model_tuner.save('churn_model.keras')                       # the tuned model evaluated in Step 8
np.savez('scaler_params.npz', mean=scaler.mean_, scale=scaler.scale_)
with open('feature_cols.json', 'w') as f:
    json.dump(list(X.columns), f)

print(list(X.columns))

# Colab only: download the files to your computer
from google.colab import files
for name in ['churn_model.keras', 'scaler_params.npz', 'feature_cols.json']:
    files.download(name)
```

The printed columns should be:
`CreditScore, Gender, Age, Tenure, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary, Balance, Geography_Germany, Geography_Spain`

Put the three downloaded files in the same folder as `app.py`.

## Run locally (optional)

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push this folder to its own GitHub repository (the three model files included).
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **Create app**, choose the repository, branch `main`, main file path `app.py`.
4. Click **Deploy**.
