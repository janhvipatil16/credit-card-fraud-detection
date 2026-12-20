# Credit Card Fraud Detection

Fraud detection on the public ULB credit card dataset (284,807 transactions, only 0.17% fraud), served as a REST API with per-prediction explanations.

## Results (held-out test set, 20% stratified split)

| Model | PR-AUC | Recall | Precision |
|---|---|---|---|
| Logistic Regression (baseline) | 0.719 | 0.918 | 0.061 |
| XGBoost (class-weighted) | 0.863 | 0.878 | 0.711 |

At the 0.5 threshold, XGBoost catches 86 of 98 frauds with 35 false alarms. The baseline raises about 1,400 false alarms to catch a similar number of frauds.

## Approach

1. **Imbalance:** accuracy is meaningless here (always predicting "not fraud" gives 99.8%), so I evaluate with PR-AUC, precision and recall.
2. **Split:** stratified 80/20 so train and test keep the same fraud rate.
3. **Models:** logistic regression baseline, then XGBoost with `scale_pos_weight`.
4. **Threshold:** chosen by comparing total cost across thresholds, using assumed costs (missed fraud = 100, false alarm = 5).
5. **Explainability:** SHAP showed V14, V10 and V4 as the main drivers of fraud predictions.
6. **Serving:** FastAPI endpoint returns the fraud probability, the decision and the top 3 reasons.

## Run the API

```
pip install -r requirements.txt
python -m uvicorn app:app
```

Open http://127.0.0.1:8000/docs and try `POST /predict`. All 30 features (`Time`, `V1` to `V28`, `Amount`) are required. The response looks like:

```
{
  "fraud_probability": 0.9998,
  "is_fraud": true,
  "threshold": 0.5,
  "top_reasons": [{"feature": "V14", "pushes_toward": "fraud", "impact": 3.4}]
}
```

## Limitations

- The threshold was tuned on the test set, so results are slightly optimistic. A production setup would use a separate validation set.
- The test set has only 98 frauds, so small differences are noisy.
- Features V1 to V28 are anonymized (PCA), so explanations name features but not real-world meanings.
- `Time` is seconds since the dataset's first transaction and would be dropped or replaced in a real system.
- The cost values are assumptions, not real bank figures.

## Stack

Python, pandas, scikit-learn, XGBoost, SHAP, FastAPI
