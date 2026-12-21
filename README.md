# Credit Card Fraud Detector

Train a credit card fraud classifier in Jupyter and explore its predictions in Streamlit. The demo ships with an XGBoost model and two synthetic transactions, so it runs without the training dataset.

The model scored **0.800 average precision** on the latest 56,746 transactions in the benchmark. At the validation-selected review cutoff it flagged **49 of 74** known frauds, with **zero false alerts** in that test window. See the [held-out results](#measured-results) for counts and the logistic regression baseline.

## Run the demo locally

Clone the repository and create an isolated environment with Python 3.13.

```bash
git clone https://github.com/sumitadhikari7/Card-Fraud-Detector.git
cd Card-Fraud-Detector
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

In Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`.

Open [localhost on port 8501](http://localhost:8501).

- In **Examples**, switch between **Routine purchase** and **Unusual component pattern** to see a score below the cutoff and a score flagged for review.
- In **Batch CSV**, download the example file, upload it, and download the scored results.
- In **Model performance**, inspect the precision–recall curve, confusion matrix, and validation rankings.

## Score a CSV batch

Start with the example CSV in **Batch CSV**. The uploader accepts UTF-8 files up to 20 MB with a header and at least one transaction. Column names are case-sensitive and may appear in any order.

| Required columns | Expected values |
| --- | --- |
| `Time` | Non-negative elapsed seconds measured from the benchmark dataset's starting point |
| `V1`–`V28` | All 28 numeric PCA components in the same representation as the training data |
| `Amount` | Non-negative numeric transaction amount |

All model inputs must be finite. The app scores only the required columns and carries extra fields such as transaction IDs and `Class` through to the download. The output uses `Fraud score` for the model score and `Flagged` for whether the score meets the review cutoff. Use distinct names for any input columns you want to preserve alongside those results.

## Deploy to Streamlit Community Cloud

1. In your Streamlit Community Cloud workspace, create an app from an existing GitHub repository. [Community Cloud workspace](https://share.streamlit.io/)
2. Set the repository to `sumitadhikari7/Card-Fraud-Detector`, the branch to `main`, and the entrypoint to `app.py`.
3. In **Advanced settings**, select Python **3.13**, save, and deploy. Share the resulting `streamlit.app` URL. [Streamlit deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

The repository includes the pinned dependencies and model bundle required to serve the demo.

## Retrain the model

### Jupyter

1. Download and extract `creditcard.csv` from the Worldline and ULB Credit Card Fraud Detection dataset into the project folder. [Kaggle dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
2. Run `python -m pip install -r requirements.txt jupyter`, then `jupyter notebook`.
3. Open [model_train.ipynb](model_train.ipynb), select your Python 3.13 kernel, and run all cells. The notebook compares the candidates, displays the test results, and writes `fraud_detection_model.pkl` for the app. [data_cleaning.ipynb](data_cleaning.ipynb) shows the deduplication and data breakdown.

### Command line

With the project dependencies installed and `creditcard.csv` in the project folder, run the trainer.

```bash
python train.py --data creditcard.csv --jobs 4
```

Both training entry points use the same implementation and write the fitted pipeline, review cutoff, and evaluation report to `fraud_detection_model.pkl`. Use `--output path/to/model.pkl` with the command-line trainer to save a separate artifact.

## Training and validation

The pipeline removes 1,081 exact duplicates, sorts by elapsed time, and keeps transactions with equal timestamps in the same split. The approximate 60/20/20 split lets the holdout measure performance on later transactions.

| Window | Transactions | Known frauds | Used for |
| --- | ---: | ---: | --- |
| Train | 170,235 | 342 | Fit feature transformations and classifiers |
| Validation | 56,745 | 57 | Select the model by average precision and set its cutoff by fraud-class F1 |
| Test | 56,746 | 74 | Measure performance on the latest transactions |

The candidates are balanced logistic regression and six XGBoost configurations. XGBoost compares three feature sets with and without a positive-class weight. Each candidate uses the original training rows. The released model is the unweighted XGBoost candidate with engineered features and elapsed phase.

### Engineered features

Every candidate uses the 28 anonymized PCA components. The raw XGBoost candidates also use the original amount. The engineered variants replace that amount with two features and add three PCA deviation summaries.

| Feature | Calculation |
| --- | --- |
| Log amount | `log1p(Amount)` compresses large transaction amounts and handles zero |
| Zero amount | Binary indicator for `Amount == 0` |
| PCA deviations | Absolute deviations from the training medians, scaled by the training interquartile ranges and capped at 100. The model receives the maximum, the mean, and the count above 3. |
| Elapsed phase | Optional sine and cosine of the position within a 24-hour cycle measured from the first transaction |

The fitted transformations travel with the classifier in the exported pipeline and are applied automatically during scoring.

## Why precision and recall matter

Credit card fraud detection is a binary classification problem. A label of `0` means legitimate and `1` means fraud. Fraud makes up about 0.17% of the deduplicated data, so a model can achieve high accuracy while missing most fraud cases.

- **Recall** is the fraction of actual frauds the model flags. It helps you count the frauds caught and missed.
- **Precision** is the fraction of flagged transactions that are actually fraud. It tells you how much of the review queue consists of false alarms.
- **Average precision** summarizes how well the model ranks frauds across review cutoffs. A constant score yields average precision equal to the fraud rate, about 0.13% in this test window.
- **F1** is the harmonic mean of precision and recall. The trainer chooses the cutoff with the highest validation F1, preferring the higher cutoff when multiple values tie.

## Measured results

| Model | Validation AP | Test AP | Test precision | Test recall | Test F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Balanced logistic regression | 0.727 | 0.791 | 88.7% | 63.5% | 0.740 |
| Unweighted XGBoost with engineered features and elapsed phase | 0.786 | 0.800 | 100.0% | 66.2% | 0.797 |

The strongest raw-feature XGBoost candidate scored 0.782 validation AP under the same split. Average precision uses continuous scores. Each model's test precision, recall, and F1 use its own validation-selected cutoff.

The bundled model flags transactions at or above a score of approximately **0.789819**. These are the test counts at each model's own cutoff.

| Model | Fraud flagged | Fraud missed | Legitimate flagged | Legitimate below cutoff |
| --- | ---: | ---: | ---: | ---: |
| Balanced logistic regression | 47 | 27 | 6 | 56,666 |
| Selected XGBoost | 49 | 25 | 0 | 56,672 |

The benchmark covers two days in 2013. Scores are uncalibrated, so interpret them as ranking and review signals. The measured results describe this held-out window, and the app requires the dataset's anonymized feature representation.

## Repository layout

| File | Purpose |
| --- | --- |
| [app.py](app.py) | Streamlit examples, batch scoring, and performance views |
| [fraud_model.py](fraud_model.py) | Shared input validation, feature engineering, and inference |
| [train.py](train.py) | Dataset preparation, candidate training, evaluation, and export |
| [data_cleaning.ipynb](data_cleaning.ipynb) | Inspect duplicates, amount patterns, and the chronological windows |
| [model_train.ipynb](model_train.ipynb) | Train the candidates and inspect the held-out results in Jupyter |
| [fraud_detection_model.pkl](fraud_detection_model.pkl) | Fitted model bundle used by the demo |
