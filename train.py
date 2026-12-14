"""Fit candidates on early transactions and evaluate on later transactions."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from fraud_model import (
    ARTIFACT_VERSION,
    INPUT_COLUMNS,
    MODEL_PATH,
    TARGET,
    TransactionFeatures,
    validate_transactions,
)

SEED = 42
BASELINE = "Balanced logistic regression"


def read_dataset(path):
    raw = pd.read_csv(path)
    if TARGET not in raw:
        raise ValueError("Training data must include a Class column with labels 0 and 1.")
    inputs = validate_transactions(raw)
    labels = pd.to_numeric(raw[TARGET], errors="coerce")
    if not labels.isin([0, 1]).all():
        raise ValueError("Class must contain only 0 (legitimate) and 1 (fraud).")
    inputs[TARGET] = labels.astype(np.int8)
    clean = inputs.drop_duplicates().sort_values("Time", kind="stable").reset_index(drop=True)
    return clean, len(raw) - len(clean)


def chronological_split(clean):
    """Use approximately 60% / 20% / 20%, keeping equal timestamps together."""
    time = clean["Time"].to_numpy()
    boundaries = [time.searchsorted(time[int(len(time) * fraction)]) for fraction in (0.6, 0.8)]
    train_end, validation_end = boundaries
    partitions = {
        "Train": clean.iloc[:train_end],
        "Validation": clean.iloc[train_end:validation_end],
        "Test": clean.iloc[validation_end:],
    }
    for name, partition in partitions.items():
        if partition[TARGET].nunique() != 2:
            raise ValueError(f"The {name.lower()} split must contain both classes.")
    return partitions


def split_summary(partitions):
    return {
        name: {
            "transactions": len(part),
            "frauds": int(part[TARGET].sum()),
            "first_second": float(part["Time"].iloc[0]),
            "last_second": float(part["Time"].iloc[-1]),
        }
        for name, part in partitions.items()
    }


def model_candidates(positive_weight, jobs):
    yield BASELINE, Pipeline([
        ("features", TransactionFeatures(engineered=True)),
        ("scale", RobustScaler()),
        ("classifier", LogisticRegression(class_weight="balanced", max_iter=1000)),
    ])
    feature_sets = [
        ("raw", False, False),
        ("engineered", True, False),
        ("engineered + elapsed phase", True, True),
    ]
    for name, engineered, elapsed_phase in feature_sets:
        for weight, policy in [(1, "unweighted"), (positive_weight, "weighted")]:
            classifier = XGBClassifier(
                n_estimators=350, learning_rate=0.05, max_depth=4, min_child_weight=3,
                subsample=0.85, colsample_bytree=0.80, reg_lambda=4, reg_alpha=0.1,
                scale_pos_weight=weight, tree_method="hist", random_state=SEED, n_jobs=jobs,
            )
            yield f"XGBoost · {name} · {policy}", Pipeline([
                ("features", TransactionFeatures(engineered=engineered, elapsed_phase=elapsed_phase)),
                ("classifier", classifier),
            ])


def choose_threshold(labels, scores):
    """Maximize fraud-class F1 on validation, preferring fewer alerts on ties."""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    total = precision[:-1] + recall[:-1]
    f1 = np.divide(
        2 * precision[:-1] * recall[:-1], total, out=np.zeros_like(total), where=total > 0,
    )
    return float(thresholds[np.flatnonzero(f1 == f1.max())[-1]])


def evaluate(labels, scores, threshold):
    predictions = scores >= threshold
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", zero_division=0,
    )
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "average_precision": float(average_precision_score(labels, scores)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def train(data_path, *, jobs=4):
    clean, duplicates = read_dataset(data_path)
    splits = chronological_split(clean)
    x_train, y_train = splits["Train"][INPUT_COLUMNS], splits["Train"][TARGET]
    x_val, y_val = splits["Validation"][INPUT_COLUMNS], splits["Validation"][TARGET]
    x_test, y_test = splits["Test"][INPUT_COLUMNS], splits["Test"][TARGET]
    positive_weight = float(np.sqrt((y_train == 0).sum() / y_train.sum()))

    results = []
    best = None
    with threadpool_limits(limits=jobs):
        for name, model in model_candidates(positive_weight, jobs):
            model.fit(x_train, y_train)
            scores = model.predict_proba(x_val)[:, 1]
            ap = float(average_precision_score(y_val, scores))
            results.append({"model": name, "average_precision": ap})
            print(f"Validation AP {ap:.4f}  {name}", flush=True)
            if best is None or ap > best[0]:
                best = (ap, name, model, scores)
            if name == BASELINE:
                baseline_model = model
                baseline_threshold = choose_threshold(y_val, scores)

        _, winner, model, validation_scores = best
        threshold = choose_threshold(y_val, validation_scores)
        test_scores = model.predict_proba(x_test)[:, 1]
        baseline_scores = baseline_model.predict_proba(x_test)[:, 1]

    precision, recall, _ = precision_recall_curve(y_test, test_scores, drop_intermediate=True)
    transformer = model.named_steps["features"]
    report = {
        "name": winner,
        "engineered": transformer.engineered,
        "elapsed_phase": transformer.elapsed_phase,
        "duplicates_removed": duplicates,
        "splits": split_summary(splits),
        "validation": sorted(results, key=lambda row: row["average_precision"], reverse=True),
        "test": evaluate(y_test, test_scores, threshold),
        "baseline_test": evaluate(y_test, baseline_scores, baseline_threshold),
        "pr_curve": {"precision": precision.tolist(), "recall": recall.tolist()},
    }
    return {"version": ARTIFACT_VERSION, "model": model, "threshold": threshold, "report": report}


def save_artifact(artifact, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp_dir:
        temporary = Path(temp_dir) / path.name
        joblib.dump(artifact, temporary, compress=3)
        temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("creditcard.csv"))
    parser.add_argument("--output", type=Path, default=MODEL_PATH)
    parser.add_argument("--jobs", type=int, default=4, help="CPU threads for training")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be at least 1.")
    try:
        artifact = train(args.data, jobs=args.jobs)
        save_artifact(artifact, args.output)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")

    report = artifact["report"]
    test = report["test"]
    print(f"Selected {report['name']} at score cutoff {artifact['threshold']:.6f}")
    print(
        f"Test AP {test['average_precision']:.4f}, precision {test['precision']:.4f}, "
        f"recall {test['recall']:.4f}, F1 {test['f1']:.4f}"
    )
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
