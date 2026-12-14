"""Streamlit demo for the trained credit card fraud model."""

import csv
from io import BytesIO, TextIOWrapper

import altair as alt
import pandas as pd
import streamlit as st

from fraud_model import INPUT_COLUMNS, MODEL_PATH, load_artifact, score_transactions

EXAMPLES = pd.DataFrame(
    [
        [
            132000, 1.05, -0.2, 0.55, 0.3, -0.3, 0.1, 0.15, -0.1, 0.04, -0.2,
            0.3, 0.4, -0.1, 0.35, 0.05, 0.15, 0.2, -0.05, 0.1, 0.0, -0.1,
            0.2, -0.1, 0.27, 0.1, 0.24, -0.05, 0.02, 42.50,
        ],
        [
            153000, -2.1, 3.0, -5.5, 4.1, -1.2, -1.5, -3.9, 1.0, -4.2, -12.0,
            6.0, -13.0, 0.2, -12.5, 0.5, -7.0, -16.0, -4.0, 0.7, 0.1, 0.3,
            -0.4, -0.3, -0.1, 0.2, 0.15, 1.2, 0.3, 125.00,
        ],
    ],
    columns=INPUT_COLUMNS,
    index=["Routine purchase", "Unusual component pattern"],
)


@st.cache_resource
def cached_artifact(path, modified_ns):
    return load_artifact(path)


def read_batch(contents):
    """Read a UTF-8 CSV and preserve the text in any extra columns."""
    with TextIOWrapper(BytesIO(contents), encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        columns = next(reader, [])
        if not columns:
            raise ValueError("The CSV needs a header row.")
        if len(set(columns)) != len(columns):
            raise ValueError("CSV column names must be unique.")
        records = []
        for record_number, row in enumerate(reader, start=2):
            if not row:
                continue
            if len(row) != len(columns):
                raise ValueError(f"CSV record {record_number} has the wrong number of columns.")
            records.append(row)
    return pd.DataFrame(records, columns=columns)


def show_examples(artifact):
    example = st.radio("Transaction", EXAMPLES.index.tolist(), horizontal=True)
    transaction = EXAMPLES.loc[[example]]
    result = score_transactions(artifact, transaction).iloc[0]
    score, cutoff, amount = st.columns(3)
    score.metric("Fraud score", f"{result['Fraud score']:.6f}")
    cutoff.metric("Review cutoff", f"{artifact['threshold']:.6f}")
    amount.metric("Amount", f"{transaction['Amount'].iat[0]:,.2f}")
    if result["Flagged"]:
        st.warning("Flagged for review")
    else:
        st.success("Below review cutoff")
    st.caption("These are synthetic examples. Scores are model outputs and are uncalibrated.")
    with st.expander("View transaction inputs"):
        st.dataframe(transaction.T.rename(columns={example: "Value"}), width="stretch")


def show_batch(artifact):
    st.write(
        "Upload a CSV with Time (elapsed seconds), Amount, and all 28 anonymized "
        "components (V1–V28). Extra columns such as Class or a transaction ID are optional."
    )
    st.download_button(
        "Download example CSV",
        EXAMPLES.to_csv(index=False).encode("utf-8"),
        file_name="example_transactions.csv",
        mime="text/csv",
    )
    uploaded = st.file_uploader("Transactions CSV", type="csv")
    if uploaded is None:
        return
    try:
        transactions = read_batch(uploaded.getvalue())
        scores = score_transactions(artifact, transactions)
    except (ValueError, csv.Error) as exc:
        st.error(str(exc))
        return

    output = transactions.assign(**scores)
    st.write(f"{scores['Flagged'].sum():,} of {len(output):,} transactions flagged for review.")
    st.dataframe(output.head(100), hide_index=True, width="stretch")
    st.download_button(
        "Download scored CSV",
        output.to_csv(index=False).encode("utf-8"),
        file_name="scored_transactions.csv",
        mime="text/csv",
    )


def precision_recall_chart(report):
    curve = pd.DataFrame(report["pr_curve"]).reset_index(names="step")
    axes = {
        "x": alt.X("recall:Q", title="Recall", scale=alt.Scale(domain=[0, 1]),
                   axis=alt.Axis(format=".0%")),
        "y": alt.Y("precision:Q", title="Precision", scale=alt.Scale(domain=[0, 1]),
                   axis=alt.Axis(format=".0%")),
    }
    tooltip = [
        alt.Tooltip("recall:Q", title="Recall", format=".1%"),
        alt.Tooltip("precision:Q", title="Precision", format=".1%"),
    ]
    line = alt.Chart(curve).mark_line(color="#087E76", strokeWidth=3).encode(
        **axes, order="step:Q", tooltip=tooltip,
    )
    point = alt.Chart(pd.DataFrame([report["test"]])).mark_point(
        filled=True, color="#C2582A", size=110,
    ).encode(**axes, tooltip=tooltip)
    return (line + point).properties(height=290)


def show_performance(artifact):
    report = artifact["report"]
    test = report["test"]
    n_test = report["splits"]["Test"]["transactions"]
    frauds = test["tp"] + test["fn"]
    st.write(f"The latest {n_test:,} transactions formed the test set, including {frauds} known frauds.")
    ap, precision, recall, false_alerts = st.columns(4)
    ap.metric("Average precision", f"{test['average_precision']:.3f}")
    precision.metric("Precision at cutoff", f"{test['precision']:.1%}")
    recall.metric("Recall at cutoff", f"{test['recall']:.1%}")
    false_alerts.metric("False alerts", f"{test['fp']:,}")
    st.altair_chart(precision_recall_chart(report), width="stretch")
    st.caption("The orange point shows the cutoff selected on the validation window.")
    st.dataframe(
        pd.DataFrame(
            {"Below cutoff": [test["tn"], test["fn"]], "Flagged": [test["fp"], test["tp"]]},
            index=["Actual legitimate", "Actual fraud"],
        ),
        width="stretch",
    )
    with st.expander("Training and model comparison"):
        st.write(f"Selected model **{report['name']}**")
        st.write(
            f"The data was sorted by elapsed time after removing {report['duplicates_removed']:,} "
            "exact duplicates. The pipeline fitted on the earliest 60%, selected by average "
            "precision on the next 20%, and evaluated on the latest 20%."
        )
        st.dataframe(
            pd.DataFrame(report["validation"]).rename(
                columns={"model": "Candidate", "average_precision": "Validation AP"},
            ).round(4),
            hide_index=True,
            width="stretch",
        )
        baseline = report["baseline_test"]["average_precision"]
        st.caption(f"Balanced logistic regression scored {baseline:.3f} AP on the same test window.")


def main():
    st.set_page_config(page_title="Credit Card Fraud Detector", page_icon="💳", layout="wide")
    st.title("Credit Card Fraud Detector")
    st.write("Score anonymized transactions and see how the model performed on later transactions.")
    try:
        artifact = cached_artifact(MODEL_PATH, MODEL_PATH.stat().st_mtime_ns)
    except (OSError, ValueError, ImportError):
        st.error("Could not load the trained model. Run all cells in model_train.ipynb to export it.")
        st.stop()

    examples, batch, performance = st.tabs(["Examples", "Batch CSV", "Model performance"])
    with examples:
        show_examples(artifact)
    with batch:
        show_batch(artifact)
    with performance:
        show_performance(artifact)


if __name__ == "__main__":
    main()
