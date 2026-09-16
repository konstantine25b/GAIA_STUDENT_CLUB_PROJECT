"""Compute risk baselines from exp11 results (train data only).

Risk = 1 if the model answer is wrong or missing, else 0.
One sample per (llm_model, question_id, trial).

Train/test split is by question_id (80/20), stratified by category,
so the same question never appears in both splits.

Baselines (fit on train only):
  1. Global average risk
  2. Per-model average risk
  3. Per-category average risk
  4. Per-model × category average risk
  5. Logistic / ridge regression on prompt-only TF-IDF features
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.bootstrap import setup_project

setup_project()

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

N_TRIALS = 10
SEED = 42
TEST_SIZE = 0.2


def has_answer(value) -> bool:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return False
    text = str(value).strip()
    return bool(text) and text.lower() != "nan"


def load_long_form(results_csv: Path) -> pd.DataFrame:
    wide = pd.read_csv(results_csv)
    rows: list[dict] = []
    for _, row in wide.iterrows():
        gold = str(row["correct_answer"]).strip().upper()
        for trial in range(1, N_TRIALS + 1):
            ans = row.get(f"it_{trial}_ans")
            wrong = 1 if (not has_answer(ans) or str(ans).strip().upper() != gold) else 0
            rows.append(
                {
                    "llm_model": row["llm_model"],
                    "question_category": row["question_category"],
                    "question_id": int(row["question_id"]),
                    "trial": trial,
                    "prompt": row["prompt"],
                    "correct_answer": gold,
                    "pred_answer": "" if not has_answer(ans) else str(ans).strip().upper(),
                    "risk": wrong,
                }
            )
    return pd.DataFrame(rows)


def question_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Split by question_id, stratified by category."""
    qmeta = (
        df.groupby("question_id", as_index=False)
        .agg(question_category=("question_category", "first"))
        .sort_values("question_id")
    )
    train_q, test_q = train_test_split(
        qmeta["question_id"].to_numpy(),
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=qmeta["question_category"].to_numpy(),
    )
    train_q = set(int(x) for x in train_q)
    test_q = set(int(x) for x in test_q)
    train = df[df["question_id"].isin(train_q)].copy()
    test = df[df["question_id"].isin(test_q)].copy()
    meta = {
        "seed": SEED,
        "test_size": TEST_SIZE,
        "n_train_questions": len(train_q),
        "n_test_questions": len(test_q),
        "n_train_rows": int(len(train)),
        "n_test_rows": int(len(test)),
        "train_question_ids": sorted(train_q),
        "test_question_ids": sorted(test_q),
    }
    return train, test, meta


def clip_prob(p: np.ndarray) -> np.ndarray:
    return np.clip(p.astype(float), 1e-6, 1 - 1e-6)


def eval_probs(y_true: np.ndarray, p: np.ndarray) -> dict:
    p = clip_prob(np.asarray(p, dtype=float))
    y = np.asarray(y_true, dtype=int)
    out = {
        "n": int(len(y)),
        "mean_true_risk": float(y.mean()),
        "mean_pred_risk": float(p.mean()),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
    }
    if y.min() != y.max():
        out["roc_auc"] = float(roc_auc_score(y, p))
        out["avg_precision"] = float(average_precision_score(y, p))
    else:
        out["roc_auc"] = float("nan")
        out["avg_precision"] = float("nan")
    return out


def baseline_global(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, dict, np.ndarray]:
    rate = float(train["risk"].mean())
    table = pd.DataFrame([{"baseline": "global", "risk": rate}])
    preds = np.full(len(test), rate, dtype=float)
    return table, eval_probs(test["risk"].to_numpy(), preds), preds


def baseline_model(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, dict, np.ndarray]:
    global_rate = float(train["risk"].mean())
    table = (
        train.groupby("llm_model", as_index=False)["risk"]
        .mean()
        .rename(columns={"risk": "risk"})
        .sort_values("llm_model")
    )
    mapping = dict(zip(table["llm_model"], table["risk"]))
    preds = test["llm_model"].map(mapping).fillna(global_rate).to_numpy(dtype=float)
    return table, eval_probs(test["risk"].to_numpy(), preds), preds


def baseline_category(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, dict, np.ndarray]:
    global_rate = float(train["risk"].mean())
    table = (
        train.groupby("question_category", as_index=False)["risk"]
        .mean()
        .rename(columns={"risk": "risk"})
        .sort_values("question_category")
    )
    mapping = dict(zip(table["question_category"], table["risk"]))
    preds = test["question_category"].map(mapping).fillna(global_rate).to_numpy(dtype=float)
    return table, eval_probs(test["risk"].to_numpy(), preds), preds


def baseline_model_category(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, dict, np.ndarray]:
    global_rate = float(train["risk"].mean())
    model_rate = train.groupby("llm_model")["risk"].mean().to_dict()
    cat_rate = train.groupby("question_category")["risk"].mean().to_dict()
    table = (
        train.groupby(["llm_model", "question_category"], as_index=False)["risk"]
        .mean()
        .rename(columns={"risk": "risk"})
        .sort_values(["llm_model", "question_category"])
    )
    mapping = {
        (r.llm_model, r.question_category): float(r.risk) for r in table.itertuples(index=False)
    }

    preds = []
    for row in test.itertuples(index=False):
        key = (row.llm_model, row.question_category)
        if key in mapping:
            preds.append(mapping[key])
        elif row.llm_model in model_rate:
            preds.append(float(model_rate[row.llm_model]))
        elif row.question_category in cat_rate:
            preds.append(float(cat_rate[row.question_category]))
        else:
            preds.append(global_rate)
    preds_arr = np.asarray(preds, dtype=float)
    return table, eval_probs(test["risk"].to_numpy(), preds_arr), preds_arr


def _prompt_train_unique(train: pd.DataFrame) -> pd.DataFrame:
    """One prompt row per question for fitting prompt-only text models."""
    return (
        train.groupby("question_id", as_index=False)
        .agg(
            prompt=("prompt", "first"),
            question_category=("question_category", "first"),
            risk=("risk", "mean"),
        )
        .sort_values("question_id")
    )


def baseline_prompt_models(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, dict], dict[str, np.ndarray]]:
    """Prompt-only logistic (L2) and ridge classifier; scores mapped back to rows."""
    q_train = _prompt_train_unique(train)
    # Binary labels for classifiers: majority wrong across trials on that question.
    y_q = (q_train["risk"] >= 0.5).astype(int).to_numpy()
    # If all labels identical (unlikely), fall back to continuous Ridge on mean risk.
    use_binary = y_q.min() != y_q.max()

    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        min_df=2,
        stop_words="english",
    )

    results_tables = []
    metrics: dict[str, dict] = {}
    preds_by_name: dict[str, np.ndarray] = {}

    # Logistic regression with L2 (ridge-like logistic)
    if use_binary:
        log_pipe = Pipeline(
            [
                ("tfidf", vectorizer),
                (
                    "clf",
                    LogisticRegression(
                        penalty="l2",
                        C=1.0,
                        solver="liblinear",
                        max_iter=2000,
                        random_state=SEED,
                    ),
                ),
            ]
        )
        log_pipe.fit(q_train["prompt"], y_q)
        # Predict probability of risk for each test question, then broadcast to rows
        q_test = test.groupby("question_id", as_index=False).agg(prompt=("prompt", "first"))
        q_probs = log_pipe.predict_proba(q_test["prompt"])[:, 1]
        q_map = dict(zip(q_test["question_id"], q_probs))
        row_preds = test["question_id"].map(q_map).to_numpy(dtype=float)
        metrics["prompt_logistic_l2"] = eval_probs(test["risk"].to_numpy(), row_preds)
        preds_by_name["prompt_logistic_l2"] = row_preds
        results_tables.append(
            {
                "model": "prompt_logistic_l2",
                "features": "tfidf_prompt",
                "n_train_questions": int(len(q_train)),
                "train_pos_rate_question_level": float(y_q.mean()),
            }
        )

        ridge_pipe = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        max_features=5000,
                        ngram_range=(1, 2),
                        min_df=2,
                        stop_words="english",
                    ),
                ),
                (
                    "clf",
                    RidgeClassifier(alpha=1.0, random_state=SEED),
                ),
            ]
        )
        ridge_pipe.fit(q_train["prompt"], y_q)
        # Convert decision function to pseudo-probability via logistic sigmoid
        decision = ridge_pipe.decision_function(q_test["prompt"])
        ridge_probs = 1.0 / (1.0 + np.exp(-decision))
        q_map_r = dict(zip(q_test["question_id"], ridge_probs))
        row_preds_r = test["question_id"].map(q_map_r).to_numpy(dtype=float)
        metrics["prompt_ridge_classifier"] = eval_probs(test["risk"].to_numpy(), row_preds_r)
        preds_by_name["prompt_ridge_classifier"] = row_preds_r
        results_tables.append(
            {
                "model": "prompt_ridge_classifier",
                "features": "tfidf_prompt",
                "n_train_questions": int(len(q_train)),
                "train_pos_rate_question_level": float(y_q.mean()),
            }
        )
    else:
        # Degenerate case: continuous ridge on question-level mean risk
        from sklearn.linear_model import Ridge

        ridge = Pipeline(
            [
                ("tfidf", vectorizer),
                ("reg", Ridge(alpha=1.0, random_state=SEED)),
            ]
        )
        ridge.fit(q_train["prompt"], q_train["risk"].to_numpy())
        q_test = test.groupby("question_id", as_index=False).agg(prompt=("prompt", "first"))
        q_preds = np.clip(ridge.predict(q_test["prompt"]), 0.0, 1.0)
        q_map = dict(zip(q_test["question_id"], q_preds))
        row_preds = test["question_id"].map(q_map).to_numpy(dtype=float)
        metrics["prompt_ridge_regression"] = eval_probs(test["risk"].to_numpy(), row_preds)
        preds_by_name["prompt_ridge_regression"] = row_preds
        results_tables.append(
            {
                "model": "prompt_ridge_regression",
                "features": "tfidf_prompt",
                "n_train_questions": int(len(q_train)),
                "train_pos_rate_question_level": float(q_train["risk"].mean()),
            }
        )

    return pd.DataFrame(results_tables), metrics, preds_by_name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-csv",
        type=Path,
        default=ROOT / "results" / "runs" / "exp11_json_three" / "results.csv",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "results" / "runs" / "exp11_json_three" / "baselines",
    )
    args = parser.parse_args()

    results_csv = args.results_csv
    if not results_csv.is_absolute():
        results_csv = (Path.cwd() / results_csv).resolve()
        if not results_csv.exists():
            results_csv = (ROOT / args.results_csv).resolve()

    out_dir = args.out_dir
    if not out_dir.is_absolute():
        out_dir = (ROOT / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {results_csv}")
    df = load_long_form(results_csv)
    print(f"Long-form rows: {len(df)}  mean risk: {df['risk'].mean():.4f}")

    train, test, split_meta = question_split(df)
    print(
        f"Split by question_id: train={split_meta['n_train_questions']} q "
        f"({split_meta['n_train_rows']} rows), "
        f"test={split_meta['n_test_questions']} q "
        f"({split_meta['n_test_rows']} rows)"
    )
    print(
        f"Train mean risk={train['risk'].mean():.4f}  "
        f"Test mean risk={test['risk'].mean():.4f}"
    )

    metrics_rows = []

    # 1. Global
    t1, m1, p1 = baseline_global(train, test)
    t1.to_csv(out_dir / "baseline_1_global.csv", index=False)
    metrics_rows.append({"baseline": "1_global", **m1})
    print(f"\n[1] Global train risk = {t1['risk'].iloc[0]:.4f}  test Brier={m1['brier']:.4f}")

    # 2. Per-model
    t2, m2, p2 = baseline_model(train, test)
    t2.to_csv(out_dir / "baseline_2_per_model.csv", index=False)
    metrics_rows.append({"baseline": "2_per_model", **m2})
    print("[2] Per-model (train):")
    print(t2.to_string(index=False))
    print(f"    test Brier={m2['brier']:.4f}")

    # 3. Per-category
    t3, m3, p3 = baseline_category(train, test)
    t3.to_csv(out_dir / "baseline_3_per_category.csv", index=False)
    metrics_rows.append({"baseline": "3_per_category", **m3})
    print("[3] Per-category (train):")
    print(t3.to_string(index=False))
    print(f"    test Brier={m3['brier']:.4f}")

    # 4. Model × category
    t4, m4, p4 = baseline_model_category(train, test)
    t4.to_csv(out_dir / "baseline_4_model_category.csv", index=False)
    metrics_rows.append({"baseline": "4_model_x_category", **m4})
    print("[4] Per-model × category: wrote table "
          f"({len(t4)} rows)  test Brier={m4['brier']:.4f}")

    # 5. Prompt-only logistic / ridge
    t5, m5, preds5 = baseline_prompt_models(train, test)
    t5.to_csv(out_dir / "baseline_5_prompt_models.csv", index=False)
    for name, met in m5.items():
        metrics_rows.append({"baseline": f"5_{name}", **met})
        print(f"[5] {name}: test Brier={met['brier']:.4f}  AUC={met['roc_auc']:.4f}")

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(out_dir / "baseline_test_metrics.csv", index=False)

    # Save split + assumptions
    assumptions = {
        "risk_definition": "1 if answer missing or != gold letter, else 0",
        "unit": "(llm_model, question_id, trial)",
        "split": "by question_id, stratified by category",
        "fit_on": "training questions only",
        "prompt_features": "TF-IDF unigrams+bigrams, max_features=5000, english stopwords",
        "fallback": "unknown group keys fall back to model / category / global train mean",
    }
    (out_dir / "split_meta.json").write_text(
        json.dumps({"assumptions": assumptions, "split": split_meta}, indent=2),
        encoding="utf-8",
    )

    # Optional: store test predictions for later comparison
    pred_frame = test[
        ["llm_model", "question_category", "question_id", "trial", "risk"]
    ].copy()
    pred_frame["pred_1_global"] = p1
    pred_frame["pred_2_per_model"] = p2
    pred_frame["pred_3_per_category"] = p3
    pred_frame["pred_4_model_x_category"] = p4
    for name, arr in preds5.items():
        pred_frame[f"pred_5_{name}"] = arr
    pred_frame.to_csv(out_dir / "test_predictions.csv", index=False)

    print(f"\nWrote baselines to {out_dir}")
    print("\n=== Test metrics summary ===")
    cols = ["baseline", "mean_true_risk", "mean_pred_risk", "brier", "log_loss", "roc_auc"]
    print(metrics_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
