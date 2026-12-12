"""
Module G: Machine Learning Tasks (Questions 28-30).
Implements:
  Q28: Reply prediction (Logistic Regression & Random Forest, leakage-safe)
  Q29: Anomalous sender detection (Isolation Forest & Z-score statistical method)
  Q30: Email folder & user classification from body text (TF-IDF + LinearSVC / LogisticRegression)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC

from analysis import compute_reply_threads, load_stopwords

sns.set_theme(style="whitegrid", palette="muted")


def run_module_g(base_dir: str | Path) -> Dict[str, object]:
    """Execute Module G (Questions 28-30) and save ML metrics, tables, and charts."""
    t0 = time.time()
    base = Path(base_dir)
    clean_csv = base / "data" / "cleaned_emails.csv"
    dedup_csv = base / "data" / "deduplicated_emails.csv"
    charts_dir = base / "output" / "charts"
    tables_dir = base / "output" / "tables"
    results_dir = base / "output" / "results"
    charts_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    stop_words = sorted(load_stopwords(base))

    print("Loading deduplicated_emails.csv for Q28 & Q29...")
    df = pd.read_csv(
        dedup_csv,
        usecols=[
            "file", "user", "top_folder", "date_utc", "date_hq",
            "hour_hq", "weekday_hq", "date_in_1999_2002",
            "from_email", "to_emails", "cc_emails",
            "to_count", "cc_count", "bcc_count", "recipient_count",
            "subject", "body_length", "word_count", "content_hash",
        ],
        low_memory=False,
    )
    df["dt_hq"] = pd.to_datetime(df["date_hq"], errors="coerce")
    df_t = df[df["date_in_1999_2002"].astype(bool) & df["dt_hq"].notna() & (df["from_email"].fillna("") != "")].copy()
    df_t["year_month"] = df_t["dt_hq"].dt.to_period("M").astype(str)

    # ==================================================================
    # Q28: Predict whether an email receives a reply
    # ==================================================================
    print("Running Q28: Reply Prediction...")
    _, has_reply = compute_reply_threads(df_t)
    df_t["received_reply"] = has_reply.astype(int)

    # Leakage-safe stratified split (80/20)
    ml_df = df_t.copy()
    ml_df["subject_str"] = ml_df["subject"].fillna("").astype(str)
    ml_df["subject_len"] = ml_df["subject_str"].str.len()
    ml_df["is_after_hours"] = (pd.to_numeric(ml_df["hour_hq"], errors="coerce").fillna(12) >= 20).astype(int)
    ml_df["is_weekend"] = (pd.to_numeric(ml_df["weekday_hq"], errors="coerce").fillna(0) >= 5).astype(int)
    ml_df["is_re_prefix"] = ml_df["subject_str"].str.match(r"^\s*re\s*:", case=False).astype(int)
    ml_df["is_fw_prefix"] = ml_df["subject_str"].str.match(r"^\s*(fw|fwd)\s*:", case=False).astype(int)
    ml_df["has_question"] = ml_df["subject_str"].str.contains(r"\?", regex=True).astype(int)

    # Keyword indicators in subject
    kw_list = ["meeting", "urgent", "please", "review", "deal", "contract", "gas", "power", "report", "update"]
    for kw in kw_list:
        ml_df[f"kw_{kw}"] = ml_df["subject_str"].str.contains(rf"\b{kw}\b", case=False, regex=True).astype(int)

    train_idx, test_idx = train_test_split(
        ml_df.index, test_size=0.20, stratify=ml_df["received_reply"], random_state=42
    )
    train_df = ml_df.loc[train_idx].copy()
    test_df = ml_df.loc[test_idx].copy()

    # Sender encoding fitted ONLY on train_df (zero leakage)
    top30_senders = set(train_df["from_email"].value_counts().head(30).index)
    train_sender_freq = train_df["from_email"].value_counts().to_dict()
    train_df["sender_log_freq"] = np.log1p(train_df["from_email"].map(train_sender_freq).fillna(0))
    test_df["sender_log_freq"] = np.log1p(test_df["from_email"].map(train_sender_freq).fillna(0))
    train_df["sender_bucket"] = np.where(train_df["from_email"].isin(top30_senders), train_df["from_email"], "OTHER")
    test_df["sender_bucket"] = np.where(test_df["from_email"].isin(top30_senders), test_df["from_email"], "OTHER")

    num_cols = [
        "hour_hq", "weekday_hq", "recipient_count", "to_count", "cc_count", "bcc_count",
        "subject_len", "body_length", "word_count", "is_after_hours", "is_weekend",
        "is_re_prefix", "is_fw_prefix", "has_question", "sender_log_freq",
    ] + [f"kw_{kw}" for kw in kw_list]

    scaler = StandardScaler()
    X_num_tr = csr_matrix(scaler.fit_transform(train_df[num_cols].fillna(0)))
    X_num_te = csr_matrix(scaler.transform(test_df[num_cols].fillna(0)))

    ohe = OneHotEncoder(handle_unknown="ignore")
    X_snd_tr = ohe.fit_transform(train_df[["sender_bucket"]])
    X_snd_te = ohe.transform(test_df[["sender_bucket"]])

    subj_tfidf = TfidfVectorizer(max_features=120, stop_words=stop_words, token_pattern=r"(?u)\b[a-zA-Z]{3,}\b")
    X_sub_tr = subj_tfidf.fit_transform(train_df["subject_str"])
    X_sub_te = subj_tfidf.transform(test_df["subject_str"])

    X_tr = hstack([X_num_tr, X_snd_tr, X_sub_tr]).tocsr()
    X_te = hstack([X_num_te, X_snd_te, X_sub_te]).tocsr()
    y_tr = train_df["received_reply"].values
    y_te = test_df["received_reply"].values

    feature_names = (
        num_cols
        + [f"sender:{c}" for c in ohe.categories_[0]]
        + [f"subj:{w}" for w in subj_tfidf.get_feature_names_out()]
    )

    # Model 1: Logistic Regression (balanced)
    lr = LogisticRegression(max_iter=500, class_weight="balanced", C=1.0, random_state=42)
    lr.fit(X_tr, y_tr)
    lr_pred = lr.predict(X_te)
    lr_prob = lr.predict_proba(X_te)[:, 1]

    # Model 2: Random Forest (balanced, trained on structured + top features for fast, accurate fit)
    rf = RandomForestClassifier(
        n_estimators=120, max_depth=14, min_samples_leaf=10,
        class_weight="balanced_subsample", n_jobs=-1, random_state=42,
    )
    rf.fit(X_tr, y_tr)
    rf_pred = rf.predict(X_te)
    rf_prob = rf.predict_proba(X_te)[:, 1]

    q28_metrics = []
    for name, pred, prob in [
        ("Logistic Regression (Balanced)", lr_pred, lr_prob),
        ("Random Forest (Balanced)", rf_pred, rf_prob),
    ]:
        q28_metrics.append({
            "model": name,
            "accuracy": round(float(accuracy_score(y_te, pred)), 4),
            "precision": round(float(precision_score(y_te, pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_te, pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_te, pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_te, prob)), 4),
        })
    pd.DataFrame(q28_metrics).to_csv(tables_dir / "q28_reply_prediction_metrics.csv", index=False)

    imp_df = pd.DataFrame({
        "feature": feature_names,
        "importance": rf.feature_importances_,
    }).sort_values("importance", ascending=False)
    imp_df.head(25).to_csv(tables_dir / "q28_feature_importance.csv", index=False)

    # Chart 25: ML Performance and Feature Importance
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), dpi=300)
    m_df = pd.DataFrame(q28_metrics).set_index("model")[["accuracy", "precision", "recall", "f1_score", "roc_auc"]]
    m_df.T.plot(kind="bar", ax=axes[0], color=["#4C72B0", "#55A868"])
    axes[0].set_title(f"Q28: Reply Prediction Performance (Positive Rate = {100*y_te.mean():.2f}%)", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Score")
    axes[0].set_ylim(0, 1.05)
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].legend(loc="lower right")

    top_imp = imp_df.head(15).iloc[::-1]
    axes[1].barh(top_imp["feature"], top_imp["importance"], color="#DD8452")
    axes[1].set_title("Q28: Top 15 Feature Importances (Random Forest)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Gini Feature Importance")
    plt.tight_layout()
    plt.savefig(charts_dir / "25_ml_performance_feature_importance.png", dpi=300, bbox_inches="tight")
    plt.close()

    # ==================================================================
    # Q29: Anomalous Sender Detection (Isolation Forest + Z-Score)
    # ==================================================================
    print("Running Q29: Anomalous Sender Detection...")
    active_senders = df_t["from_email"].value_counts()
    eligible_senders = active_senders[active_senders >= 50].index
    anom_df = df_t[df_t["from_email"].isin(eligible_senders)].copy()
    anom_df["is_after_hours"] = (pd.to_numeric(anom_df["hour_hq"], errors="coerce") >= 20).astype(int)
    anom_df["is_external"] = anom_df["to_emails"].fillna("").apply(
        lambda s: int(any(("@" in a and not a.endswith("@enron.com")) for a in str(s).split(";") if a))
    )

    sm = (
        anom_df.groupby(["from_email", "year_month"], as_index=False)
        .agg(
            monthly_vol=("file", "count"),
            avg_recipients=("recipient_count", "mean"),
            after_hours_rate=("is_after_hours", "mean"),
            external_rate=("is_external", "mean"),
        )
    )
    # Filter senders with at least 4 active months
    sender_months = sm.groupby("from_email")["year_month"].count()
    sm = sm[sm["from_email"].isin(sender_months[sender_months >= 4].index)].copy()

    # Compute sender-specific baseline deviations
    s_stats = sm.groupby("from_email").agg(
        s_mean_vol=("monthly_vol", "mean"),
        s_std_vol=("monthly_vol", "std"),
        s_med_vol=("monthly_vol", "median"),
        s_mean_rec=("avg_recipients", "mean"),
        s_std_rec=("avg_recipients", "std"),
    ).reset_index()
    sm = sm.merge(s_stats, on="from_email", how="left")
    sm["vol_zscore"] = (sm["monthly_vol"] - sm["s_mean_vol"]) / (sm["s_std_vol"].fillna(0) + 1.0)
    sm["vol_ratio_med"] = sm["monthly_vol"] / (sm["s_med_vol"] + 1.0)
    sm["rec_zscore"] = (sm["avg_recipients"] - sm["s_mean_rec"]) / (sm["s_std_rec"].fillna(0) + 0.5)

    anom_feats = ["monthly_vol", "vol_zscore", "vol_ratio_med", "avg_recipients", "rec_zscore", "after_hours_rate", "external_rate"]
    X_anom = StandardScaler().fit_transform(sm[anom_feats].fillna(0))

    iso = IsolationForest(contamination=0.03, random_state=42, n_jobs=-1)
    sm["iso_label"] = iso.fit_predict(X_anom)  # -1 = anomaly
    sm["iso_score"] = -iso.decision_function(X_anom)  # higher = more anomalous
    sm["stat_anomaly"] = (sm["vol_zscore"].abs() >= 2.5) | (sm["rec_zscore"].abs() >= 2.5)

    anomalies = sm[sm["iso_label"] == -1].sort_values("iso_score", ascending=False)
    sender_anom_summary = (
        anomalies.groupby("from_email", as_index=False)
        .agg(
            anomalous_months=("year_month", "count"),
            max_iso_score=("iso_score", "max"),
            max_vol_zscore=("vol_zscore", "max"),
            peak_month=("year_month", "first"),
            peak_month_vol=("monthly_vol", "max"),
        )
        .sort_values("max_iso_score", ascending=False)
    )
    anomalies.head(50).to_csv(tables_dir / "q29_anomalous_sender_months.csv", index=False)
    sender_anom_summary.head(30).to_csv(tables_dir / "q29_anomalous_senders.csv", index=False)

    # Chart 26: Anomaly Detection
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), dpi=300)
    norm_pts = sm[sm["iso_label"] == 1]
    anom_pts = sm[sm["iso_label"] == -1]
    axes[0].scatter(norm_pts["vol_zscore"], norm_pts["avg_recipients"].clip(upper=80), s=14, alpha=0.45, color="#4C72B0", label="Normal Sender-Month")
    axes[0].scatter(anom_pts["vol_zscore"], anom_pts["avg_recipients"].clip(upper=80), s=28, alpha=0.85, color="#C44E52", label=f"Anomaly (n={len(anom_pts)})")
    axes[0].set_title("Q29: Isolation Forest Sender-Month Anomalies", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Monthly Volume Z-Score (vs Sender's Own Mean)")
    axes[0].set_ylabel("Avg Recipients per Email (Clipped at 80)")
    axes[0].legend()

    top12_anom = sender_anom_summary.head(12).iloc[::-1]
    axes[1].barh(top12_anom["from_email"].str.replace("@enron.com", ""), top12_anom["max_iso_score"], color="#C44E52")
    axes[1].set_title("Top 12 Anomalous Senders (Max Anomaly Score)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Isolation Forest Anomaly Score")
    plt.tight_layout()
    plt.savefig(charts_dir / "26_anomaly_detection.png", dpi=300, bbox_inches="tight")
    plt.close()

    # ==================================================================
    # Q30: Classify Email Folder and User using Body Text (TF-IDF + LinearSVC/LR)
    # ==================================================================
    print("Running Q30: Folder and User Text Classification...")
    # Part A: Folder Classification (top 6 folders, grouped by content_hash to prevent duplicate leakage!)
    full_df = pd.read_csv(
        clean_csv,
        usecols=["top_folder", "user", "body", "content_hash"],
        low_memory=False,
    )
    full_df["body"] = full_df["body"].fillna("")
    top6_folders = full_df["top_folder"].value_counts().head(6).index.tolist()
    f_pool = full_df[full_df["top_folder"].isin(top6_folders) & (full_df["body"].str.len() >= 40)].copy()
    if len(f_pool) > 40000:
        f_pool = f_pool.sample(n=40000, random_state=42)

    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    f_tr_i, f_te_i = next(gss.split(f_pool, f_pool["top_folder"], groups=f_pool["content_hash"]))
    f_tr = f_pool.iloc[f_tr_i]
    f_te = f_pool.iloc[f_te_i]

    vec_f = TfidfVectorizer(max_features=6000, stop_words=stop_words, ngram_range=(1, 2), sublinear_tf=True, min_df=3)
    Xf_tr = vec_f.fit_transform(f_tr["body"].str.slice(0, 2500))
    Xf_te = vec_f.transform(f_te["body"].str.slice(0, 2500))

    svc_f = LinearSVC(class_weight="balanced", random_state=42)
    svc_f.fit(Xf_tr, f_tr["top_folder"])
    pf_svc = svc_f.predict(Xf_te)

    lr_f = LogisticRegression(max_iter=400, class_weight="balanced", random_state=42)
    lr_f.fit(Xf_tr, f_tr["top_folder"])
    pf_lr = lr_f.predict(Xf_te)

    # Part B: User Mailbox Classification (top 10 custodians on deduplicated emails)
    dedup_full = pd.read_csv(dedup_csv, usecols=["user", "body"], low_memory=False)
    dedup_full["body"] = dedup_full["body"].fillna("")
    top10_users = dedup_full["user"].value_counts().head(10).index.tolist()
    u_pool = dedup_full[dedup_full["user"].isin(top10_users) & (dedup_full["body"].str.len() >= 40)].copy()
    if len(u_pool) > 35000:
        u_pool = u_pool.sample(n=35000, random_state=42)

    u_tr, u_te = train_test_split(u_pool, test_size=0.20, stratify=u_pool["user"], random_state=42)
    vec_u = TfidfVectorizer(max_features=6000, stop_words=stop_words, ngram_range=(1, 2), sublinear_tf=True, min_df=3)
    Xu_tr = vec_u.fit_transform(u_tr["body"].str.slice(0, 2500))
    Xu_te = vec_u.transform(u_te["body"].str.slice(0, 2500))

    svc_u = LinearSVC(class_weight="balanced", random_state=42)
    svc_u.fit(Xu_tr, u_tr["user"])
    pu_svc = svc_u.predict(Xu_te)

    q30_summary = [
        {
            "task": "Folder Classification (Top 6, Leakage-Safe Group Split)",
            "model": "LinearSVC (Balanced)",
            "classes": 6,
            "accuracy": round(float(accuracy_score(f_te["top_folder"], pf_svc)), 4),
            "macro_f1": round(float(f1_score(f_te["top_folder"], pf_svc, average="macro")), 4),
            "weighted_f1": round(float(f1_score(f_te["top_folder"], pf_svc, average="weighted")), 4),
        },
        {
            "task": "Folder Classification (Top 6, Leakage-Safe Group Split)",
            "model": "Logistic Regression (Balanced)",
            "classes": 6,
            "accuracy": round(float(accuracy_score(f_te["top_folder"], pf_lr)), 4),
            "macro_f1": round(float(f1_score(f_te["top_folder"], pf_lr, average="macro")), 4),
            "weighted_f1": round(float(f1_score(f_te["top_folder"], pf_lr, average="weighted")), 4),
        },
        {
            "task": "User Mailbox Classification (Top 10, Deduplicated)",
            "model": "LinearSVC (Balanced)",
            "classes": 10,
            "accuracy": round(float(accuracy_score(u_te["user"], pu_svc)), 4),
            "macro_f1": round(float(f1_score(u_te["user"], pu_svc, average="macro")), 4),
            "weighted_f1": round(float(f1_score(u_te["user"], pu_svc, average="weighted")), 4),
        },
    ]
    pd.DataFrame(q30_summary).to_csv(tables_dir / "q30_text_classification_summary.csv", index=False)

    # Chart 27: Confusion matrices for Folder & User Classification
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), dpi=300)
    cm_f = confusion_matrix(f_te["top_folder"], pf_svc, labels=top6_folders, normalize="true") * 100
    sns.heatmap(cm_f, annot=True, fmt=".1f", cmap="Blues", xticklabels=top6_folders, yticklabels=top6_folders, ax=axes[0], cbar_kws={"label": "Row %"})
    axes[0].set_title(f"Q30a: Folder Classification Confusion Matrix\n(Acc={q30_summary[0]['accuracy']:.3f}, Macro-F1={q30_summary[0]['macro_f1']:.3f})", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Predicted Folder")
    axes[0].set_ylabel("True Folder")
    axes[0].tick_params(axis="x", rotation=25)

    cm_u = confusion_matrix(u_te["user"], pu_svc, labels=top10_users, normalize="true") * 100
    sns.heatmap(cm_u, annot=True, fmt=".0f", cmap="Greens", xticklabels=top10_users, yticklabels=top10_users, ax=axes[1], cbar_kws={"label": "Row %"})
    axes[1].set_title(f"Q30b: User Mailbox Classification Confusion Matrix\n(Acc={q30_summary[2]['accuracy']:.3f}, Macro-F1={q30_summary[2]['macro_f1']:.3f})", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Predicted User")
    axes[1].set_ylabel("True User")
    axes[1].tick_params(axis="x", rotation=35)
    plt.tight_layout()
    plt.savefig(charts_dir / "27_text_classification_confusion.png", dpi=300, bbox_inches="tight")
    plt.close()

    ml_results = {
        "q28": {
            "total_records": int(len(ml_df)),
            "positive_reply_count": int(ml_df["received_reply"].sum()),
            "positive_reply_pct": round(100.0 * ml_df["received_reply"].mean(), 2),
            "models": q28_metrics,
            "top15_features": imp_df.head(15).to_dict(orient="records"),
        },
        "q29": {
            "eligible_senders": int(len(eligible_senders)),
            "sender_month_observations": int(len(sm)),
            "isolation_forest_anomalies": int((sm["iso_label"] == -1).sum()),
            "statistical_zscore_anomalies": int(sm["stat_anomaly"].sum()),
            "overlap_both_methods": int(((sm["iso_label"] == -1) & sm["stat_anomaly"]).sum()),
            "top10_anomalous_senders": sender_anom_summary.head(10).to_dict(orient="records"),
        },
        "q30": {
            "summary": q30_summary,
            "folder_classes": top6_folders,
            "user_classes": top10_users,
        },
    }

    with open(results_dir / "ml_results.json", "w", encoding="utf-8") as f:
        json.dump(ml_results, f, indent=2)

    print(f"Module G completed in {time.time() - t0:.1f}s.")
    return ml_results


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    run_module_g(base)
