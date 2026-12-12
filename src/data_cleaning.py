"""
Module A: Data Cleaning and Quality Audit (Questions 1-4).
Operates on data/cleaned_emails.csv, creates data/deduplicated_emails.csv,
and saves tables, charts, and JSON summaries in output/.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", palette="muted")

NOTES_SUFFIX_RE = re.compile(r"<[^>]*>")
EXTRA_SPACE_RE = re.compile(r"\s+")


def clean_x_from_name(raw_x_from: str) -> str:
    """Normalize X-From display name by removing Lotus Notes / X.400 tags and formatting."""
    if not raw_x_from or not str(raw_x_from).strip():
        return ""
    s = str(raw_x_from).strip()
    s = NOTES_SUFFIX_RE.sub("", s)
    # Remove trailing '@' domain tags sometimes left in X-From like 'John Doe@ENRON'
    s = re.sub(r"@[A-Za-z0-9._\-]+$", "", s).strip()
    s = s.strip('"').strip("'").strip()
    s = EXTRA_SPACE_RE.sub(" ", s)
    # Convert 'Last, First M.' into 'First M. Last' for canonical comparison
    if "," in s:
        parts = [p.strip() for p in s.split(",", 1)]
        if parts[0] and parts[1] and len(parts[0].split()) <= 2:
            s = f"{parts[1]} {parts[0]}"
    return EXTRA_SPACE_RE.sub(" ", s).strip()


def run_module_a(base_dir: str | Path) -> Dict[str, object]:
    """Execute Module A (Questions 1-4) and persist deduplicated_emails.csv + outputs."""
    base = Path(base_dir)
    clean_csv = base / "data" / "cleaned_emails.csv"
    dedup_csv = base / "data" / "deduplicated_emails.csv"
    charts_dir = base / "output" / "charts"
    tables_dir = base / "output" / "tables"
    results_dir = base / "output" / "results"
    charts_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    print("Loading cleaned_emails.csv for Module A...")
    usecols = [
        "file", "user", "top_folder", "folder_path", "message_id",
        "date_raw", "date_utc", "date_hq", "date_header_local", "tz_label",
        "year", "month", "day", "hour_hq", "hour_header", "weekday_hq",
        "date_parse_ok", "date_in_1999_2002",
        "from_raw", "from_name", "from_email",
        "to_raw", "to_emails", "to_count",
        "cc_raw", "cc_emails", "cc_count",
        "bcc_raw", "bcc_emails", "bcc_count", "recipient_count",
        "subject", "x_from", "x_to", "x_cc", "x_bcc", "x_folder", "x_origin",
        "body_length", "word_count",
        "missing_to", "missing_subject", "missing_body",
        "content_hash", "strict_hash", "parse_error",
    ]
    df = pd.read_csv(clean_csv, usecols=usecols, low_memory=False)
    total_records = len(df)
    print(f"Loaded {total_records:,} records.")

    # ------------------------------------------------------------------
    # Q1: Missing To, Subject, Body and users with most incomplete records
    # ------------------------------------------------------------------
    missing_to_cnt = int(df["missing_to"].sum())
    missing_subj_cnt = int(df["missing_subject"].sum())
    missing_body_cnt = int(df["missing_body"].sum())
    df["any_missing"] = df["missing_to"] | df["missing_subject"] | df["missing_body"]
    df["all_missing"] = df["missing_to"] & df["missing_subject"] & df["missing_body"]
    any_missing_cnt = int(df["any_missing"].sum())
    all_missing_cnt = int(df["all_missing"].sum())

    q1_summary = pd.DataFrame([
        {"field": "Missing To", "count": missing_to_cnt, "pct": round(100 * missing_to_cnt / total_records, 2)},
        {"field": "Missing Subject", "count": missing_subj_cnt, "pct": round(100 * missing_subj_cnt / total_records, 2)},
        {"field": "Missing Body", "count": missing_body_cnt, "pct": round(100 * missing_body_cnt / total_records, 2)},
        {"field": "Any Incomplete (To/Subject/Body)", "count": any_missing_cnt, "pct": round(100 * any_missing_cnt / total_records, 2)},
        {"field": "All Three Missing", "count": all_missing_cnt, "pct": round(100 * all_missing_cnt / total_records, 2)},
    ])
    q1_summary.to_csv(tables_dir / "q01_missing_values_summary.csv", index=False)

    user_missing = (
        df.groupby("user", as_index=False)
        .agg(
            total_records=("file", "count"),
            missing_to=("missing_to", "sum"),
            missing_subject=("missing_subject", "sum"),
            missing_body=("missing_body", "sum"),
            incomplete_records=("any_missing", "sum"),
        )
    )
    user_missing["incomplete_pct"] = (100.0 * user_missing["incomplete_records"] / user_missing["total_records"]).round(2)
    user_missing = user_missing.sort_values("incomplete_records", ascending=False)
    user_missing.to_csv(tables_dir / "q01_top_incomplete_users.csv", index=False)

    # Chart 1: Missing Values
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)
    bars = axes[0].bar(
        ["Missing To", "Missing Subject", "Missing Body", "Any Missing"],
        [missing_to_cnt, missing_subj_cnt, missing_body_cnt, any_missing_cnt],
        color=["#4C72B0", "#DD8452", "#C44E52", "#8172B3"],
    )
    axes[0].set_title("Q1: Missing Header & Body Counts (N = {:,})".format(total_records), fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Number of Emails")
    axes[0].tick_params(axis="x", rotation=15)
    for b in bars:
        h = b.get_height()
        axes[0].text(b.get_x() + b.get_width() / 2, h + total_records * 0.01, f"{int(h):,}\n({100*h/total_records:.1f}%)", ha="center", va="bottom", fontsize=9)
    axes[0].set_ylim(0, max(any_missing_cnt, 1) * 1.18)

    top15_inc = user_missing.head(15).iloc[::-1]
    axes[1].barh(top15_inc["user"], top15_inc["incomplete_records"], color="#C44E52")
    axes[1].set_title("Top 15 Users by Incomplete Email Records", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Incomplete Records (Missing To, Subject, or Body)")
    for idx, val in enumerate(top15_inc["incomplete_records"]):
        axes[1].text(val + 50, idx, f"{int(val):,}", va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(charts_dir / "01_missing_values.png", dpi=300, bbox_inches="tight")
    plt.close()

    # ------------------------------------------------------------------
    # Q2: Dates outside 1999-2002
    # ------------------------------------------------------------------
    df["year_num"] = pd.to_numeric(df["year"], errors="coerce")
    unparseable_dates = int((~df["date_parse_ok"].astype(bool)).sum())
    before_1999 = int((df["date_parse_ok"].astype(bool) & (df["year_num"] < 1999)).sum())
    after_2002 = int((df["date_parse_ok"].astype(bool) & (df["year_num"] > 2002)).sum())
    in_1999_2002 = int(df["date_in_1999_2002"].astype(bool).sum())
    total_outliers = total_records - in_1999_2002

    year_counts = (
        df.assign(year_label=df["year_num"].fillna(-1).astype(int).astype(str).replace("-1", "Unparseable/Invalid"))
        .groupby("year_label", as_index=False)
        .size()
        .rename(columns={"size": "email_count"})
        .sort_values("year_label")
    )
    year_counts["in_1999_2002"] = year_counts["year_label"].isin(["1999", "2000", "2001", "2002"])
    year_counts.to_csv(tables_dir / "q02_date_outliers_by_year.csv", index=False)

    # ------------------------------------------------------------------
    # Q3: Exact duplicate messages stored in different folders
    # ------------------------------------------------------------------
    unique_content_hashes = int(df["content_hash"].nunique())
    unique_strict_hashes = int(df["strict_hash"].nunique())
    dup_count = total_records - unique_content_hashes
    dup_pct_reduction = round(100.0 * dup_count / total_records, 2)

    strict_dup_count = total_records - unique_strict_hashes
    strict_pct_reduction = round(100.0 * strict_dup_count / total_records, 2)

    # Breakdown: duplicates within same user vs across users
    user_hash_unique = len(df[["user", "content_hash"]].drop_duplicates())
    within_user_dups = total_records - user_hash_unique
    cross_user_dups = user_hash_unique - unique_content_hashes

    # Multiplicity distribution
    hash_counts = df["content_hash"].value_counts()
    mult_dist = hash_counts.value_counts().sort_index().head(10)

    # Duplicates by top_folder (how many rows in each folder are non-primary duplicates)
    df["is_duplicate_row"] = df.duplicated(subset=["content_hash"], keep="first")
    folder_dups = (
        df.groupby("top_folder", as_index=False)
        .agg(total_rows=("file", "count"), duplicate_rows=("is_duplicate_row", "sum"))
        .sort_values("total_rows", ascending=False)
        .head(12)
    )
    folder_dups["dup_pct"] = (100.0 * folder_dups["duplicate_rows"] / folder_dups["total_rows"]).round(2)

    q3_summary = pd.DataFrame([
        {"metric": "Original Total Records", "value": total_records},
        {"metric": "Unique Messages (Canonical Content Hash)", "value": unique_content_hashes},
        {"metric": "Exact Duplicate Records Removed", "value": dup_count},
        {"metric": "Percentage Reduction (%)", "value": dup_pct_reduction},
        {"metric": "Within-User Multi-Folder Duplicates", "value": within_user_dups},
        {"metric": "Cross-User Shared Copies", "value": cross_user_dups},
        {"metric": "Unique Messages (Strict Hash incl. Bcc)", "value": unique_strict_hashes},
        {"metric": "Strict Hash Reduction (%)", "value": strict_pct_reduction},
    ])
    q3_summary.to_csv(tables_dir / "q03_duplicate_summary.csv", index=False)
    folder_dups.to_csv(tables_dir / "q03_folder_duplicates.csv", index=False)

    # Create deduplicated_emails.csv preserving full columns from cleaned_emails.csv
    print("Writing deduplicated_emails.csv...")
    keep_mask = ~df["is_duplicate_row"].values
    # Add occurrence count per unique message
    df["duplicate_group_size"] = df["content_hash"].map(hash_counts)
    # Stream cleaned_emails.csv and filter by keep_mask to write deduplicated_emails.csv with body preserved
    first_chunk = True
    offset = 0
    if dedup_csv.exists():
        dedup_csv.unlink()
    for chunk in pd.read_csv(clean_csv, chunksize=50000, low_memory=False):
        n = len(chunk)
        sub_mask = keep_mask[offset : offset + n]
        sub_counts = df["duplicate_group_size"].iloc[offset : offset + n].values[sub_mask]
        dedup_chunk = chunk.loc[sub_mask].copy()
        dedup_chunk["duplicate_group_size"] = sub_counts
        dedup_chunk.to_csv(
            dedup_csv,
            mode="w" if first_chunk else "a",
            header=first_chunk,
            index=False,
            encoding="utf-8",
        )
        first_chunk = False
        offset += n
    print(f"Saved deduplicated_emails.csv with {unique_content_hashes:,} rows ({dup_pct_reduction}% reduction).")

    # Chart 2: Duplicate Analysis
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)
    b1 = axes[0].bar(
        ["Original Records", "Unique Messages\n(Deduplicated)", "Duplicate Copies\nRemoved"],
        [total_records, unique_content_hashes, dup_count],
        color=["#4C72B0", "#55A868", "#C44E52"],
    )
    axes[0].set_title(f"Q3: Exact Email Deduplication ({dup_pct_reduction}% Reduction)", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Number of Records")
    for b in b1:
        h = b.get_height()
        axes[0].text(b.get_x() + b.get_width() / 2, h + total_records * 0.015, f"{int(h):,}\n({100*h/total_records:.1f}%)", ha="center", va="bottom", fontsize=9)
    axes[0].set_ylim(0, total_records * 1.18)

    top_f = folder_dups.head(10).iloc[::-1]
    y_pos = np.arange(len(top_f))
    axes[1].barh(y_pos, top_f["total_rows"] - top_f["duplicate_rows"], label="Kept (Unique)", color="#55A868")
    axes[1].barh(y_pos, top_f["duplicate_rows"], left=(top_f["total_rows"] - top_f["duplicate_rows"]), label="Duplicate Copies", color="#C44E52")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(top_f["top_folder"])
    axes[1].set_title("Top 10 Folders: Unique vs Duplicate Records", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Email Count")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(charts_dir / "02_duplicate_analysis.png", dpi=300, bbox_inches="tight")
    plt.close()

    # ------------------------------------------------------------------
    # Q4: Compare X-From display names with From email addresses
    # ------------------------------------------------------------------
    dedup_df = df.loc[keep_mask, ["from_email", "from_name", "x_from"]].copy()
    dedup_df["from_email_clean"] = dedup_df["from_email"].fillna("").str.strip().str.lower()
    dedup_df["x_from_clean"] = dedup_df["x_from"].fillna("").map(clean_x_from_name)

    valid_pairs = dedup_df[(dedup_df["from_email_clean"] != "") & (dedup_df["x_from_clean"] != "")].copy()
    mapping = (
        valid_pairs.groupby(["x_from_clean", "from_email_clean"], as_index=False)
        .size()
        .rename(columns={"size": "email_count", "x_from_clean": "person_name", "from_email_clean": "email_address"})
        .sort_values("email_count", ascending=False)
    )
    # Build canonical person -> emails summary
    person_email_agg = (
        mapping.groupby("person_name", as_index=False)
        .agg(
            primary_email=("email_address", "first"),
            email_variants=("email_address", lambda x: "; ".join(list(dict.fromkeys(x))[:5])),
            num_email_addresses=("email_address", "nunique"),
            total_sent=("email_count", "sum"),
        )
        .sort_values("total_sent", ascending=False)
    )
    person_email_agg.to_csv(tables_dir / "q04_person_to_email_mapping.csv", index=False)
    mapping.head(1000).to_csv(tables_dir / "q04_xfrom_email_pairs_top1000.csv", index=False)

    unique_from_emails = int(dedup_df["from_email_clean"].replace("", np.nan).nunique())
    unique_x_from_names = int(dedup_df["x_from_clean"].replace("", np.nan).nunique())
    multi_email_persons = int((person_email_agg["num_email_addresses"] > 1).sum())
    email_to_multi_names = int((mapping.groupby("email_address")["person_name"].nunique() > 1).sum())
    missing_x_from = int((dedup_df["x_from_clean"] == "").sum())

    results = {
        "total_records": total_records,
        "parse_errors": int(df["parse_error"].sum()),
        "q1": {
            "missing_to": missing_to_cnt,
            "missing_subject": missing_subj_cnt,
            "missing_body": missing_body_cnt,
            "any_missing": any_missing_cnt,
            "all_missing": all_missing_cnt,
            "top_incomplete_users": user_missing.head(10).to_dict(orient="records"),
        },
        "q2": {
            "in_1999_2002": in_1999_2002,
            "total_outliers": total_outliers,
            "unparseable_dates": unparseable_dates,
            "before_1999": before_1999,
            "after_2002": after_2002,
            "year_distribution": year_counts.to_dict(orient="records"),
        },
        "q3": {
            "original_records": total_records,
            "unique_messages": unique_content_hashes,
            "duplicate_count": dup_count,
            "pct_reduction": dup_pct_reduction,
            "within_user_duplicates": within_user_dups,
            "cross_user_duplicates": cross_user_dups,
            "strict_unique_messages": unique_strict_hashes,
            "strict_pct_reduction": strict_pct_reduction,
            "top_multiplicity": {str(k): int(v) for k, v in mult_dist.items()},
        },
        "q4": {
            "unique_from_emails": unique_from_emails,
            "unique_x_from_names": unique_x_from_names,
            "persons_with_multiple_emails": multi_email_persons,
            "emails_with_multiple_xfrom_names": email_to_multi_names,
            "missing_x_from_in_dedup": missing_x_from,
            "top_person_mappings": person_email_agg.head(15).to_dict(orient="records"),
        },
    }

    with open(results_dir / "module_a_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("Module A completed successfully.")
    return results


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    res = run_module_a(base)
    print(json.dumps({k: v for k, v in res.items() if k != "q2"}, indent=2)[:1500])
