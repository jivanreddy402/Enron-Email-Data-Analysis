"""
Modules B, C, D, E, and F (Questions 5-27) for the Enron Email Dataset.
Generates all required tables (output/tables), charts (output/charts),
and structured metrics (output/results/eda_results.json).
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import community as community_louvain
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import networkx as nx
import nltk
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

sns.set_theme(style="whitegrid", palette="muted")

STANDARD_FOLDERS = {
    "inbox", "sent", "_sent_mail", "sent_items", "deleted_items",
    "all_documents", "discussion_threads", "notes_inbox", "drafts",
    "outbox", "calendar", "contacts", "tasks", "journal", "junk_mail",
}

WEEKDAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

EMAIL_BOILERPLATE_STOPS = {
    "enron", "ect", "hou", "ees", "corp", "com", "net", "org", "www", "http",
    "https", "mailto", "subject", "cc", "bcc", "pm", "am", "fw", "fwd", "re",
    "original", "message", "forwarded", "sent", "please", "thanks", "thank",
    "know", "let", "would", "could", "get", "may", "one", "also", "need",
    "see", "time", "date", "image", "font", "nbsp", "html", "br", "td", "tr",
    "00", "01", "02", "2000", "2001", "2002", "1999",
}

RE_PREFIX_RE = re.compile(r"^\s*re\s*:", re.IGNORECASE)
FW_PREFIX_RE = re.compile(r"^\s*(fw|fwd)\s*:", re.IGNORECASE)
NORM_SUBJ_RE = re.compile(r"^\s*((re|fw|fwd)\s*:\s*)+", re.IGNORECASE)


def load_stopwords(base_dir: Path) -> set[str]:
    """Load English stopwords from local nltk_data if available, else sklearn fallback."""
    local_nltk = base_dir / "data" / "nltk_data"
    if local_nltk.exists():
        nltk.data.path.insert(0, str(local_nltk))
    try:
        from nltk.corpus import stopwords
        sw = set(stopwords.words("english"))
    except Exception:
        sw = set(ENGLISH_STOP_WORDS)
    return sw | set(ENGLISH_STOP_WORDS) | EMAIL_BOILERPLATE_STOPS


def normalize_subject(subj: str) -> str:
    """Strip Re:/Fw:/Fwd: prefixes and collapse whitespace for thread matching."""
    if not isinstance(subj, str) or not subj.strip():
        return ""
    s = NORM_SUBJ_RE.sub("", subj).strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def compute_reply_threads(df_valid: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Identify chronological reply pairs (Q19) and return:
    1) reply_pairs_df: matched (parent_idx -> reply_idx, sender, replier, reply_hours)
    2) has_reply_series: boolean Series aligned to df_valid.index
    """
    work = df_valid[["from_email", "to_emails", "cc_emails", "subject", "date_utc"]].copy()
    work["norm_subj"] = work["subject"].fillna("").map(normalize_subject)
    work["is_re"] = work["subject"].fillna("").str.match(RE_PREFIX_RE)
    work["dt"] = pd.to_datetime(work["date_utc"], errors="coerce")

    # Filter meaningful subjects
    cand = work[(work["norm_subj"].str.len() >= 4) & work["dt"].notna() & (work["from_email"].fillna("") != "")].copy()
    subj_counts = cand["norm_subj"].value_counts()
    # Keep subjects appearing 2..500 times (avoid mega-generic blanks or daily automated alerts)
    valid_subjs = subj_counts[(subj_counts >= 2) & (subj_counts <= 500)].index
    cand = cand[cand["norm_subj"].isin(valid_subjs)].sort_values(["norm_subj", "dt"])

    reply_records = []
    replied_parent_indices = set()

    # Pre-split recipient sets
    to_list = cand["to_emails"].fillna("").str.split(";").tolist()
    cc_list = cand["cc_emails"].fillna("").str.split(";").tolist()
    rec_sets = [set(a for a in (t + c) if a) for t, c in zip(to_list, cc_list)]

    indices = cand.index.to_numpy()
    subjs = cand["norm_subj"].to_numpy()
    dts = cand["dt"].to_numpy()
    senders = cand["from_email"].to_numpy()
    is_res = cand["is_re"].to_numpy()

    n = len(cand)
    i = 0
    while i < n:
        j = i + 1
        while j < n and subjs[j] == subjs[i]:
            j += 1
        # Thread group [i, j)
        for b in range(i + 1, j):
            if not is_res[b]:
                continue
            b_sender = senders[b]
            b_dt = dts[b]
            # Look backwards in the group for the most recent parent A where b_sender was a recipient
            for a in range(b - 1, i - 1, -1):
                if senders[a] == b_sender:
                    continue
                delta_sec = (b_dt - dts[a]) / np.timedelta64(1, "s")
                if delta_sec <= 0:
                    continue
                if delta_sec > 30 * 86400:
                    break
                if b_sender in rec_sets[a]:
                    replied_parent_indices.add(indices[a])
                    reply_records.append({
                        "parent_idx": int(indices[a]),
                        "reply_idx": int(indices[b]),
                        "sender_a": senders[a],
                        "sender_b": b_sender,
                        "norm_subject": subjs[a],
                        "reply_seconds": float(delta_sec),
                        "reply_hours": float(delta_sec / 3600.0),
                    })
                    break
        i = j

    reply_pairs_df = pd.DataFrame(reply_records)
    has_reply = pd.Series(df_valid.index.isin(replied_parent_indices), index=df_valid.index)
    return reply_pairs_df, has_reply


def run_modules_b_to_f(base_dir: str | Path) -> Dict[str, object]:
    """Execute Modules B-F (Questions 5-27) and save charts, tables, and JSON metrics."""
    t_start = time.time()
    base = Path(base_dir)
    clean_csv = base / "data" / "cleaned_emails.csv"
    dedup_csv = base / "data" / "deduplicated_emails.csv"
    charts_dir = base / "output" / "charts"
    tables_dir = base / "output" / "tables"
    results_dir = base / "output" / "results"
    charts_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    print("Loading deduplicated_emails.csv (metadata first)...")
    meta_cols = [
        "file", "user", "top_folder", "folder_path", "date_utc", "date_hq",
        "date_header_local", "tz_label", "year", "month", "day",
        "hour_hq", "hour_header", "weekday_hq", "date_parse_ok", "date_in_1999_2002",
        "from_name", "from_email", "to_emails", "to_count",
        "cc_emails", "cc_count", "bcc_emails", "bcc_count", "recipient_count",
        "subject", "x_from", "body_length", "word_count", "missing_body", "content_hash",
    ]
    df = pd.read_csv(dedup_csv, usecols=meta_cols, low_memory=False)
    df["dt_hq"] = pd.to_datetime(df["date_hq"], errors="coerce")
    df["dt_utc"] = pd.to_datetime(df["date_utc"], errors="coerce")
    df["in_range"] = df["date_in_1999_2002"].astype(bool) & df["dt_hq"].notna()

    df_t = df[df["in_range"]].copy()
    print(f"Deduplicated total: {len(df):,} | Valid 1999-2002 records: {len(df_t):,}")

    results: Dict[str, object] = {
        "dedup_total": int(len(df)),
        "valid_1999_2002": int(len(df_t)),
    }

    # ==================================================================
    # MODULE B: TEMPORAL ANALYSIS (Questions 5-8)
    # ==================================================================
    print("Running Module B (Q5-Q8)...")
    df_t["date_only"] = df_t["dt_hq"].dt.date
    df_t["week_start"] = df_t["dt_hq"].dt.to_period("W").apply(lambda p: p.start_time)
    df_t["year_month"] = df_t["dt_hq"].dt.to_period("M").astype(str)

    daily = df_t.groupby("date_only").size().rename("count").reset_index()
    daily["date_only"] = pd.to_datetime(daily["date_only"])
    daily = daily.sort_values("date_only")
    daily.to_csv(tables_dir / "q05_daily_volume.csv", index=False)

    weekly = df_t.groupby("week_start").size().rename("count").reset_index().sort_values("week_start")
    weekly.to_csv(tables_dir / "q05_weekly_volume.csv", index=False)

    monthly = df_t.groupby("year_month").size().rename("count").reset_index().sort_values("year_month")
    monthly.to_csv(tables_dir / "q05_monthly_volume.csv", index=False)

    oct_dec_2001 = monthly[monthly["year_month"].isin(["2001-09", "2001-10", "2001-11", "2001-12", "2002-01"])].to_dict(orient="records")
    dec2_window = daily[(daily["date_only"] >= "2001-11-25") & (daily["date_only"] <= "2001-12-09")].copy()
    dec2_window["date_str"] = dec2_window["date_only"].dt.strftime("%Y-%m-%d")

    # Chart 3: Daily volume
    fig, ax = plt.subplots(figsize=(14, 5), dpi=300)
    ax.plot(daily["date_only"], daily["count"], color="#4C72B0", linewidth=0.9, label="Daily Emails")
    ax.plot(daily["date_only"], daily["count"].rolling(7, min_periods=1).mean(), color="#C44E52", linewidth=1.6, label="7-Day Moving Avg")
    ax.axvline(pd.Timestamp("2001-12-02"), color="black", linestyle="--", linewidth=1.3, label="Dec 2, 2001 (Bankruptcy Filing)")
    ax.axvspan(pd.Timestamp("2001-10-01"), pd.Timestamp("2001-12-31"), color="#DD8452", alpha=0.18, label="Oct-Dec 2001 Crisis Window")
    ax.set_title("Q5: Daily Email Volume (1999-2002, Enron HQ Time)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Unique Emails per Day")
    ax.legend()
    plt.tight_layout()
    plt.savefig(charts_dir / "03_daily_email_volume.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Chart 4: Weekly volume
    fig, ax = plt.subplots(figsize=(14, 5), dpi=300)
    ax.plot(weekly["week_start"], weekly["count"], color="#2B7BBA", linewidth=1.5)
    ax.fill_between(weekly["week_start"], weekly["count"], color="#2B7BBA", alpha=0.2)
    ax.axvline(pd.Timestamp("2001-12-02"), color="#C44E52", linestyle="--", linewidth=1.5, label="Dec 2, 2001 Bankruptcy")
    ax.set_title("Q5: Weekly Email Volume (1999-2002)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Week")
    ax.set_ylabel("Unique Emails per Week")
    ax.legend()
    plt.tight_layout()
    plt.savefig(charts_dir / "04_weekly_email_volume.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Chart 5: Monthly volume + Oct-Dec 2001 daily zoom
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), dpi=300)
    m_dates = pd.to_datetime(monthly["year_month"] + "-01")
    axes[0].bar(m_dates, monthly["count"], width=22, color="#4C72B0")
    axes[0].axvline(pd.Timestamp("2001-12-01"), color="#C44E52", linestyle="--", linewidth=1.4, label="Dec 2001")
    axes[0].set_title("Monthly Email Volume (1999-2002)", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Emails")
    axes[0].xaxis.set_major_locator(mdates.MonthLocator(interval=4))
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axes[0].tick_params(axis="x", rotation=35)
    axes[0].legend()

    crisis_daily = daily[(daily["date_only"] >= "2001-10-01") & (daily["date_only"] <= "2001-12-31")]
    axes[1].plot(crisis_daily["date_only"], crisis_daily["count"], marker="o", markersize=3, color="#DD8452")
    axes[1].axvline(pd.Timestamp("2001-12-02"), color="black", linestyle="--", linewidth=1.4, label="Dec 2, 2001 (Bankruptcy)")
    axes[1].set_title("Crisis Window Zoom: Oct-Dec 2001 Daily Volume", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Emails")
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    axes[1].tick_params(axis="x", rotation=35)
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(charts_dir / "05_monthly_email_volume.png", dpi=300, bbox_inches="tight")
    plt.close()

    results["q5"] = {
        "oct_dec_2001_monthly": oct_dec_2001,
        "dec2_window": dec2_window[["date_str", "count"]].to_dict(orient="records"),
        "peak_month": monthly.sort_values("count", ascending=False).iloc[0].to_dict(),
    }

    # Q6: After-hours (>8 PM) and weekend emails before bankruptcy (1999-01-01 to 2001-12-01)
    pre_bk = df_t[df_t["dt_hq"] < "2001-12-02"].copy()
    post_bk = df_t[df_t["dt_hq"] >= "2001-12-02"].copy()

    pre_bk["is_after_8pm"] = pre_bk["hour_hq"] >= 20
    pre_bk["is_late_or_early"] = (pre_bk["hour_hq"] >= 20) | (pre_bk["hour_hq"] < 6)
    pre_bk["is_weekend"] = pre_bk["weekday_hq"] >= 5

    # Also compute header-local (-0700/-0800) after-8pm for sensitivity comparison
    pre_after8_hq = int(pre_bk["is_after_8pm"].sum())
    pre_after8_hdr = int((pre_bk["hour_header"] >= 20).sum())
    pre_late_early = int(pre_bk["is_late_or_early"].sum())
    pre_weekend = int(pre_bk["is_weekend"].sum())
    pre_total = len(pre_bk)

    post_after8 = int((post_bk["hour_hq"] >= 20).sum())
    post_weekend = int((post_bk["weekday_hq"] >= 5).sum())

    # Chart 6: After-hours vs working hours
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=300)
    hour_counts = pre_bk["hour_hq"].value_counts().sort_index()
    colors_hr = ["#C44E52" if h >= 20 else ("#DD8452" if h < 6 else "#4C72B0") for h in hour_counts.index]
    axes[0].bar(hour_counts.index, hour_counts.values, color=colors_hr)
    axes[0].set_title("Q6: Hourly Distribution Before Bankruptcy (HQ Time)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Hour of Day (0-23, America/Chicago)")
    axes[0].set_ylabel("Unique Emails")
    axes[0].set_xticks(range(0, 24, 2))

    bars_ah = axes[1].bar(
        ["Working / Daytime\n(06:00-19:59)", "After 8 PM\n(20:00-23:59)", "Late Night\n(00:00-05:59)"],
        [
            int(((pre_bk["hour_hq"] >= 6) & (pre_bk["hour_hq"] < 20)).sum()),
            pre_after8_hq,
            int((pre_bk["hour_hq"] < 6).sum()),
        ],
        color=["#4C72B0", "#C44E52", "#DD8452"],
    )
    axes[1].set_title("Pre-Bankruptcy Working vs After-Hours Split", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Emails")
    for b in bars_ah:
        h = b.get_height()
        axes[1].text(b.get_x() + b.get_width() / 2, h + pre_total * 0.01, f"{int(h):,}\n({100*h/pre_total:.1f}%)", ha="center", va="bottom", fontsize=9)
    axes[1].set_ylim(0, pre_total * 0.95)
    plt.tight_layout()
    plt.savefig(charts_dir / "06_after_hours_vs_working.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Chart 7: Weekend vs Weekday
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=300)
    wd_counts = pre_bk["weekday_hq"].value_counts().reindex(range(7), fill_value=0)
    wd_colors = ["#4C72B0"] * 5 + ["#C44E52"] * 2
    axes[0].bar(WEEKDAY_NAMES, wd_counts.values, color=wd_colors)
    axes[0].set_title("Q6: Emails by Day of Week (Pre-Bankruptcy)", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Unique Emails")

    b_wk = axes[1].bar(
        ["Weekday (Mon-Fri)", "Weekend (Sat-Sun)"],
        [pre_total - pre_weekend, pre_weekend],
        color=["#4C72B0", "#C44E52"],
    )
    axes[1].set_title("Pre-Bankruptcy Weekday vs Weekend Split", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Emails")
    for b in b_wk:
        h = b.get_height()
        axes[1].text(b.get_x() + b.get_width() / 2, h + pre_total * 0.015, f"{int(h):,}\n({100*h/pre_total:.1f}%)", ha="center", va="bottom", fontsize=9)
    axes[1].set_ylim(0, pre_total * 1.1)
    plt.tight_layout()
    plt.savefig(charts_dir / "07_weekend_vs_weekday.png", dpi=300, bbox_inches="tight")
    plt.close()

    results["q6"] = {
        "pre_bankruptcy_total": pre_total,
        "after_8pm_hq_count": pre_after8_hq,
        "after_8pm_hq_pct": round(100.0 * pre_after8_hq / pre_total, 2),
        "after_8pm_header_pct": round(100.0 * pre_after8_hdr / pre_total, 2),
        "after_8pm_or_before_6am_count": pre_late_early,
        "after_8pm_or_before_6am_pct": round(100.0 * pre_late_early / pre_total, 2),
        "weekend_count": pre_weekend,
        "weekend_pct": round(100.0 * pre_weekend / pre_total, 2),
        "post_bankruptcy_total": len(post_bk),
        "post_after_8pm_pct": round(100.0 * post_after8 / max(len(post_bk), 1), 2),
        "post_weekend_pct": round(100.0 * post_weekend / max(len(post_bk), 1), 2),
    }

    # Q7: Hour x Weekday heatmap (company + top 5 senders)
    heat = (
        df_t.groupby(["weekday_hq", "hour_hq"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=range(7), columns=range(24), fill_value=0)
    )
    heat.index = WEEKDAY_NAMES
    fig, ax = plt.subplots(figsize=(14, 5), dpi=300)
    sns.heatmap(heat, cmap="YlGnBu", ax=ax, cbar_kws={"label": "Email Count"})
    ax.set_title("Q7: Company-Wide Hour x Weekday Email Heatmap (Enron HQ Time)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Hour of Day (0-23)")
    ax.set_ylabel("Day of Week")
    plt.tight_layout()
    plt.savefig(charts_dir / "08_hour_weekday_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close()

    top5_senders = (
        df_t[df_t["from_email"].fillna("") != ""]["from_email"]
        .value_counts()
        .head(5)
        .index.tolist()
    )
    fig, axes = plt.subplots(5, 1, figsize=(13, 15), dpi=300)
    for idx, sender in enumerate(top5_senders):
        sub = df_t[df_t["from_email"] == sender]
        h_s = (
            sub.groupby(["weekday_hq", "hour_hq"])
            .size()
            .unstack(fill_value=0)
            .reindex(index=range(7), columns=range(24), fill_value=0)
        )
        h_s.index = WEEKDAY_NAMES
        sns.heatmap(h_s, cmap="YlOrRd", ax=axes[idx], cbar_kws={"label": "Count"})
        axes[idx].set_title(f"{sender} (n = {len(sub):,})", fontsize=11, fontweight="bold")
        axes[idx].set_xlabel("" if idx < 4 else "Hour of Day")
        axes[idx].set_ylabel("Day")
    plt.suptitle("Q7: Hour x Weekday Heatmaps for Top 5 Senders", fontsize=14, fontweight="bold", y=1.005)
    plt.tight_layout()
    plt.savefig(charts_dir / "08b_top5_senders_heatmaps.png", dpi=300, bbox_inches="tight")
    plt.close()
    results["q7"] = {"top5_senders": top5_senders}

    # Q8: Highest-volume email day & top subjects on that day
    peak_row = daily.sort_values("count", ascending=False).iloc[0]
    peak_date = peak_row["date_only"].date()
    peak_day_df = df_t[df_t["date_only"] == peak_date]
    peak_subjects = (
        peak_day_df["subject"]
        .fillna("(No Subject)")
        .replace("", "(No Subject)")
        .value_counts()
        .head(15)
        .reset_index()
    )
    peak_subjects.columns = ["subject", "count"]
    peak_subjects.to_csv(tables_dir / "q08_peak_day_subjects.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
    top_ps = peak_subjects.head(10).iloc[::-1]
    ax.barh(top_ps["subject"].str.slice(0, 55), top_ps["count"], color="#4C72B0")
    ax.set_title(f"Q8: Top Subjects on Peak Day ({peak_date}, N = {int(peak_row['count']):,})", fontsize=12, fontweight="bold")
    ax.set_xlabel("Email Count")
    plt.tight_layout()
    plt.savefig(charts_dir / "08c_peak_day_subjects.png", dpi=300, bbox_inches="tight")
    plt.close()

    results["q8"] = {
        "peak_date": str(peak_date),
        "peak_count": int(peak_row["count"]),
        "top_subjects": peak_subjects.head(10).to_dict(orient="records"),
    }

    # ==================================================================
    # MODULE C: SENDER, RECIPIENT AND NETWORK ANALYSIS (Questions 9-14)
    # ==================================================================
    print("Running Module C (Q9-Q14)...")
    sender_counts = df[df["from_email"].fillna("") != ""]["from_email"].value_counts()
    top20_senders = sender_counts.head(20).reset_index()
    top20_senders.columns = ["email", "sent_count"]
    top20_senders.to_csv(tables_dir / "q09_top20_senders.csv", index=False)

    # Explode recipients across To + Cc + Bcc
    rec_lists = []
    for col in ["to_emails", "cc_emails", "bcc_emails"]:
        s = df[col].dropna()
        s = s[s != ""]
        exploded = s.str.split(";").explode()
        rec_lists.append(exploded[exploded != ""])
    all_recs = pd.concat(rec_lists, ignore_index=True)
    rec_counts = all_recs.value_counts()
    top20_receivers = rec_counts.head(20).reset_index()
    top20_receivers.columns = ["email", "received_count"]
    top20_receivers.to_csv(tables_dir / "q09_top20_receivers.csv", index=False)

    overlap_top20 = sorted(set(top20_senders["email"]).intersection(set(top20_receivers["email"])))

    # Chart 9: Top 20 Senders
    fig, ax = plt.subplots(figsize=(11, 6.5), dpi=300)
    t20s = top20_senders.iloc[::-1]
    ax.barh(t20s["email"], t20s["sent_count"], color="#4C72B0")
    ax.set_title("Q9: Top 20 Email Senders (Deduplicated Dataset)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Emails Sent")
    for idx, val in enumerate(t20s["sent_count"]):
        ax.text(val + 30, idx, f"{int(val):,}", va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(charts_dir / "09_top20_senders.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Chart 10: Top 20 Recipients
    fig, ax = plt.subplots(figsize=(11, 6.5), dpi=300)
    t20r = top20_receivers.iloc[::-1]
    ax.barh(t20r["email"], t20r["received_count"], color="#55A868")
    ax.set_title("Q9: Top 20 Email Recipients (To + Cc + Bcc)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Emails Received")
    for idx, val in enumerate(t20r["received_count"]):
        ax.text(val + 50, idx, f"{int(val):,}", va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(charts_dir / "10_top20_recipients.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Q10: Top 1% of senders contribution
    n_unique_senders = len(sender_counts)
    top1_pct_k = max(1, int(np.ceil(0.01 * n_unique_senders)))
    top1_pct_emails = int(sender_counts.iloc[:top1_pct_k].sum())
    total_valid_sent = int(sender_counts.sum())
    top1_pct_share = round(100.0 * top1_pct_emails / total_valid_sent, 2)

    results["q9"] = {
        "top20_senders": top20_senders.to_dict(orient="records"),
        "top20_receivers": top20_receivers.to_dict(orient="records"),
        "overlap_count": len(overlap_top20),
        "overlap_emails": overlap_top20,
    }
    results["q10"] = {
        "unique_senders": n_unique_senders,
        "top_1pct_sender_count": top1_pct_k,
        "top_1pct_emails": top1_pct_emails,
        "total_emails_with_sender": total_valid_sent,
        "top_1pct_share_pct": top1_pct_share,
    }

    # Q11 & Q12 & Q13: Sender-Recipient Communication Graph
    print("Building sender-recipient communication graph...")
    edge_counter: Counter[Tuple[str, str]] = Counter()
    valid_net = df[(df["from_email"].fillna("") != "") & ((df["to_emails"].fillna("") != "") | (df["cc_emails"].fillna("") != ""))]
    # Limit to recipient_count <= 100 to prevent giant corporate mailing blasts from creating O(N^2) cliques while keeping real communication
    # Note: we report both full edge count and communication graph filter!
    for f_email, to_str, cc_str in zip(
        valid_net["from_email"].tolist(),
        valid_net["to_emails"].fillna("").tolist(),
        valid_net["cc_emails"].fillna("").tolist(),
    ):
        recs = set()
        if to_str:
            recs.update(r for r in to_str.split(";") if r)
        if cc_str:
            recs.update(r for r in cc_str.split(";") if r)
        recs.discard(f_email)
        if len(recs) > 100:
            continue
        for r in recs:
            edge_counter[(f_email, r)] += 1

    G_dir = nx.DiGraph()
    for (u, v), w in edge_counter.items():
        G_dir.add_edge(u, v, weight=w)

    # Undirected weighted graph
    G_undir = nx.Graph()
    for (u, v), w in edge_counter.items():
        if G_undir.has_edge(u, v):
            G_undir[u][v]["weight"] += w
        else:
            G_undir.add_edge(u, v, weight=w)

    # Core Enron internal subgraph for Louvain & Betweenness (fast, meaningful)
    enron_nodes = [n for n in G_undir.nodes() if n.endswith("@enron.com")]
    G_enron = G_undir.subgraph(enron_nodes).copy()
    # Keep active internal core (weight >= 2 or degree >= 2)
    core_edges = [(u, v) for u, v, d in G_enron.edges(data=True) if d["weight"] >= 2]
    G_core = G_enron.edge_subgraph(core_edges).copy()

    deg_cent = nx.degree_centrality(G_dir)
    pagerank = nx.pagerank(G_dir, weight="weight")
    # Approximate betweenness on top-degree core (k=250 pivots) for runtime efficiency
    bet_cent = nx.betweenness_centrality(G_core, k=min(250, G_core.number_of_nodes()), weight=None, seed=42)

    cent_df = pd.DataFrame({
        "email": list(G_dir.nodes()),
        "in_degree": [G_dir.in_degree(n) for n in G_dir.nodes()],
        "out_degree": [G_dir.out_degree(n) for n in G_dir.nodes()],
        "weighted_degree": [G_undir.degree(n, weight="weight") for n in G_undir.nodes()],
        "degree_centrality": [deg_cent.get(n, 0.0) for n in G_dir.nodes()],
        "pagerank": [pagerank.get(n, 0.0) for n in G_dir.nodes()],
        "betweenness_centrality": [bet_cent.get(n, 0.0) for n in G_dir.nodes()],
    })
    cent_df_sorted = cent_df.sort_values("pagerank", ascending=False)
    cent_df_sorted.head(50).to_csv(tables_dir / "q11_centrality_top50.csv", index=False)

    # Chart 12: Centrality Comparison
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), dpi=300)
    top_deg = cent_df.sort_values("degree_centrality", ascending=False).head(10).iloc[::-1]
    top_bet = cent_df.sort_values("betweenness_centrality", ascending=False).head(10).iloc[::-1]
    top_pr = cent_df.sort_values("pagerank", ascending=False).head(10).iloc[::-1]

    axes[0].barh(top_deg["email"].str.replace("@enron.com", ""), top_deg["degree_centrality"], color="#4C72B0")
    axes[0].set_title("Top 10 by Degree Centrality", fontsize=11, fontweight="bold")
    axes[1].barh(top_bet["email"].str.replace("@enron.com", ""), top_bet["betweenness_centrality"], color="#DD8452")
    axes[1].set_title("Top 10 by Betweenness Centrality", fontsize=11, fontweight="bold")
    axes[2].barh(top_pr["email"].str.replace("@enron.com", ""), top_pr["pagerank"], color="#55A868")
    axes[2].set_title("Top 10 by PageRank", fontsize=11, fontweight="bold")
    plt.suptitle("Q11: Sender-Recipient Network Centrality Comparison", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(charts_dir / "12_centrality_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Q12: Top 20 most frequent two-way communication pairs
    pair_rows = []
    seen_pairs = set()
    for (u, v), w_uv in edge_counter.items():
        pair = (min(u, v), max(u, v))
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        w_vu = edge_counter.get((pair[1], pair[0]), 0)
        w_ab = edge_counter.get((pair[0], pair[1]), 0)
        if w_ab > 0 and w_vu > 0:
            pair_rows.append({
                "person_a": pair[0],
                "person_b": pair[1],
                "a_to_b": w_ab,
                "b_to_a": w_vu,
                "total_two_way": w_ab + w_vu,
                "min_directional": min(w_ab, w_vu),
            })
    pairs_df = pd.DataFrame(pair_rows).sort_values("total_two_way", ascending=False)
    pairs_df.head(50).to_csv(tables_dir / "q12_top_two_way_pairs.csv", index=False)

    # Chart 13: Top 20 two-way pairs
    fig, ax = plt.subplots(figsize=(12, 7), dpi=300)
    t20p = pairs_df.head(20).iloc[::-1]
    labels_p = (t20p["person_a"].str.replace("@enron.com", "") + " <-> " + t20p["person_b"].str.replace("@enron.com", ""))
    ax.barh(labels_p, t20p["a_to_b"], label="A -> B", color="#4C72B0")
    ax.barh(labels_p, t20p["b_to_a"], left=t20p["a_to_b"], label="B -> A", color="#DD8452")
    ax.set_title("Q12: Top 20 Most Frequent Two-Way Communication Pairs", fontsize=13, fontweight="bold")
    ax.set_xlabel("Total Two-Way Emails")
    ax.legend()
    plt.tight_layout()
    plt.savefig(charts_dir / "13_top_communication_pairs.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Q13: Louvain community detection
    partition = community_louvain.best_partition(G_core, weight="weight", random_state=42)
    modularity = community_louvain.modularity(partition, G_core, weight="weight")
    comm_series = pd.Series(partition, name="community")
    comm_sizes = comm_series.value_counts().reset_index()
    comm_sizes.columns = ["community_id", "node_count"]

    # Characterize top 8 communities by top members and top subject keywords
    comm_profiles = []
    node_to_comm = partition
    for cid in comm_sizes.head(8)["community_id"]:
        members = [n for n, c in node_to_comm.items() if c == cid]
        top_members = sorted(members, key=lambda n: G_core.degree(n, weight="weight"), reverse=True)[:5]
        sub_msgs = df[df["from_email"].isin(members)]["subject"].dropna().head(2000)
        words = Counter()
        for s in sub_msgs:
            for w in re.findall(r"[a-z]{4,}", str(s).lower()):
                if w not in EMAIL_BOILERPLATE_STOPS and w not in {"with", "from", "this", "that", "your", "will", "have"}:
                    words[w] += 1
        comm_profiles.append({
            "community_id": int(cid),
            "size": len(members),
            "top_members": [m.replace("@enron.com", "") for m in top_members],
            "top_subject_terms": [w for w, _ in words.most_common(6)],
        })
    pd.DataFrame(comm_profiles).to_csv(tables_dir / "q13_louvain_communities.csv", index=False)

    # Chart 11: Communication Network Graph (top 100 internal nodes by weighted degree)
    top100_nodes = [n for n, _ in sorted(G_core.degree(weight="weight"), key=lambda x: x[1], reverse=True)[:100]]
    G_vis = G_core.subgraph(top100_nodes).copy()
    fig, ax = plt.subplots(figsize=(13, 10), dpi=300)
    pos = nx.spring_layout(G_vis, k=0.45, seed=42, weight="weight")
    node_comms = [partition.get(n, 0) for n in G_vis.nodes()]
    node_sizes = [max(60, min(1400, G_vis.degree(n, weight="weight") * 0.25)) for n in G_vis.nodes()]
    edge_widths = [max(0.2, min(3.0, d["weight"] / 80.0)) for _, _, d in G_vis.edges(data=True)]
    nx.draw_networkx_edges(G_vis, pos, alpha=0.22, width=edge_widths, edge_color="#888888", ax=ax)
    nx.draw_networkx_nodes(G_vis, pos, node_color=node_comms, cmap=plt.cm.tab10, node_size=node_sizes, alpha=0.88, ax=ax)
    top20_vis = {n: n.replace("@enron.com", "") for n in top100_nodes[:20]}
    nx.draw_networkx_labels(G_vis, pos, labels=top20_vis, font_size=8, font_weight="bold", ax=ax)
    ax.set_title(f"Q11 & Q13: Enron Core Communication Network (Top 100 Nodes, Louvain Modularity = {modularity:.3f})", fontsize=13, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(charts_dir / "11_communication_network.png", dpi=300, bbox_inches="tight")
    plt.close()

    results["q11"] = {
        "total_nodes": G_dir.number_of_nodes(),
        "total_directed_edges": G_dir.number_of_edges(),
        "core_enron_nodes": G_core.number_of_nodes(),
        "core_enron_edges": G_core.number_of_edges(),
        "top10_degree": cent_df.sort_values("degree_centrality", ascending=False).head(10)[["email", "degree_centrality", "in_degree", "out_degree"]].to_dict(orient="records"),
        "top10_betweenness": cent_df.sort_values("betweenness_centrality", ascending=False).head(10)[["email", "betweenness_centrality"]].to_dict(orient="records"),
        "top10_pagerank": cent_df.sort_values("pagerank", ascending=False).head(10)[["email", "pagerank"]].to_dict(orient="records"),
    }
    results["q12"] = {
        "total_two_way_pairs": len(pairs_df),
        "top20_pairs": pairs_df.head(20).to_dict(orient="records"),
    }
    results["q13"] = {
        "num_communities": int(comm_series.nunique()),
        "modularity": round(float(modularity), 4),
        "top_communities": comm_profiles,
    }

    # Q14: Key executive contact network before and after October 2001
    # Select highest-frequency individual @enron.com sender in 1999-2002 with activity both before & after Oct 2001
    pre_oct = df_t[df_t["dt_hq"] < "2001-10-01"]
    post_oct = df_t[df_t["dt_hq"] >= "2001-10-01"]
    pre_s = pre_oct[pre_oct["from_email"].str.endswith("@enron.com", na=False)]["from_email"].value_counts()
    post_s = post_oct[post_oct["from_email"].str.endswith("@enron.com", na=False)]["from_email"].value_counts()
    # Pick top sender with at least 200 emails in BOTH periods (excludes one-off bots)
    both_active = [e for e in sender_counts.index if e.endswith("@enron.com") and pre_s.get(e, 0) >= 200 and post_s.get(e, 0) >= 200 and "announcements" not in e]
    selected_exec = both_active[0] if both_active else sender_counts.index[0]

    def get_contacts(sub_df: pd.DataFrame, target: str) -> Counter:
        c = Counter()
        sent_rows = sub_df[sub_df["from_email"] == target]
        for col in ["to_emails", "cc_emails"]:
            for val in sent_rows[col].dropna():
                for addr in str(val).split(";"):
                    if addr and addr != target:
                        c[addr] += 1
        rec_rows = sub_df[sub_df["to_emails"].fillna("").str.contains(re.escape(target), regex=True)]
        for addr in rec_rows["from_email"].dropna():
            if addr and addr != target:
                c[addr] += 1
        return c

    c_before = get_contacts(pre_oct, selected_exec)
    c_after = get_contacts(post_oct, selected_exec)
    set_b, set_a = set(c_before.keys()), set(c_after.keys())
    shared_contacts = set_b.intersection(set_a)
    jaccard_ba = len(shared_contacts) / max(len(set_b.union(set_a)), 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=300)
    axes[0].bar(
        ["Before Oct 2001\n(Contacts)", "After Oct 2001\n(Contacts)", "Retained\n(Shared)", "New After\nOct 2001"],
        [len(set_b), len(set_a), len(shared_contacts), len(set_a - set_b)],
        color=["#4C72B0", "#DD8452", "#55A868", "#8172B3"],
    )
    axes[0].set_title(f"Q14: {selected_exec} Contact Network Shift", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Unique Contacts")

    exec_monthly = df_t[df_t["from_email"] == selected_exec].groupby("year_month").size().reindex(monthly["year_month"], fill_value=0)
    axes[1].plot(pd.to_datetime(exec_monthly.index + "-01"), exec_monthly.values, marker="o", markersize=3, color="#C44E52")
    axes[1].axvline(pd.Timestamp("2001-10-01"), color="black", linestyle="--", label="Oct 1, 2001")
    axes[1].set_title(f"{selected_exec} Monthly Sent Volume", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Sent Emails")
    axes[1].xaxis.set_major_locator(mdates.MonthLocator(interval=5))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axes[1].tick_params(axis="x", rotation=35)
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(charts_dir / "14b_executive_network_shift.png", dpi=300, bbox_inches="tight")
    plt.close()

    results["q14"] = {
        "selected_executive": selected_exec,
        "sent_before_oct2001": int(pre_s.get(selected_exec, 0)),
        "sent_after_oct2001": int(post_s.get(selected_exec, 0)),
        "unique_contacts_before": len(set_b),
        "unique_contacts_after": len(set_a),
        "shared_contacts": len(shared_contacts),
        "new_contacts_after": len(set_a - set_b),
        "dropped_contacts": len(set_b - set_a),
        "jaccard_similarity": round(jaccard_ba, 4),
        "top_contacts_before": c_before.most_common(10),
        "top_contacts_after": c_after.most_common(10),
    }

    # ==================================================================
    # MODULE D: EMAIL BEHAVIOUR (Questions 15-19)
    # ==================================================================
    print("Running Module D (Q15-Q19)...")
    # Q15: Recipient count distribution & mass emails
    rec_nonzero = df[df["recipient_count"] > 0]["recipient_count"]
    mass10 = df[df["recipient_count"] >= 10]
    mass20 = df[df["recipient_count"] >= 20]
    top_mass_senders = (
        mass10[mass10["from_email"].fillna("") != ""]
        .groupby("from_email", as_index=False)
        .agg(mass_email_count=("file", "count"), max_recipients=("recipient_count", "max"), avg_recipients=("recipient_count", "mean"))
        .sort_values("mass_email_count", ascending=False)
        .head(15)
    )
    top_mass_senders.to_csv(tables_dir / "q15_mass_email_senders.csv", index=False)

    # Chart 14: Recipient-count distribution
    buckets = pd.cut(
        df["recipient_count"],
        bins=[-1, 0, 1, 5, 20, 50, 100000],
        labels=["0 (Missing)", "1", "2-5", "6-20", "21-50", "51+"],
    ).value_counts().reindex(["0 (Missing)", "1", "2-5", "6-20", "21-50", "51+"])
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=300)
    axes[0].bar(buckets.index.astype(str), buckets.values, color="#4C72B0")
    axes[0].set_title("Q15: Recipient Count Distribution (To + Cc + Bcc)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Recipients per Email")
    axes[0].set_ylabel("Email Count")
    for idx, val in enumerate(buckets.values):
        axes[0].text(idx, val + len(df) * 0.01, f"{int(val):,}", ha="center", fontsize=8)

    tm = top_mass_senders.head(10).iloc[::-1]
    axes[1].barh(tm["from_email"], tm["mass_email_count"], color="#DD8452")
    axes[1].set_title("Top 10 Mass Email Senders (10+ Recipients)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Mass Emails Sent")
    plt.tight_layout()
    plt.savefig(charts_dir / "14_recipient_count_distribution.png", dpi=300, bbox_inches="tight")
    plt.close()

    results["q15"] = {
        "mean_recipients": round(float(df["recipient_count"].mean()), 2),
        "median_recipients": float(df["recipient_count"].median()),
        "p90_recipients": float(df["recipient_count"].quantile(0.90)),
        "p99_recipients": float(df["recipient_count"].quantile(0.99)),
        "max_recipients": int(df["recipient_count"].max()),
        "mass_10plus_count": int(len(mass10)),
        "mass_20plus_count": int(len(mass20)),
        "top_mass_senders": top_mass_senders.head(10).to_dict(orient="records"),
    }

    # Q16: Bcc usage
    has_bcc = df[df["bcc_count"] > 0]
    top_bcc_users = (
        has_bcc[has_bcc["from_email"].fillna("") != ""]
        .groupby("from_email", as_index=False)
        .agg(bcc_emails_sent=("file", "count"), avg_bcc_recipients=("bcc_count", "mean"))
        .sort_values("bcc_emails_sent", ascending=False)
        .head(15)
    )
    top_bcc_users.to_csv(tables_dir / "q16_top_bcc_users.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
    tb = top_bcc_users.head(12).iloc[::-1]
    ax.barh(tb["from_email"], tb["bcc_emails_sent"], color="#8172B3")
    ax.set_title(f"Q16: Top Frequent Bcc Senders (Overall Bcc Usage = {100*len(has_bcc)/len(df):.2f}%)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Emails with Bcc")
    plt.tight_layout()
    plt.savefig(charts_dir / "16b_bcc_usage.png", dpi=300, bbox_inches="tight")
    plt.close()

    results["q16"] = {
        "bcc_email_count": int(len(has_bcc)),
        "bcc_usage_pct": round(100.0 * len(has_bcc) / len(df), 2),
        "avg_bcc_when_used": round(float(has_bcc["bcc_count"].mean()), 2) if len(has_bcc) else 0.0,
        "top_bcc_users": top_bcc_users.head(10).to_dict(orient="records"),
    }

    # Q17: External-domain email percentages and most contacted external domains
    from_domains = df["from_email"].fillna("").str.split("@").str[-1].str.lower()
    is_ext_sender = (from_domains != "") & (from_domains != "enron.com")

    ext_domain_counter: Counter[str] = Counter()
    has_ext_recipient = np.zeros(len(df), dtype=bool)
    for idx, (to_s, cc_s, bcc_s) in enumerate(zip(
        df["to_emails"].fillna("").tolist(),
        df["cc_emails"].fillna("").tolist(),
        df["bcc_emails"].fillna("").tolist(),
    )):
        found_ext = False
        for block in (to_s, cc_s, bcc_s):
            if not block:
                continue
            for addr in block.split(";"):
                if "@" in addr:
                    dom = addr.split("@")[-1].lower().strip()
                    if dom and dom != "enron.com":
                        ext_domain_counter[dom] += 1
                        found_ext = True
        has_ext_recipient[idx] = found_ext

    any_external = is_ext_sender.values | has_ext_recipient
    ext_dom_df = pd.DataFrame(ext_domain_counter.most_common(20), columns=["domain", "recipient_mentions"])
    ext_dom_df.to_csv(tables_dir / "q17_top_external_domains.csv", index=False)

    # Chart 15: External domains
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)
    internal_only = int((~any_external).sum())
    ext_any_cnt = int(any_external.sum())
    b_ext = axes[0].bar(["Internal Enron Only", "External Involvement\n(Sender or Recipient)"], [internal_only, ext_any_cnt], color=["#4C72B0", "#DD8452"])
    axes[0].set_title("Q17: Internal vs External Email Share", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Unique Emails")
    for b in b_ext:
        h = b.get_height()
        axes[0].text(b.get_x() + b.get_width() / 2, h + len(df) * 0.015, f"{int(h):,}\n({100*h/len(df):.1f}%)", ha="center", fontsize=9)
    axes[0].set_ylim(0, len(df) * 1.1)

    t15d = ext_dom_df.head(15).iloc[::-1]
    axes[1].barh(t15d["domain"], t15d["recipient_mentions"], color="#55A868")
    axes[1].set_title("Top 15 Most Contacted External Domains", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Recipient Mentions (To + Cc + Bcc)")
    plt.tight_layout()
    plt.savefig(charts_dir / "15_external_domains.png", dpi=300, bbox_inches="tight")
    plt.close()

    results["q17"] = {
        "external_sender_pct": round(100.0 * is_ext_sender.sum() / len(df), 2),
        "external_recipient_pct": round(100.0 * has_ext_recipient.sum() / len(df), 2),
        "any_external_pct": round(100.0 * ext_any_cnt / len(df), 2),
        "top_external_domains": ext_dom_df.head(15).to_dict(orient="records"),
    }

    # Q18: Re:, Fw:, Fwd: percentages and user comparison
    subj_s = df["subject"].fillna("")
    df["is_re"] = subj_s.str.match(RE_PREFIX_RE)
    df["is_fw"] = subj_s.str.match(FW_PREFIX_RE)
    re_cnt = int(df["is_re"].sum())
    fw_cnt = int(df["is_fw"].sum())
    reg_cnt = len(df) - re_cnt - fw_cnt

    top_u_rf = (
        df[df["from_email"].isin(sender_counts.head(12).index)]
        .groupby("from_email", as_index=False)
        .agg(total=("file", "count"), re_pct=("is_re", lambda x: 100 * x.mean()), fw_pct=("is_fw", lambda x: 100 * x.mean()))
        .sort_values("total", ascending=False)
    )
    top_u_rf.to_csv(tables_dir / "q18_reply_forward_by_user.csv", index=False)

    # Chart 16: Reply vs Forward
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)
    b_rf = axes[0].bar(["Original / Other", "Reply (Re:)", "Forward (Fw:/Fwd:)"], [reg_cnt, re_cnt, fw_cnt], color=["#4C72B0", "#55A868", "#DD8452"])
    axes[0].set_title("Q18: Subject Prefix Breakdown", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Unique Emails")
    for b in b_rf:
        h = b.get_height()
        axes[0].text(b.get_x() + b.get_width() / 2, h + len(df) * 0.015, f"{int(h):,}\n({100*h/len(df):.1f}%)", ha="center", fontsize=9)
    axes[0].set_ylim(0, len(df) * 1.1)

    u_plot = top_u_rf.iloc[::-1]
    y_u = np.arange(len(u_plot))
    axes[1].barh(y_u, u_plot["re_pct"], label="Re: %", color="#55A868")
    axes[1].barh(y_u, u_plot["fw_pct"], left=u_plot["re_pct"], label="Fw/Fwd: %", color="#DD8452")
    axes[1].set_yticks(y_u)
    axes[1].set_yticklabels(u_plot["from_email"].str.replace("@enron.com", ""))
    axes[1].set_title("Reply & Forward Share Across Top 12 Senders", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Percentage of Sent Emails (%)")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(charts_dir / "16_reply_vs_forward.png", dpi=300, bbox_inches="tight")
    plt.close()

    results["q18"] = {
        "re_count": re_cnt,
        "re_pct": round(100.0 * re_cnt / len(df), 2),
        "fw_count": fw_cnt,
        "fw_pct": round(100.0 * fw_cnt / len(df), 2),
        "regular_pct": round(100.0 * reg_cnt / len(df), 2),
    }

    # Q19: Average reply time using matched subject threads & chronological records
    print("Computing Q19 reply threads...")
    reply_pairs_df, has_reply_t = compute_reply_threads(df_t)
    reply_pairs_df.to_csv(tables_dir / "q19_reply_pairs_sample.csv", index=False)

    if len(reply_pairs_df) > 0:
        pair_rt = (
            reply_pairs_df.assign(
                p1=np.minimum(reply_pairs_df["sender_a"], reply_pairs_df["sender_b"]),
                p2=np.maximum(reply_pairs_df["sender_a"], reply_pairs_df["sender_b"]),
            )
            .groupby(["p1", "p2"], as_index=False)
            .agg(
                reply_count=("reply_hours", "count"),
                mean_hours=("reply_hours", "mean"),
                median_hours=("reply_hours", "median"),
            )
            .sort_values("reply_count", ascending=False)
        )
        pair_rt.head(30).to_csv(tables_dir / "q19_top_pair_reply_times.csv", index=False)

        fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=300)
        rt_hrs = reply_pairs_df["reply_hours"].clip(upper=72)
        axes[0].hist(rt_hrs, bins=48, color="#4C72B0", edgecolor="white")
        axes[0].axvline(reply_pairs_df["reply_hours"].median(), color="#C44E52", linestyle="--", label=f"Median = {reply_pairs_df['reply_hours'].median():.2f}h")
        axes[0].set_title("Q19: Estimated Reply Time Distribution (Clipped at 72h)", fontsize=12, fontweight="bold")
        axes[0].set_xlabel("Reply Time (Hours)")
        axes[0].set_ylabel("Matched Reply Pairs")
        axes[0].legend()

        top_rt = pair_rt[pair_rt["reply_count"] >= 10].head(10).iloc[::-1]
        if len(top_rt) > 0:
            lbl = top_rt["p1"].str.replace("@enron.com", "") + " <-> " + top_rt["p2"].str.replace("@enron.com", "")
            axes[1].barh(lbl, top_rt["median_hours"], color="#55A868")
            axes[1].set_title("Median Reply Time (Top Frequent Pairs, n>=10)", fontsize=12, fontweight="bold")
            axes[1].set_xlabel("Median Reply Time (Hours)")
        plt.tight_layout()
        plt.savefig(charts_dir / "19b_reply_time_distribution.png", dpi=300, bbox_inches="tight")
        plt.close()

        results["q19"] = {
            "matched_replies": int(len(reply_pairs_df)),
            "mean_reply_hours": round(float(reply_pairs_df["reply_hours"].mean()), 2),
            "median_reply_hours": round(float(reply_pairs_df["reply_hours"].median()), 2),
            "p25_reply_hours": round(float(reply_pairs_df["reply_hours"].quantile(0.25)), 2),
            "p75_reply_hours": round(float(reply_pairs_df["reply_hours"].quantile(0.75)), 2),
            "p90_reply_hours": round(float(reply_pairs_df["reply_hours"].quantile(0.90)), 2),
            "top_pairs": pair_rt.head(10).to_dict(orient="records"),
        }
    else:
        results["q19"] = {"matched_replies": 0}

    # ==================================================================
    # MODULE E: NLP AND TEXT MINING (Questions 20-24)
    # ==================================================================
    print("Running Module E (Q20-Q24): loading bodies...")
    body_df = pd.read_csv(dedup_csv, usecols=["body"], low_memory=False)
    df["body"] = body_df["body"].fillna("")
    df_t["body"] = df.loc[df_t.index, "body"]
    df_t["has_reply"] = has_reply_t.astype(int)

    stop_words = sorted(load_stopwords(base))

    # Q20: Frequent words and bigrams in subjects and bodies
    subj_texts = df["subject"].fillna("").map(normalize_subject)
    cv_s1 = CountVectorizer(stop_words=stop_words, token_pattern=r"(?u)\b[a-zA-Z]{3,}\b", max_features=30)
    X_s1 = cv_s1.fit_transform(subj_texts)
    s_words = pd.DataFrame({"term": cv_s1.get_feature_names_out(), "count": np.asarray(X_s1.sum(axis=0)).ravel()}).sort_values("count", ascending=False)

    cv_s2 = CountVectorizer(stop_words=stop_words, ngram_range=(2, 2), token_pattern=r"(?u)\b[a-zA-Z]{3,}\b", max_features=25)
    X_s2 = cv_s2.fit_transform(subj_texts)
    s_bigrams = pd.DataFrame({"bigram": cv_s2.get_feature_names_out(), "count": np.asarray(X_s2.sum(axis=0)).ravel()}).sort_values("count", ascending=False)

    s_words.to_csv(tables_dir / "q20_subject_unigrams.csv", index=False)
    s_bigrams.to_csv(tables_dir / "q20_subject_bigrams.csv", index=False)

    # Chart 17: Subject frequency chart
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)
    sw15 = s_words.head(15).iloc[::-1]
    sb15 = s_bigrams.head(15).iloc[::-1]
    axes[0].barh(sw15["term"], sw15["count"], color="#4C72B0")
    axes[0].set_title("Q20: Top 15 Subject Words (Stopwords Removed)", fontsize=12, fontweight="bold")
    axes[1].barh(sb15["bigram"], sb15["count"], color="#55A868")
    axes[1].set_title("Q20: Top 15 Subject Bigrams", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(charts_dir / "17_subject_keywords.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Body unigrams & bigrams (on sample of 60k non-empty bodies truncated to 2500 chars for speed)
    non_empty_bodies = df[df["body"].str.len() > 10]["body"]
    if len(non_empty_bodies) > 60000:
        body_sample = non_empty_bodies.sample(n=60000, random_state=42).str.slice(0, 2500)
    else:
        body_sample = non_empty_bodies.str.slice(0, 2500)

    cv_b1 = CountVectorizer(stop_words=stop_words, token_pattern=r"(?u)\b[a-zA-Z]{3,}\b", max_features=30)
    X_b1 = cv_b1.fit_transform(body_sample)
    b_words = pd.DataFrame({"term": cv_b1.get_feature_names_out(), "count": np.asarray(X_b1.sum(axis=0)).ravel()}).sort_values("count", ascending=False)

    cv_b2 = CountVectorizer(stop_words=stop_words, ngram_range=(2, 2), token_pattern=r"(?u)\b[a-zA-Z]{3,}\b", max_features=25)
    X_b2 = cv_b2.fit_transform(body_sample)
    b_bigrams = pd.DataFrame({"bigram": cv_b2.get_feature_names_out(), "count": np.asarray(X_b2.sum(axis=0)).ravel()}).sort_values("count", ascending=False)

    b_words.to_csv(tables_dir / "q20_body_unigrams.csv", index=False)
    b_bigrams.to_csv(tables_dir / "q20_body_bigrams.csv", index=False)

    # Chart 18: Body frequency chart
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)
    bw15 = b_words.head(15).iloc[::-1]
    bb15 = b_bigrams.head(15).iloc[::-1]
    axes[0].barh(bw15["term"], bw15["count"], color="#DD8452")
    axes[0].set_title("Q20: Top 15 Body Words (100k Sample)", fontsize=12, fontweight="bold")
    axes[1].barh(bb15["bigram"], bb15["count"], color="#8172B3")
    axes[1].set_title("Q20: Top 15 Body Bigrams (100k Sample)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(charts_dir / "18_body_keywords.png", dpi=300, bbox_inches="tight")
    plt.close()

    results["q20"] = {
        "top_subject_words": s_words.head(15).to_dict(orient="records"),
        "top_subject_bigrams": s_bigrams.head(15).to_dict(orient="records"),
        "top_body_words": b_words.head(15).to_dict(orient="records"),
        "top_body_bigrams": b_bigrams.head(15).to_dict(orient="records"),
    }

    # Q21: Monthly keyword frequency for bankruptcy, stock, SEC, Dynegy, lawyer
    combined_t = (df_t["subject"].fillna("") + " " + df_t["body"].fillna("")).str.lower()
    keywords = {
        "bankruptcy": r"\bbankruptc(?:y|ies)\b",
        "stock": r"\bstocks?\b",
        "sec": r"\bsec\b",
        "dynegy": r"\bdynegy\b",
        "lawyer": r"\blawyers?\b",
    }
    kw_df = pd.DataFrame({"year_month": df_t["year_month"].values})
    for name, pat in keywords.items():
        kw_df[name] = combined_t.str.contains(pat, regex=True).astype(int).values

    kw_monthly = kw_df.groupby("year_month", as_index=False).sum().sort_values("year_month")
    kw_monthly.to_csv(tables_dir / "q21_monthly_keywords.csv", index=False)

    # Chart 19: Monthly keyword trend chart
    fig, ax = plt.subplots(figsize=(14, 5.5), dpi=300)
    km_dates = pd.to_datetime(kw_monthly["year_month"] + "-01")
    for col in ["bankruptcy", "stock", "sec", "dynegy", "lawyer"]:
        ax.plot(km_dates, kw_monthly[col], marker="o", markersize=3, linewidth=1.8, label=col.upper() if col == "sec" else col.title())
    ax.axvline(pd.Timestamp("2001-12-01"), color="black", linestyle="--", linewidth=1.2, label="Dec 2001 Bankruptcy")
    ax.set_title("Q21: Monthly Crisis Keyword Mentions (1999-2002)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Month")
    ax.set_ylabel("Emails Mentioning Keyword")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.tick_params(axis="x", rotation=35)
    ax.legend()
    plt.tight_layout()
    plt.savefig(charts_dir / "19_monthly_keyword_trends.png", dpi=300, bbox_inches="tight")
    plt.close()

    results["q21"] = {
        "total_keyword_emails": {k: int(kw_df[k].sum()) for k in keywords},
        "oct_dec_2001": kw_monthly[kw_monthly["year_month"].isin(["2001-09", "2001-10", "2001-11", "2001-12"])].to_dict(orient="records"),
    }

    # Q22: Sentiment analysis using VADER
    print("Running Q22 VADER sentiment analysis...")
    analyzer = SentimentIntensityAnalyzer()
    sent_pool = df_t[df_t["body"].str.len() > 5].copy()
    # Stratified sample up to 40,000 emails across year_month (or all if smaller)
    if len(sent_pool) > 40000:
        frac = 40000.0 / len(sent_pool)
        rng = np.random.RandomState(42)
        sampled_idx = []
        for _, idxs in sent_pool.groupby("year_month").groups.items():
            k = max(1, int(round(len(idxs) * frac)))
            sampled_idx.extend(rng.choice(idxs.to_numpy(), size=min(k, len(idxs)), replace=False))
        sent_sample = sent_pool.loc[sampled_idx].copy()
    else:
        sent_sample = sent_pool.copy()

    texts_v = (sent_sample["subject"].fillna("") + ". " + sent_sample["body"].str.slice(0, 1200)).tolist()
    compounds = [analyzer.polarity_scores(t)["compound"] for t in texts_v]
    sent_sample = sent_sample.copy()
    sent_sample["compound"] = compounds
    sent_sample["sentiment_label"] = np.where(
        sent_sample["compound"] >= 0.05, "Positive",
        np.where(sent_sample["compound"] <= -0.05, "Negative", "Neutral"),
    )

    sent_monthly = (
        sent_sample.groupby("year_month", as_index=False)
        .agg(
            sample_count=("compound", "count"),
            mean_compound=("compound", "mean"),
            pos_pct=("sentiment_label", lambda x: 100 * (x == "Positive").mean()),
            neg_pct=("sentiment_label", lambda x: 100 * (x == "Negative").mean()),
        )
        .sort_values("year_month")
    )
    sent_monthly.to_csv(tables_dir / "q22_monthly_sentiment.csv", index=False)

    # Chart 20: Sentiment trend chart
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=300)
    sm_dates = pd.to_datetime(sent_monthly["year_month"] + "-01")
    axes[0].plot(sm_dates, sent_monthly["mean_compound"], marker="o", markersize=3.5, color="#4C72B0", linewidth=1.8)
    axes[0].axvline(pd.Timestamp("2001-12-01"), color="#C44E52", linestyle="--", label="Dec 2001 Bankruptcy")
    axes[0].set_title(f"Q22: Monthly VADER Compound Sentiment (n={len(sent_sample):,})", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Mean Compound Score [-1, +1]")
    axes[0].xaxis.set_major_locator(mdates.MonthLocator(interval=5))
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axes[0].tick_params(axis="x", rotation=35)
    axes[0].legend()

    axes[1].plot(sm_dates, sent_monthly["pos_pct"], label="Positive (%)", color="#55A868", linewidth=1.8)
    axes[1].plot(sm_dates, sent_monthly["neg_pct"], label="Negative (%)", color="#C44E52", linewidth=1.8)
    axes[1].axvline(pd.Timestamp("2001-12-01"), color="black", linestyle="--", linewidth=1.1)
    axes[1].set_title("Monthly Positive vs Negative Email Percentage", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Share (%)")
    axes[1].xaxis.set_major_locator(mdates.MonthLocator(interval=5))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axes[1].tick_params(axis="x", rotation=35)
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(charts_dir / "20_sentiment_trend.png", dpi=300, bbox_inches="tight")
    plt.close()

    overall_sent_dist = sent_sample["sentiment_label"].value_counts().to_dict()
    results["q22"] = {
        "sample_size": int(len(sent_sample)),
        "mean_compound": round(float(sent_sample["compound"].mean()), 4),
        "label_distribution": {k: int(v) for k, v in overall_sent_dist.items()},
        "oct_dec_2001_sentiment": sent_monthly[sent_monthly["year_month"].isin(["2001-09", "2001-10", "2001-11", "2001-12"])].to_dict(orient="records"),
    }

    # Q23: Body length by sender and folder + whether longer emails receive more replies
    len_by_sender = (
        df[df["from_email"].isin(sender_counts.head(15).index)]
        .groupby("from_email", as_index=False)
        .agg(email_count=("file", "count"), mean_chars=("body_length", "mean"), median_chars=("body_length", "median"), mean_words=("word_count", "mean"))
        .sort_values("median_chars", ascending=False)
    )
    len_by_folder = (
        df[df["top_folder"].isin(df["top_folder"].value_counts().head(10).index)]
        .groupby("top_folder", as_index=False)
        .agg(email_count=("file", "count"), mean_chars=("body_length", "mean"), median_chars=("body_length", "median"))
        .sort_values("median_chars", ascending=False)
    )
    len_by_sender.to_csv(tables_dir / "q23_length_by_sender.csv", index=False)
    len_by_folder.to_csv(tables_dir / "q23_length_by_folder.csv", index=False)

    replied_lens = df_t[df_t["has_reply"] == 1]["body_length"]
    unreplied_lens = df_t[df_t["has_reply"] == 0]["body_length"]
    mw_stat, mw_p = stats.mannwhitneyu(replied_lens, unreplied_lens, alternative="two-sided")

    # Reply rate by body length quartile
    df_t["len_quartile"] = pd.qcut(df_t["body_length"].rank(method="first"), 4, labels=["Q1 (Shortest)", "Q2", "Q3", "Q4 (Longest)"])
    q_reply_rate = df_t.groupby("len_quartile", observed=False)["has_reply"].agg(["count", "mean"]).reset_index()
    q_reply_rate["reply_rate_pct"] = (100 * q_reply_rate["mean"]).round(2)

    # Chart 21: Body length distribution & reply rate
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=300)
    axes[0].hist(np.log10(df["body_length"].clip(lower=1)), bins=45, color="#4C72B0", edgecolor="white")
    axes[0].set_title("Q23: Email Body Length Distribution (log10 chars)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("log10(Body Length in Characters)")
    axes[0].set_ylabel("Email Count")

    b_qr = axes[1].bar(q_reply_rate["len_quartile"].astype(str), q_reply_rate["reply_rate_pct"], color=["#4C72B0", "#55A868", "#DD8452", "#C44E52"])
    axes[1].set_title("Reply Rate by Email Body Length Quartile", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Observed Reply Rate (%)")
    for b in b_qr:
        h = b.get_height()
        axes[1].text(b.get_x() + b.get_width() / 2, h + 0.2, f"{h:.2f}%", ha="center", fontsize=9)
    axes[1].set_ylim(0, max(q_reply_rate["reply_rate_pct"].max() * 1.25, 1))
    plt.tight_layout()
    plt.savefig(charts_dir / "21_body_length_distribution.png", dpi=300, bbox_inches="tight")
    plt.close()

    results["q23"] = {
        "overall_mean_chars": round(float(df["body_length"].mean()), 1),
        "overall_median_chars": float(df["body_length"].median()),
        "replied_median_chars": float(replied_lens.median()),
        "unreplied_median_chars": float(unreplied_lens.median()),
        "replied_mean_chars": round(float(replied_lens.mean()), 1),
        "unreplied_mean_chars": round(float(unreplied_lens.mean()), 1),
        "mann_whitney_p": float(mw_p),
        "reply_rate_by_quartile": q_reply_rate[["len_quartile", "count", "reply_rate_pct"]].to_dict(orient="records"),
    }

    # Q24: TF-IDF + K-Means Topic Clustering (k=6) and comparison with folder names
    print("Running Q24 TF-IDF + K-Means clustering...")
    top6_folders = df["top_folder"].value_counts().head(6).index.tolist()
    clust_pool = df[(df["body"].str.len() >= 40) & (df["top_folder"].isin(top6_folders))].copy()
    if len(clust_pool) > 35000:
        clust_pool = clust_pool.sample(n=35000, random_state=42)

    tfidf = TfidfVectorizer(
        stop_words=stop_words,
        max_features=4000,
        min_df=10,
        max_df=0.6,
        token_pattern=r"(?u)\b[a-zA-Z]{3,}\b",
    )
    X_tfidf = tfidf.fit_transform((clust_pool["subject"].fillna("") + " " + clust_pool["body"].str.slice(0, 2000)).tolist())
    k_clusters = 6
    km = KMeans(n_clusters=k_clusters, random_state=42, n_init=10)
    clusters = km.fit_predict(X_tfidf)
    clust_pool["cluster"] = clusters

    terms = tfidf.get_feature_names_out()
    order_centroids = km.cluster_centers_.argsort()[:, ::-1]
    cluster_summaries = []
    for c_id in range(k_clusters):
        top_terms = [terms[i] for i in order_centroids[c_id, :10]]
        c_size = int((clusters == c_id).sum())
        dom_folder = clust_pool[clust_pool["cluster"] == c_id]["top_folder"].value_counts().index[0]
        cluster_summaries.append({
            "cluster_id": c_id,
            "size": c_size,
            "top_terms": top_terms,
            "dominant_folder": dom_folder,
        })
    pd.DataFrame(cluster_summaries).to_csv(tables_dir / "q24_topic_clusters.csv", index=False)

    ct_cf = pd.crosstab(clust_pool["cluster"], clust_pool["top_folder"])
    ct_cf.to_csv(tables_dir / "q24_cluster_vs_folder_crosstab.csv")
    nmi_cf = normalized_mutual_info_score(clust_pool["top_folder"], clust_pool["cluster"])
    ari_cf = adjusted_rand_score(clust_pool["top_folder"], clust_pool["cluster"])

    # Chart 22: SVD 2D Topic Clustering & Cluster-Folder Heatmap
    svd = TruncatedSVD(n_components=2, random_state=42)
    coords = svd.fit_transform(X_tfidf)
    vis_idx = np.random.RandomState(42).choice(len(coords), size=min(4000, len(coords)), replace=False)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), dpi=300)
    sc = axes[0].scatter(coords[vis_idx, 0], coords[vis_idx, 1], c=clusters[vis_idx], cmap="tab10", s=8, alpha=0.55)
    axes[0].set_title("Q24: K-Means Email Topic Clusters (TruncatedSVD 2D)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("SVD Component 1")
    axes[0].set_ylabel("SVD Component 2")
    plt.colorbar(sc, ax=axes[0], label="Cluster ID")

    ct_pct = ct_cf.div(ct_cf.sum(axis=1), axis=0) * 100
    sns.heatmap(ct_pct, annot=True, fmt=".1f", cmap="Blues", ax=axes[1], cbar_kws={"label": "% of Cluster"})
    axes[1].set_title(f"Cluster vs Folder Alignment (NMI={nmi_cf:.3f}, ARI={ari_cf:.3f})", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Top Folder")
    axes[1].set_ylabel("Topic Cluster")
    plt.tight_layout()
    plt.savefig(charts_dir / "22_topic_clustering.png", dpi=300, bbox_inches="tight")
    plt.close()

    results["q24"] = {
        "sample_size": int(len(clust_pool)),
        "n_clusters": k_clusters,
        "nmi_with_folder": round(float(nmi_cf), 4),
        "ari_with_folder": round(float(ari_cf), 4),
        "clusters": cluster_summaries,
    }

    # ==================================================================
    # MODULE F: FOLDER AND USER ANALYSIS (Questions 25-27)
    # ==================================================================
    print("Running Module F (Q25-Q27) on cleaned_emails.csv...")
    folder_df = pd.read_csv(
        clean_csv,
        usecols=["user", "top_folder", "folder_path", "from_email"],
        low_memory=False,
    )
    folder_df["top_l"] = folder_df["top_folder"].fillna("").str.lower()
    folder_df["is_inbox"] = folder_df["top_l"].isin(["inbox", "notes_inbox"])
    folder_df["is_sent"] = folder_df["top_l"].isin(["_sent_mail", "sent", "sent_items"])
    folder_df["is_custom"] = ~folder_df["top_l"].isin(STANDARD_FOLDERS)

    user_stats = (
        folder_df.groupby("user", as_index=False)
        .agg(
            total_messages=("top_folder", "count"),
            inbox_messages=("is_inbox", "sum"),
            sent_messages=("is_sent", "sum"),
            unique_folders=("folder_path", "nunique"),
        )
        .sort_values("total_messages", ascending=False)
    )
    custom_counts = (
        folder_df[folder_df["is_custom"]]
        .groupby("user")["folder_path"]
        .nunique()
        .rename("custom_folder_count")
    )
    user_stats["custom_folder_count"] = user_stats["user"].map(custom_counts).fillna(0).astype(int)
    user_stats["inbox_to_sent_ratio"] = np.where(
        user_stats["sent_messages"] > 0,
        (user_stats["inbox_messages"] / user_stats["sent_messages"]).round(2),
        np.nan,
    )
    user_stats.to_csv(tables_dir / "q25_q26_user_folder_stats.csv", index=False)

    custom_folder_names = (
        folder_df[folder_df["is_custom"]]["top_l"]
        .value_counts()
        .head(25)
        .reset_index()
    )
    custom_folder_names.columns = ["folder_name", "email_count"]
    custom_folder_names.to_csv(tables_dir / "q26_top_custom_folders.csv", index=False)

    # Chart 23: User folder distribution (Top 15 users Inbox vs Sent + Top 15 by custom folders)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), dpi=300)
    u15 = user_stats.head(15).iloc[::-1]
    y15 = np.arange(len(u15))
    axes[0].barh(y15 - 0.18, u15["inbox_messages"], height=0.35, label="Inbox (inbox + notes_inbox)", color="#4C72B0")
    axes[0].barh(y15 + 0.18, u15["sent_messages"], height=0.35, label="Sent (_sent_mail + sent + sent_items)", color="#55A868")
    axes[0].set_yticks(y15)
    axes[0].set_yticklabels(u15["user"])
    axes[0].set_title("Q25: Top 15 Users — Inbox vs Sent Folder Volume", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Email Records")
    axes[0].legend()

    uc15 = user_stats.sort_values("custom_folder_count", ascending=False).head(15).iloc[::-1]
    axes[1].barh(uc15["user"], uc15["custom_folder_count"], color="#DD8452")
    axes[1].set_title("Q26: Top 15 Users by Custom Folder Count", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Unique Custom Folders")
    plt.tight_layout()
    plt.savefig(charts_dir / "23_user_folder_distribution.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Q27: Sent vs Received relationship and receive-to-send ratios (network-level for @enron.com)
    sr_df = pd.DataFrame({
        "email": sorted(set(sender_counts.index).union(set(rec_counts.index)))
    })
    sr_df["sent"] = sr_df["email"].map(sender_counts).fillna(0).astype(int)
    sr_df["received"] = sr_df["email"].map(rec_counts).fillna(0).astype(int)
    sr_enron = sr_df[sr_df["email"].str.endswith("@enron.com") & (sr_df["sent"] >= 10) & (sr_df["received"] >= 10)].copy()
    sr_enron["receive_to_send_ratio"] = (sr_enron["received"] / sr_enron["sent"]).round(2)
    sr_enron = sr_enron.sort_values("sent", ascending=False)
    sr_enron.to_csv(tables_dir / "q27_sent_vs_received_enron.csv", index=False)

    corr_sr, p_sr = stats.spearmanr(sr_enron["sent"], sr_enron["received"])

    # Chart 24: Sent vs Received comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)
    axes[0].scatter(sr_enron["sent"], sr_enron["received"], alpha=0.55, s=22, color="#4C72B0")
    max_v = max(sr_enron["sent"].max(), sr_enron["received"].max())
    axes[0].plot([10, max_v], [10, max_v], "r--", linewidth=1.2, label="1:1 Ratio (Sent = Received)")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_title(f"Q27: Sent vs Received Volume (@enron.com, Spearman r={corr_sr:.3f})", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Emails Sent (log scale)")
    axes[0].set_ylabel("Emails Received (log scale)")
    axes[0].legend()

    axes[1].hist(sr_enron["receive_to_send_ratio"].clip(upper=15), bins=30, color="#55A868", edgecolor="white")
    axes[1].axvline(sr_enron["receive_to_send_ratio"].median(), color="#C44E52", linestyle="--", label=f"Median Ratio = {sr_enron['receive_to_send_ratio'].median():.2f}")
    axes[1].set_title("Receive-to-Send Ratio Distribution (Clipped at 15)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Receive / Send Ratio")
    axes[1].set_ylabel("Number of Enron Addresses")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(charts_dir / "24_sent_vs_received.png", dpi=300, bbox_inches="tight")
    plt.close()

    results["q25"] = {
        "total_users": int(len(user_stats)),
        "mean_msgs_per_user": round(float(user_stats["total_messages"].mean()), 1),
        "median_msgs_per_user": float(user_stats["total_messages"].median()),
        "total_inbox_records": int(user_stats["inbox_messages"].sum()),
        "total_sent_records": int(user_stats["sent_messages"].sum()),
        "top10_users": user_stats.head(10).to_dict(orient="records"),
    }
    results["q26"] = {
        "top10_custom_folder_users": user_stats.sort_values("custom_folder_count", ascending=False).head(10)[["user", "custom_folder_count", "unique_folders", "total_messages"]].to_dict(orient="records"),
        "top15_custom_folder_names": custom_folder_names.head(15).to_dict(orient="records"),
    }
    results["q27"] = {
        "active_enron_accounts": int(len(sr_enron)),
        "spearman_corr": round(float(corr_sr), 4),
        "spearman_p": float(p_sr),
        "median_receive_to_send_ratio": round(float(sr_enron["receive_to_send_ratio"].median()), 2),
        "mean_receive_to_send_ratio": round(float(sr_enron["receive_to_send_ratio"].mean()), 2),
        "top10_by_volume": sr_enron.head(10).to_dict(orient="records"),
    }

    with open(results_dir / "eda_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)

    print(f"Modules B-F completed in {time.time() - t_start:.1f}s.")
    return results


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    run_modules_b_to_f(base)
