"""
Generates Enron_Email_Analysis/notebooks/Enron_Email_EDA.ipynb with:
  - Title & Table of Contents
  - Setup & Data Loading
  - Separate sections for Modules A-G covering all 30 assignment questions
  - Markdown explanations (Objective, Methodology, Limitations) + live Python code cells
  - Real output tables and inline charts
"""

from __future__ import annotations

import json
from pathlib import Path

import nbformat as nbf


def build_notebook(base_dir: str | Path) -> Path:
    base = Path(base_dir)
    nb_path = base / "notebooks" / "Enron_Email_EDA.ipynb"
    nb_path.parent.mkdir(parents=True, exist_ok=True)

    with open(base / "output" / "results" / "module_a_results.json", encoding="utf-8") as f:
        mod_a = json.load(f)
    with open(base / "output" / "results" / "eda_results.json", encoding="utf-8") as f:
        eda = json.load(f)
    with open(base / "output" / "results" / "ml_results.json", encoding="utf-8") as f:
        ml = json.load(f)

    nb = nbf.v4.new_notebook()
    cells = []

    def md(text: str) -> None:
        cells.append(nbf.v4.new_markdown_cell(text.strip()))

    def code(src: str) -> None:
        cells.append(nbf.v4.new_code_cell(src.strip()))

    # Title & TOC
    md(f"""
# Comprehensive Exploratory Data Analysis and Data Mining on the Enron Email Dataset Using Python

**Author:** B.Tech Data Mining & EDA Assignment  
**Dataset:** Kaggle Enron Email Dataset (`emails.csv` — {mod_a['total_records']:,} raw records; {mod_a['q3']['unique_messages']:,} deduplicated messages)  

## Table of Contents
1. [Environment Setup & Dataset Preparation](#setup)
2. [Module A: Data Cleaning and Quality (Q1–Q4)](#module-a)
3. [Module B: Temporal Analysis (Q5–Q8)](#module-b)
4. [Module C: Sender, Recipient and Network Analysis (Q9–Q14)](#module-c)
5. [Module D: Email Behaviour (Q15–Q19)](#module-d)
6. [Module E: NLP and Text Mining (Q20–Q24)](#module-e)
7. [Module F: Folder and User Analysis (Q25–Q27)](#module-f)
8. [Module G: Machine Learning (Q28–Q30)](#module-g)
9. [Final Findings & Conclusion](#conclusion)
""")

    # Setup
    md("""
<a id="setup"></a>
## 1. Environment Setup & Dataset Preparation

The raw `emails.csv` file stores `{file, message}` pairs. Using Python's `email.parser` (`src/email_parser.py`), all headers (`From`, `To`, `Cc`, `Bcc`, `Subject`, `Date`, `X-From`, `X-To`, `X-cc`, `X-bcc`, `X-Folder`) and plain-text bodies were extracted in chunks, normalized into `data/cleaned_emails.csv`, and deduplicated into `data/deduplicated_emails.csv` while preserving the original records.
""")

    code("""
import json
from pathlib import Path
import pandas as pd
import numpy as np
from IPython.display import display, Image, Markdown

BASE_DIR = Path("..").resolve()
DATA_DIR = BASE_DIR / "data"
TABLES_DIR = BASE_DIR / "output" / "tables"
CHARTS_DIR = BASE_DIR / "output" / "charts"
RESULTS_DIR = BASE_DIR / "output" / "results"

with open(RESULTS_DIR / "module_a_results.json", encoding="utf-8") as f:
    mod_a = json.load(f)
with open(RESULTS_DIR / "eda_results.json", encoding="utf-8") as f:
    eda = json.load(f)
with open(RESULTS_DIR / "ml_results.json", encoding="utf-8") as f:
    ml = json.load(f)

clean_meta = pd.read_csv(
    DATA_DIR / "cleaned_emails.csv",
    usecols=["file", "user", "top_folder", "year", "date_in_1999_2002", "missing_to", "missing_subject", "missing_body", "content_hash"],
    low_memory=False,
)
dedup_meta = pd.read_csv(
    DATA_DIR / "deduplicated_emails.csv",
    usecols=["file", "user", "top_folder", "year", "hour_hq", "weekday_hq", "date_in_1999_2002", "from_email", "recipient_count", "bcc_count", "body_length", "word_count"],
    low_memory=False,
)
print(f"Cleaned records: {len(clean_meta):,} | Deduplicated unique emails: {len(dedup_meta):,}")
display(dedup_meta.head(5))
""")

    # ==================================================================
    # MODULE A
    # ==================================================================
    md("""
<a id="module-a"></a>
## 2. Module A: Data Cleaning and Quality (Q1–Q4)

### Q1. Missing To, Subject, and Body Records
- **Objective:** Quantify incomplete records (`To`, `Subject`, `body`) and identify mailbox owners (`user`) with the most incomplete records.
- **Methodology:** Evaluate boolean emptiness flags across all {total:,} records in `cleaned_emails.csv` and aggregate per `user`.
- **Limitation:** Missing headers in exported `.pst` files can reflect drafts, calendar entries, or system items rather than lost original emails.
""".format(total=mod_a["total_records"]))

    code("""
q1_sum = pd.read_csv(TABLES_DIR / "q01_missing_values_summary.csv")
q1_users = pd.read_csv(TABLES_DIR / "q01_top_incomplete_users.csv")
display(q1_sum)
display(q1_users.head(10))
display(Image(filename=str(CHARTS_DIR / "01_missing_values.png"), width=900))
""")

    md(f"""
**Q1 Interpretation:** Out of {mod_a['total_records']:,} total records, {mod_a['q1']['missing_to']:,} ({100*mod_a['q1']['missing_to']/mod_a['total_records']:.2f}%) lack a `To` header, {mod_a['q1']['missing_subject']:,} ({100*mod_a['q1']['missing_subject']/mod_a['total_records']:.2f}%) have an empty `Subject`, and {mod_a['q1']['missing_body']:,} ({100*mod_a['q1']['missing_body']/mod_a['total_records']:.2f}%) have an empty `body`.

### Q2. Date Outliers Outside 1999–2002
- **Objective:** Count timestamps outside the Enron active email window (1999–2002) and decide whether to exclude, retain, or flag them.
- **Methodology:** Parse RFC 2822 `Date` headers, convert to Enron HQ local time (`America/Chicago`), and inspect years `< 1999`, `> 2002`, and unparseable strings.
""")

    code("""
q2_years = pd.read_csv(TABLES_DIR / "q02_date_outliers_by_year.csv")
print(f"In 1999-2002: {mod_a['q2']['in_1999_2002']:,} | Outliers: {mod_a['q2']['total_outliers']:,} "
      f"(Before 1999: {mod_a['q2']['before_1999']:,}, After 2002: {mod_a['q2']['after_2002']:,}, Unparseable: {mod_a['q2']['unparseable_dates']:,})")
display(q2_years)
""")

    md("""
**Q2 Interpretation & Decision:** Date outliers (such as 1979/1980 Unix/BIOS clock resets and 2004–2020 post-export timestamps) are **retained and flagged** (`date_in_1999_2002 = False`) in the master datasets so no records are silently dropped, and **excluded only during temporal trend analyses** (Module B, Q21, Q22, Q28, Q29).

### Q3. Exact Duplicate Messages Across Folders
- **Objective:** Quantify exact duplicate copies stored across different folders and calculate the percentage reduction after deduplication.
- **Methodology:** Inspection showed that the JavaMail exporter regenerated unique `Message-ID` values per exported item; therefore, exact duplicates were identified using a canonical SHA-256 `content_hash` over `(from_email, to_emails, cc_emails, date_raw, subject, body)`.
""")

    code("""
q3_sum = pd.read_csv(TABLES_DIR / "q03_duplicate_summary.csv")
q3_fld = pd.read_csv(TABLES_DIR / "q03_folder_duplicates.csv")
display(q3_sum)
display(q3_fld)
display(Image(filename=str(CHARTS_DIR / "02_duplicate_analysis.png"), width=900))
""")

    md(f"""
**Q3 Interpretation:** Exact cross-folder deduplication reduces the corpus from {mod_a['q3']['original_records']:,} records to {mod_a['q3']['unique_messages']:,} unique emails, removing {mod_a['q3']['duplicate_count']:,} duplicate copies (**{mod_a['q3']['pct_reduction']}% reduction**).

### Q4. X-From Display Names vs From Email Addresses
- **Objective:** Compare `X-From` display names against `From` addresses and construct a clean person-to-email mapping.
- **Methodology:** Strip Lotus Notes X.400 suffixes (`</O=ENRON/...>`) and normalize `"Last, First"` strings into canonical names.
""")

    code("""
q4_map = pd.read_csv(TABLES_DIR / "q04_person_to_email_mapping.csv")
print(f"Unique From emails: {mod_a['q4']['unique_from_emails']:,} | Unique cleaned X-From names: {mod_a['q4']['unique_x_from_names']:,}")
print(f"Persons with multiple emails: {mod_a['q4']['persons_with_multiple_emails']:,} | Emails with multiple X-From variants: {mod_a['q4']['emails_with_multiple_xfrom_names']:,}")
display(q4_map.head(15))
""")

    # ==================================================================
    # MODULE B
    # ==================================================================
    md("""
<a id="module-b"></a>
## 3. Module B: Temporal Analysis (Q5–Q8)

### Q5. Daily, Weekly, and Monthly Volume (1999–2002) & Oct–Dec 2001 Crisis
- **Objective:** Analyze email traffic trends across 1999–2002, focusing on October–December 2001 and the December 2, 2001 Chapter 11 bankruptcy filing.
- **Methodology:** Aggregate deduplicated 1999–2002 emails by HQ date (`America/Chicago`), week, and month. Note: raw headers carry `-0700/-0800` Pacific offsets from the JavaMail exporter; converting to Houston HQ Central Time (`America/Chicago`) better aligns timestamps with Enron headquarters operations.
""")

    code("""
q5_m = pd.read_csv(TABLES_DIR / "q05_monthly_volume.csv")
display(q5_m[q5_m["year_month"].isin(["2001-09", "2001-10", "2001-11", "2001-12", "2002-01"])])
display(Image(filename=str(CHARTS_DIR / "03_daily_email_volume.png"), width=900))
display(Image(filename=str(CHARTS_DIR / "04_weekly_email_volume.png"), width=900))
display(Image(filename=str(CHARTS_DIR / "05_monthly_email_volume.png"), width=900))
""")

    md(f"""
### Q6. After-Hours and Weekend Emails Before Bankruptcy
- **Objective:** Measure after-hours (after 8 PM) and weekend email proportions before December 2, 2001.
- **Results:** Before Dec 2, 2001 (n = {eda['q6']['pre_bankruptcy_total']:,}), **{eda['q6']['after_8pm_hq_pct']}%** ({eda['q6']['after_8pm_hq_count']:,}) were sent between 20:00–23:59 HQ time (and {eda['q6']['after_8pm_or_before_6am_pct']}% between 20:00–05:59; sensitivity check in raw header timezone: {eda['q6']['after_8pm_header_pct']}%), while **{eda['q6']['weekend_pct']}%** ({eda['q6']['weekend_count']:,}) were sent on weekends.
""")

    code("""
display(Image(filename=str(CHARTS_DIR / "06_after_hours_vs_working.png"), width=880))
display(Image(filename=str(CHARTS_DIR / "07_weekend_vs_weekday.png"), width=880))
""")

    md("""
### Q7. Hour × Weekday Heatmaps (Company & Top 5 Senders)
- **Objective:** Visualize temporal rhythm across the entire company and top 5 individual senders.
""")

    code("""
print("Top 5 senders in 1999-2002:", eda["q7"]["top5_senders"])
display(Image(filename=str(CHARTS_DIR / "08_hour_weekday_heatmap.png"), width=900))
display(Image(filename=str(CHARTS_DIR / "08b_top5_senders_heatmaps.png"), width=860))
""")

    md(f"""
### Q8. Highest-Volume Email Day and Most Common Subjects
- **Objective:** Identify the peak single-day traffic and inspect dominant subjects on that day.
- **Finding:** Peak day is **{eda['q8']['peak_date']}** with **{eda['q8']['peak_count']:,}** unique emails.
""")

    code("""
q8_sub = pd.read_csv(TABLES_DIR / "q08_peak_day_subjects.csv")
display(q8_sub.head(12))
display(Image(filename=str(CHARTS_DIR / "08c_peak_day_subjects.png"), width=800))
""")

    # ==================================================================
    # MODULE C
    # ==================================================================
    md(f"""
<a id="module-c"></a>
## 4. Module C: Sender, Recipient and Network Analysis (Q9–Q14)

### Q9 & Q10. Top 20 Senders vs Receivers & Top 1% Concentration
- **Objective:** Compare top 20 senders and receivers and measure concentration in the top 1% of senders.
- **Finding:** Out of {eda['q10']['unique_senders']:,} unique senders, the **top 1% ({eda['q10']['top_1pct_sender_count']} senders)** contributed **{eda['q10']['top_1pct_share_pct']}%** ({eda['q10']['top_1pct_emails']:,} / {eda['q10']['total_emails_with_sender']:,}) of all sent emails. {eda['q9']['overlap_count']} accounts appear in both top-20 lists.
""")

    code("""
t20s = pd.read_csv(TABLES_DIR / "q09_top20_senders.csv")
t20r = pd.read_csv(TABLES_DIR / "q09_top20_receivers.csv")
display(pd.concat([t20s.rename(columns={"email": "top_sender"}), t20r.rename(columns={"email": "top_receiver"})], axis=1).head(15))
display(Image(filename=str(CHARTS_DIR / "09_top20_senders.png"), width=850))
display(Image(filename=str(CHARTS_DIR / "10_top20_recipients.png"), width=850))
""")

    md(f"""
### Q11, Q12 & Q13. Communication Graph, Centrality, Two-Way Pairs & Louvain Communities
- **Objective:** Build the directed/undirected communication network, evaluate Degree, Betweenness (k=250 Brandes approximation on active core), and PageRank centrality, extract top two-way pairs, and detect Louvain communities.
- **Seniority Limitation:** `emails.csv` contains no HR/job-title directory; therefore, centrality measures reflect communication brokerage and email volume (which include administrative/legal coordinators and mailing hubs) rather than verified corporate rank.
- **Louvain Finding:** Detected **{eda['q13']['num_communities']} communities** on the active internal Enron core with modularity **{eda['q13']['modularity']}**.
""")

    code("""
q11 = pd.read_csv(TABLES_DIR / "q11_centrality_top50.csv")
q12 = pd.read_csv(TABLES_DIR / "q12_top_two_way_pairs.csv")
q13 = pd.read_csv(TABLES_DIR / "q13_louvain_communities.csv")
display(q11.head(12))
display(q12.head(12))
display(q13)
display(Image(filename=str(CHARTS_DIR / "11_communication_network.png"), width=880))
display(Image(filename=str(CHARTS_DIR / "12_centrality_comparison.png"), width=920))
display(Image(filename=str(CHARTS_DIR / "13_top_communication_pairs.png"), width=880))
""")

    md(f"""
### Q14. Key Executive Contact Network Before vs After October 2001
- **Selected Account:** `{eda['q14']['selected_executive']}` (highest-volume individual `@enron.com` sender active in both periods: {eda['q14']['sent_before_oct2001']:,} before vs {eda['q14']['sent_after_oct2001']:,} after Oct 1, 2001).
- **Network Shift:** Unique contacts changed from {eda['q14']['unique_contacts_before']:,} (before) to {eda['q14']['unique_contacts_after']:,} (after), with {eda['q14']['shared_contacts']:,} retained contacts (Jaccard similarity = {eda['q14']['jaccard_similarity']}).
""")

    code("""
display(Image(filename=str(CHARTS_DIR / "14b_executive_network_shift.png"), width=880))
""")

    # ==================================================================
    # MODULE D
    # ==================================================================
    md(f"""
<a id="module-d"></a>
## 5. Module D: Email Behaviour (Q15–Q19)

### Q15–Q18. Mass Emails, Bcc Usage, External Domains, and Reply/Forward Patterns
- **Q15:** Mean recipients = {eda['q15']['mean_recipients']}, median = {eda['q15']['median_recipients']}, max = {eda['q15']['max_recipients']:,}; {eda['q15']['mass_10plus_count']:,} emails reached 10+ recipients.
- **Q16:** Bcc appears in **{eda['q16']['bcc_usage_pct']}%** ({eda['q16']['bcc_email_count']:,}) of deduplicated emails (note: Bcc headers are stripped from received emails and preserved primarily in sender mailboxes).
- **Q17:** **{eda['q17']['any_external_pct']}%** of emails involve at least one non-`enron.com` address.
- **Q18:** **{eda['q18']['re_pct']}%** start with `Re:` and **{eda['q18']['fw_pct']}%** start with `Fw:`/`Fwd:`.
""")

    code("""
display(pd.read_csv(TABLES_DIR / "q15_mass_email_senders.csv").head(10))
display(pd.read_csv(TABLES_DIR / "q16_top_bcc_users.csv").head(10))
display(pd.read_csv(TABLES_DIR / "q17_top_external_domains.csv").head(12))
display(Image(filename=str(CHARTS_DIR / "14_recipient_count_distribution.png"), width=880))
display(Image(filename=str(CHARTS_DIR / "16b_bcc_usage.png"), width=820))
display(Image(filename=str(CHARTS_DIR / "15_external_domains.png"), width=880))
display(Image(filename=str(CHARTS_DIR / "16_reply_vs_forward.png"), width=880))
""")

    md(f"""
### Q19. Estimated Reply Time Using Matched Subject Threads
- **Methodology:** Matched normalized `Re:` replies chronologically to the most recent prior message sharing the same subject where the replier appeared in the original `To`/`Cc` list within 30 days.
- **Results:** Matched **{eda['q19']['matched_replies']:,}** reply pairs; median reply time = **{eda['q19']['median_reply_hours']} hours**, mean = **{eda['q19']['mean_reply_hours']} hours** (IQR: {eda['q19']['p25_reply_hours']}–{eda['q19']['p75_reply_hours']} hours).
- **Limitations:** Raw Enron emails omit `In-Reply-To`/`References` headers; generic subjects can collide, and external replies outside the 150 custodian mailboxes are unobserved.
""")

    code("""
display(pd.read_csv(TABLES_DIR / "q19_top_pair_reply_times.csv").head(12))
display(Image(filename=str(CHARTS_DIR / "19b_reply_time_distribution.png"), width=880))
""")

    # ==================================================================
    # MODULE E
    # ==================================================================
    md("""
<a id="module-e"></a>
## 6. Module E: NLP and Text Mining (Q20–Q24)

### Q20–Q22. Frequent Words/Bigrams, Crisis Keyword Trends & VADER Sentiment
""")

    code("""
display(pd.read_csv(TABLES_DIR / "q20_subject_unigrams.csv").head(10))
display(pd.read_csv(TABLES_DIR / "q20_body_bigrams.csv").head(10))
display(Image(filename=str(CHARTS_DIR / "17_subject_keywords.png"), width=880))
display(Image(filename=str(CHARTS_DIR / "18_body_keywords.png"), width=880))
display(Image(filename=str(CHARTS_DIR / "19_monthly_keyword_trends.png"), width=880))
display(Image(filename=str(CHARTS_DIR / "20_sentiment_trend.png"), width=880))
""")

    md(f"""
### Q23 & Q24. Body Length vs Replies & TF-IDF K-Means Topic Clustering
- **Q23 Finding:** Overall median body length = {eda['q23']['overall_median_chars']:.0f} chars (mean = {eda['q23']['overall_mean_chars']:.1f}). Replied emails have median length {eda['q23']['replied_median_chars']:.0f} chars vs {eda['q23']['unreplied_median_chars']:.0f} chars for unreplied emails (Mann-Whitney p = {eda['q23']['mann_whitney_p']:.2e}).
- **Q24 Finding:** K-Means (`k=6`) on TF-IDF features yields NMI = **{eda['q24']['nmi_with_folder']}** and ARI = **{eda['q24']['ari_with_folder']}** against top folder names, showing that folders organize workflow state (`sent`, `inbox`, `deleted_items`) rather than semantic topic.
""")

    code("""
display(pd.read_csv(TABLES_DIR / "q23_length_by_folder.csv"))
display(pd.read_csv(TABLES_DIR / "q24_topic_clusters.csv"))
display(Image(filename=str(CHARTS_DIR / "21_body_length_distribution.png"), width=880))
display(Image(filename=str(CHARTS_DIR / "22_topic_clustering.png"), width=900))
""")

    # ==================================================================
    # MODULE F
    # ==================================================================
    md(f"""
<a id="module-f"></a>
## 7. Module F: Folder and User Analysis (Q25–Q27)

- **Q25:** Across **{eda['q25']['total_users']}** mailbox users, mean records per user = {eda['q25']['mean_msgs_per_user']:,.1f} (median = {eda['q25']['median_msgs_per_user']:,.0f}).
- **Q26:** Custom folder organization varies widely, reflecting project/counterparty/regulatory filing habits.
- **Q27:** Across {eda['q27']['active_enron_accounts']:,} active `@enron.com` accounts (≥10 sent & ≥10 received), sent and received volumes correlate positively (Spearman r = **{eda['q27']['spearman_corr']}**), with median receive-to-send ratio = **{eda['q27']['median_receive_to_send_ratio']}**.
""")

    code("""
display(pd.read_csv(TABLES_DIR / "q25_q26_user_folder_stats.csv").head(12))
display(pd.read_csv(TABLES_DIR / "q27_sent_vs_received_enron.csv").head(12))
display(Image(filename=str(CHARTS_DIR / "23_user_folder_distribution.png"), width=900))
display(Image(filename=str(CHARTS_DIR / "24_sent_vs_received.png"), width=880))
""")

    # ==================================================================
    # MODULE G
    # ==================================================================
    md(f"""
<a id="module-g"></a>
## 8. Module G: Machine Learning (Q28–Q30)

### Q28. Reply Prediction
- **Setup:** Leakage-safe stratified 80/20 split over {ml['q28']['total_records']:,} 1999–2002 emails (positive reply rate = {ml['q28']['positive_reply_pct']}%). Sender encodings and subject TF-IDF were fitted exclusively on `X_train`. Class imbalance was handled with balanced class weights.

### Q29. Anomalous Sender Detection
- **Setup:** Evaluated {ml['q29']['sender_month_observations']:,} sender-month behavioral profiles across {ml['q29']['eligible_senders']} active senders using `IsolationForest` (3% contamination) alongside Z-score thresholding (`|z| >= 2.5`).

### Q30. Folder & User Text Classification
- **Setup:** TF-IDF (unigrams + bigrams) with `LinearSVC` and `LogisticRegression`. Folder classification uses `GroupShuffleSplit` grouped by `content_hash` so duplicate bodies never leak across train/test splits.
""")

    code("""
display(pd.read_csv(TABLES_DIR / "q28_reply_prediction_metrics.csv"))
display(pd.read_csv(TABLES_DIR / "q28_feature_importance.csv").head(12))
display(Image(filename=str(CHARTS_DIR / "25_ml_performance_feature_importance.png"), width=900))

display(pd.read_csv(TABLES_DIR / "q29_anomalous_senders.csv").head(12))
display(Image(filename=str(CHARTS_DIR / "26_anomaly_detection.png"), width=900))

display(pd.read_csv(TABLES_DIR / "q30_text_classification_summary.csv"))
display(Image(filename=str(CHARTS_DIR / "27_text_classification_confusion.png"), width=920))
""")

    # Conclusion
    md("""
<a id="conclusion"></a>
## 9. Final Findings & Conclusion

1. **Deduplication is critical:** Over half of raw rows in `emails.csv` are exact cross-folder duplicates with regenerated JavaMail `Message-ID`s. Deduplicating via canonical content hashes prevents inflated counts and data leakage in ML models.
2. **Crisis signature in late 2001:** Email volume, crisis keywords (`bankruptcy`, `dynegy`, `sec`, `stock`, `lawyer`), and negative VADER sentiment shift sharply in October–December 2001 around the December 2, 2001 bankruptcy filing.
3. **Heavy-tailed communication network:** The top 1% of senders account for the majority of email volume, and Louvain community detection cleanly partitions internal teams/functional cohorts.
4. **Leakage-safe ML requires careful design:** Class imbalance in reply prediction, duplicate bodies across folders, and email signatures in user classification strongly influence model accuracy and must be controlled explicitly.
""")

    nb["cells"] = cells
    with open(nb_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Generated notebook: {nb_path}")
    return nb_path


if __name__ == "__main__":
    build_notebook(Path(__file__).resolve().parent.parent)
