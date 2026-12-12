# Comprehensive Exploratory Data Analysis and Data Mining on the Enron Email Dataset

[![Python](https://img.shields.io/badge/Python-3.14-blue.svg)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange.svg)](https://jupyter.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-green.svg)](https://scikit-learn.org/)
[![License: MIT (Code Only)](https://img.shields.io/badge/License-MIT%20(Code%20Only)-yellow.svg)](LICENSE)

## 1. Project Overview

This repository presents an end-to-end **Exploratory Data Analysis (EDA)**, **Social Network Analysis (SNA)**, **Natural Language Processing (NLP)**, and **Machine Learning (ML)** pipeline built on the Enron Email Corpus using Python. Across **7 analytical modules** and **30 structured research questions**, the project parses **517,401 raw RFC 2822 email records** spanning **150 custodian mailboxes**, removes exact cross-folder duplicates via canonical SHA-256 hashing, tracks organizational communication shifts around the December 2, 2001 Chapter 11 bankruptcy filing, maps internal collaboration communities, and trains leakage-safe predictive and anomaly-detection models.

> **Privacy & Sanitization Notice:** To protect historical personal identifiers in a public repository, raw datasets (`emails.csv`, `cleaned_emails.csv`, `deduplicated_emails.csv`), bulk person-to-email tables, and raw message excerpts are **excluded**. Published summary tables, JSON outputs, charts, the notebook, and the PDF report use deterministic anonymization (`Enron_Acct_XXX`, `External_Acct_XXX`, `Custodian_XXX`) while preserving **100% of exact numerical findings**.

---

## 2. Problem Statement

Raw enterprise email archives such as the Enron Corpus are stored as unstructured RFC 2822/MIME text files nested inside user-specific `.pst` folders. Without systematic header parsing, timezone normalization, and deduplication, downstream analytics suffer from:
- **Severe double-counting** caused by identical emails saved across `_sent_mail`, `sent`, `all_documents`, and `discussion_threads` with regenerated JavaMail `Message-ID`s.
- **Timestamp anomalies** (pre-1999 BIOS/epoch resets and post-2002 clock errors) and exporter timezone offsets (`-0700`/`-0800` Pacific time).
- **Data leakage in machine learning** when identical message bodies appear in multiple folders across train/test splits or when sender target statistics leak across splits.

---

## 3. Objectives

1. Parse all `517,401` raw email records cleanly using Python's `email.parser` and construct cleaned and deduplicated master datasets.
2. Audit data quality, missing headers, date outliers, exact cross-folder duplicates, and `X-From` vs. `From` identity variants (Module A).
3. Analyze temporal dynamics across 1999–2002, after-hours/weekend workloads, and crisis traffic surrounding October–December 2001 (Module B).
4. Quantify communication concentration, centrality metrics, reciprocal pairs, and Louvain communities (Module C).
5. Measure mass emailing, Bcc usage, external domain outreach, reply/forward ratios, and thread-based reply latency (Module D).
6. Perform NLP keyword mining, crisis term tracking, VADER sentiment analysis, and TF-IDF + K-Means topic clustering (Module E).
7. Examine custodian folder structures and sent-vs-received volume relationships (Module F).
8. Build leakage-safe ML models for reply prediction, anomalous sender-month detection, and text-based folder/custodian classification (Module G).

---

## 4. Dataset Source and Attribution

- **Source:** [Kaggle Enron Email Dataset (`emails.csv`)](https://www.kaggle.com/datasets/wcukierski/enron-email-dataset) (originally released by the Federal Energy Regulatory Commission — FERC).
- **Attribution & Ownership Notice:** The Enron Email Dataset is **third-party historical public data** and is **not owned by the repository author**. No license is claimed over the dataset; the [MIT License](LICENSE) in this repository applies strictly to original code, scripts, and documentation.

---

## 5. Dataset Description

| Metric | Verified Count | Notes |
|---|---:|---|
| Raw email records (`emails.csv`) | `517,401` | Columns: `file` (mailbox path), `message` (raw RFC 2822 text) |
| Custodian mailboxes (`user`) | `150` | Top-level user directories |
| Successfully parsed records | `517,401` | `0` fatal MIME/RFC 2822 parse errors (`517,397` valid dates) |
| Records within 1999–2002 | `516,182` | `1,219` date outliers flagged (`1,138` < 1999, `77` > 2002, `4` invalid) |
| Deduplicated unique emails | `255,493` | Canonical SHA-256 hash over `(From, To, Cc, Date, Subject, Body)` |
| Duplicate records removed | `261,908` | **50.62% reduction** (`228,228` within-user; `33,680` cross-user) |
| Active 1999–2002 unique emails | `254,920` | Primary analytical subset for temporal and ML tasks |

---

## 6. Technologies and Libraries Used

- **Language & Environment:** Python `3.14.6`, Jupyter Notebook (`nbconvert` / `ipykernel`)
- **Data Manipulation:** `pandas`, `numpy`
- **Visualization:** `matplotlib`, `seaborn`
- **NLP & Sentiment:** `nltk`, `vaderSentiment`, `scikit-learn` (`CountVectorizer`, `TfidfVectorizer`)
- **Network Analysis:** `networkx`, `python-louvain` (`community`)
- **Machine Learning & Statistics:** `scikit-learn` (`LogisticRegression`, `RandomForestClassifier`, `IsolationForest`, `LinearSVC`, `KMeans`, `TruncatedSVD`), `scipy`
- **Reporting & Exports:** `reportlab`, `openpyxl`, `Pillow`

---

## 7. Project Folder Structure

```text
Enron-Email-Data-Analysis/
├── README.md
├── LICENSE                         # MIT License (original code only; third-party data excluded)
├── requirements.txt                # Python dependencies
├── .gitignore                      # Excludes raw/processed datasets, caches, secrets
├── run_analysis.py                 # End-to-end pipeline orchestrator
├── notebooks/
│   └── Enron_Email_EDA.ipynb       # Executed Jupyter Notebook covering Modules A–G
├── src/
│   ├── email_parser.py             # Chunked RFC 2822 parser -> cleaned_emails.csv
│   ├── data_cleaning.py            # Module A (Q1–Q4) + canonical deduplication
│   ├── analysis.py                 # Modules B–F (Q5–Q27)
│   ├── machine_learning.py         # Module G (Q28–Q30)
│   ├── build_notebook.py           # Programmatic notebook builder
│   └── generate_report.py          # ReportLab A4 PDF report generator
├── output/
│   ├── charts/                     # 28 privacy-verified 300 DPI PNG visualizations
│   ├── tables/                     # 35 sanitized/aggregated CSV summary tables
│   └── results/                    # 3 sanitized JSON result summaries
└── reports/
    └── Enron_Email_EDA_Final_Report.pdf
```

---

## 8. Installation Instructions

1. Clone the repository:
   ```bash
   git clone https://github.com/jivanreddy402/Enron-Email-Data-Analysis.git
   cd Enron-Email-Data-Analysis
   ```
2. Install required Python libraries:
   ```bash
   pip install -r requirements.txt
   ```
3. Download NLTK English stopwords (required for NLP tasks if running from raw data):
   ```bash
   python -c "import nltk; nltk.download('stopwords')"
   ```
4. Place the Kaggle dataset `emails.csv` in `data/emails.csv` before running the full pipeline from scratch.

---

## 9. How to Run the Python Pipeline

Execute all stages (`email_parser` → Module A → Modules B–F → Module G) sequentially:

```bash
python run_analysis.py
```

Or run individual modules:

```bash
python src/email_parser.py
python src/data_cleaning.py
python src/analysis.py
python src/machine_learning.py
python src/generate_report.py
```

---

## 10. How to Open and Execute the Jupyter Notebook

Launch Jupyter and open `notebooks/Enron_Email_EDA.ipynb`:

```bash
jupyter notebook notebooks/Enron_Email_EDA.ipynb
```

To execute the repository's pre-computed summary notebook non-interactively:

```bash
python -m nbconvert --to notebook --execute --inplace notebooks/Enron_Email_EDA.ipynb
```

---

## 11. Explanation of the Seven Analysis Modules

- **Module A — Data Cleaning & Quality (Q1–Q4):** Quantifies missing `To`/`Subject`/`body` records, audits non-1999–2002 timestamps, deduplicates exact cross-folder copies via canonical SHA-256 hashing, and reconciles `X-From` display names against `From` email addresses.
- **Module B — Temporal Analysis (Q5–Q8):** Tracks daily/weekly/monthly email traffic in Enron HQ time (`America/Chicago`), after-hours (>8 PM) and weekend rates pre- vs. post-bankruptcy, hour × weekday heatmaps, and peak-day subjects.
- **Module C — Sender, Recipient & Network Analysis (Q9–Q14):** Compares top senders and receivers, measures top-1% concentration, computes Degree/Betweenness/PageRank centralities, extracts top reciprocal pairs, applies Louvain community detection, and measures pre- vs. post-October 2001 network turnover.
- **Module D — Email Behaviour (Q15–Q19):** Evaluates recipient-count distributions, mass mailings, Bcc usage, external domain outreach, `Re:`/`Fw:` rates, and chronological subject-thread reply latency.
- **Module E — NLP & Text Mining (Q20–Q24):** Extracts subject/body unigrams & bigrams, tracks monthly crisis keywords (`bankruptcy`, `stock`, `sec`, `dynegy`, `lawyer`), runs VADER sentiment trends, tests body length vs. reply likelihood, and compares TF-IDF K-Means clusters against folders.
- **Module F — Folder & User Analysis (Q25–Q27):** Summarizes custodian mailbox volumes, Inbox vs. Sent distributions, custom folder counts/naming patterns, and receive-to-send correlations.
- **Module G — Machine Learning (Q28–Q30):** Trains leakage-safe classifiers for reply prediction, runs Isolation Forest & Z-score anomaly detection on sender-month behavior, and evaluates TF-IDF folder and custodian text classifiers.

---

## 12. Summary of All 30 Assignment Questions

| Module | Q# | Summary & Key Verified Result |
|---|---|---|
| **A** | Q1 | `21,847` missing `To` (`4.22%`), `19,187` missing `Subject` (`3.71%`), `0` missing `body`; `40,669` (`7.86%`) incomplete overall. |
| **A** | Q2 | `516,182` records in 1999–2002; `1,219` outliers (`1,138` < 1999, `77` > 2002, `4` unparseable) retained & flagged. |
| **A** | Q3 | Exact deduplication cut `517,401` records to `255,493` unique emails (**50.62% reduction**, `261,908` duplicates removed). |
| **A** | Q4 | `20,324` unique `From` emails vs. `20,668` cleaned `X-From` names (`1,328` multi-email names; `1,954` multi-name emails). |
| **B** | Q5 | Peak monthly volume occurred in **October 2001** (`28,095` unique emails), followed by November 2001 (`22,390`). |
| **B** | Q6 | Pre-bankruptcy (`n = 215,952`): **3.66%** (`7,905`) after 8 PM HQ time; **3.44%** (`7,422`) on weekends (rising to `6.10%` / `6.54%` post-Dec 2). |
| **B** | Q7 | Company activity peaks Mon–Fri 08:00–18:00 HQ time; top senders exhibit distinct evening/weekend patterns. |
| **B** | Q8 | Highest-volume day: **2001-11-19** with **`2,016`** unique emails (`RE:` and automated/corporate updates dominated). |
| **C** | Q9 | Top 20 senders vs. top 20 receivers share **8 overlapping accounts**, showing role asymmetry. |
| **C** | Q10 | Top 1% of senders (`204` of `20,324`) generated **51.82%** (`132,408`) of all sent emails. |
| **C** | Q11 | Directed graph: `67,762` nodes, `274,395` edges; active Enron core: `11,170` nodes, `78,456` edges. |
| **C** | Q12 | Identified `29,227` reciprocal two-way communication pairs across the graph. |
| **C** | Q13 | Louvain clustering found **36 communities** (modularity = **0.671**) aligning with trading, legal, regulatory, and pipeline cohorts. |
| **C** | Q14 | Top active executive account contacts dropped from `1,265` (pre-Oct 2001) to `458` (post-Oct 2001); Jaccard = `0.1611`. |
| **D** | Q15 | Mean recipients = `6.38`, median = `1.0`, p99 = `90.0`, max = `913`; `35,632` emails had 10+ recipients. |
| **D** | Q16 | Bcc present in **23.59%** (`60,270`) of deduplicated emails (mean `4.03` Bcc addresses when used). |
| **D** | Q17 | **35.66%** of emails involve at least one non-`enron.com` address (top domains: `aol.com`, `haas.berkeley.edu`, `hotmail.com`). |
| **D** | Q18 | **30.96%** (`79,095`) start with `Re:`, **9.55%** (`24,406`) start with `Fw:/Fwd:`, and `59.49%` are original/other. |
| **D** | Q19 | Across `30,182` matched `Re:` pairs, median reply time = **2.03 hours** (mean = `29.05` hours; IQR `0.37–17.92h`). |
| **E** | Q20 | Top subject terms: `meeting`, `gas`, `new`, `agreement`, `energy`, `power`; bigrams reflect scheduling & energy trading. |
| **E** | Q21 | Crisis keywords surged in late 2001: `dynegy` (`1,028` in Nov 2001), `bankruptcy` (`434` in Dec 2001), `sec` (`397` in Nov 2001). |
| **E** | Q22 | Stratified VADER (`n = 39,999`): mean compound = **0.5659**; negative email share rose from `7.91%` (Sep 2001) to `11.43%` (Dec 2001). |
| **E** | Q23 | Replied emails are significantly longer at the median (`862` vs. `751` chars; Mann-Whitney `p = 2.05e-50`). |
| **E** | Q24 | TF-IDF + K-Means (`k=6`) vs. folder names yielded NMI = `0.0255`, ARI = `0.0206` (folders reflect workflow, not topic). |
| **F** | Q25 | Across `150` users, mean = `3,449.3` records/user (median = `1,652`); `81,524` Inbox-class vs. `125,683` Sent-class records. |
| **F** | Q26 | Top organizer held `180` custom folders (`193` total); common custom folders include `archiving`, `_americas`, `personal`, `meetings`. |
| **F** | Q27 | Across `1,771` active Enron accounts (≥10 sent & received), Spearman `r = 0.6361` (`p = 2.04e-201`); median receive/send ratio = `6.94`. |
| **G** | Q28 | Reply prediction (`254,919` emails, `10.16%` reply rate): Random Forest ROC-AUC = `0.7592` (`F1 = 0.3012`). |
| **G** | Q29 | Isolation Forest flagged `271` anomalous sender-months (`67` also exceeded `\|z\| >= 2.5`), highlighting late-2001 spikes. |
| **G** | Q30 | TF-IDF + LinearSVC achieved `0.3951` accuracy on 6 folders (leakage-safe `GroupShuffleSplit`) and `0.8486` on 10 custodians. |

---

## 13. Important Findings and Visualizations

- **Deduplication is mandatory for valid email analytics:** JavaMail generated unique `Message-ID`s for duplicate copies across folders, inflating raw counts by **>2x** (`517,401` vs. `255,493`).
- **Clear October–December 2001 crisis footprint:** Communication volume, crisis vocabulary (`dynegy`, `bankruptcy`, `sec`, `stock`, `lawyer`), and negative VADER sentiment shifted sharply around the collapse.

| Daily Volume (1999–2002) | Monthly Crisis Keywords |
| :---: | :---: |
| ![Daily Email Volume](output/charts/03_daily_email_volume.png) | ![Monthly Keyword Trends](output/charts/19_monthly_keyword_trends.png) |

| Hour × Weekday Heatmap | Reply Prediction Performance & Importance |
| :---: | :---: |
| ![Hour Weekday Heatmap](output/charts/08_hour_weekday_heatmap.png) | ![ML Performance](output/charts/25_ml_performance_feature_importance.png) |

---

## 14. Machine Learning Results (Q28, Q29, Q30)

### Q28 — Reply Prediction (`n = 254,919`, positive rate = `10.16%`, 80/20 leakage-safe stratified split)
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression (Balanced) | `0.6429` | `0.1656` | `0.6228` | `0.2616` | `0.6900` |
| Random Forest (Balanced) | `0.6760` | `0.1928` | `0.6875` | `0.3012` | `0.7592` |

Top predictive features: `subject_len` (`0.1938`), `is_re_prefix` (`0.1399`), `recipient_count` (`0.0825`), `cc_count` (`0.0680`), `bcc_count` (`0.0645`).

### Q29 — Anomalous Sender Detection (`681` active senders, `9,019` sender-month profiles)
- **Isolation Forest (`contamination=0.03`):** `271` anomalous sender-month profiles detected.
- **Statistical Z-Score (`|z| >= 2.5`):** `235` anomalous profiles (`67` flagged by both methods).

### Q30 — Body Text Classification (TF-IDF Unigrams + Bigrams)
| Task | Model | Classes | Accuracy | Macro-F1 | Weighted-F1 |
|---|---|---:|---:|---:|---:|
| Folder Classification (`GroupShuffleSplit` by `content_hash`) | LinearSVC (Balanced) | `6` | `0.3951` | `0.3935` | `0.3969` |
| Folder Classification (`GroupShuffleSplit` by `content_hash`) | Logistic Regression (Balanced) | `6` | `0.3961` | `0.4073` | `0.3937` |
| User Mailbox Classification (Deduplicated) | LinearSVC (Balanced) | `10` | `0.8486` | `0.8348` | `0.8490` |

---

## 15. Limitations and Methodology Notes

- **Timezone Uncertainty:** Raw `Date` headers were exported in Pacific Time (`-0700`/`-0800`); converting to Houston HQ Central Time (`America/Chicago`) aligns headquarters traffic, though remote offices remain approximate.
- **Thread & Role Constraints:** Absence of `In-Reply-To`/`References` headers limits Q19 reply-time matching to normalized subjects, and lack of an HR directory prevents verifying corporate seniority in Q11.
- **Folder vs. User Text Classification:** Leakage-safe `GroupShuffleSplit` reveals that workflow folders (`all_documents`, `inbox`, `sent`) share overlapping topics (~40% accuracy), whereas user classification (`84.86%`) benefits from signature/boilerplate cues.
- **Excluded Files in Public Repository:** Raw/cleaned CSVs (`data/`), bulk identity/thread CSVs (`q04_*`, `q19_reply_pairs_sample.csv`, `q27_sent_vs_received_enron.csv`, `q29_anomalous_sender_months.csv`), and 4 raster charts containing embedded individual names (`08b`, `11`, `14b`, `27`) are omitted to protect privacy.

---

## 16. How to Access the PDF Report

The complete academic report is included at [`reports/Enron_Email_EDA_Final_Report.pdf`](reports/Enron_Email_EDA_Final_Report.pdf) (16 pages in this privacy-sanitized GitHub edition; generated from the 18-page local assignment report with all individual email addresses anonymized and excluded raw-PII figures omitted).

---

## 17. Author

**Jivan Reddy**  
B.Tech Data Science & Analytics Portfolio  
GitHub: [@jivanreddy402](https://github.com/jivanreddy402)
