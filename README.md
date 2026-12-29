# Identifying the Playtime and Review Sentiment Paradox in Steam Games using Unsupervised Machine Learning

> **Advanced Machine Learning (`CCADMACL` / `COM243`), Group 9 Final Project**  
> **Assigned Field Topic:** Consumer Behavior and E-Commerce  
> **Group Name:** *TBD (Group 9)*  
> **Dataset:** [`FronkonGames/steam-games-dataset`](https://huggingface.co/datasets/FronkonGames/steam-games-dataset) (Hugging Face)

---

## Team Members (Group 9)

| Role | Name |
|---|---|
| **Group Leader** | **Lasay, Francis Adrian M.** |
| Member | Dela Rosa, Mackie Dean L. |
| Member | Galvez, Clifford Ais S. |
| Member | Masirag, Gabrielle Joshua R. |
| Member | Talosig, Jay Arre P. |

---

## Project Overview and Motivation

In digital e-commerce and gaming platforms such as Steam, high playtime is commonly treated as a proxy for high consumer satisfaction. However, Steam telemetry reveals a persistent **Playtime and Review Sentiment Paradox**: certain titles sustain hundreds of hours of player engagement and large concurrent audiences despite mixed or negative review ratios, often driven by live-service friction, monetization controversies, update fatigue, or love-hate competitive loops. Meanwhile, shorter indie and narrative games routinely achieve 90% to 99% positive ratings in only a few hours.

Following faculty consultation, this final revision adds a full **data cleaning and quality audit**, exports a standalone cleaned CSV snapshot ([steam_games_cleaned.csv](file:///c:/Users/flexycode/Desktop/CCADMACL_GROUP9_FINAL_PROJECT/outputs/steam_games_cleaned.csv)), and upgrades the clustering pipeline to a leak-free **4D `StandardScaler` and `PCA-2D` representation** aligned with `Demo_3` Parts 6 and 7. This refinement removes noisy zero-inflated dimensions, raises K-Means Silhouette by **+135.2%** (`0.1545` to `0.3634` on Full Train) while halving Davies-Bouldin (`1.6978` to `0.8608`), and satisfies all six anti-bias validation checks with zero artificial `96-100%` or `1.00` inflation.

---

## Objectives

### General Objective
To **identify** and analyze behavioral segments where player playtime diverges from positive and negative review sentiment in Steam games using unsupervised machine learning techniques.

### Specific Objectives
1. **Data Collection, Cleaning, and Preprocessing:** Collect, clean, audit, and preprocess the Steam Games Dataset by handling missing values, removing duplicate and non-game listings, filtering inactive titles, diagnosing outliers, and engineering sentiment ratios and log-scaled engagement features.
2. **Consumer Loyalty and Feature Analysis:** Analyze player engagement metrics, including average and median playtime, recommendations, positive and negative reviews, peak concurrent users (`peak_ccu`), DLC counts, and game genres, to identify key factors associated with consumer loyalty versus dissatisfaction.
3. **Unsupervised Model Development and Comparison:** Build, train, and compare unsupervised clustering models (**K-Means**, **Agglomerative Hierarchical Ward**, **DBSCAN**, and **Gaussian Mixture Models**) using internal validation metrics (Silhouette, Davies-Bouldin, Calinski-Harabasz) and dimensionality reduction visualizations (PCA) to segment Steam games into distinct behavioral archetypes, including high-playtime / polarized-sentiment paradox titles, play-and-quit disappointments, and high-scale long-term communities.

---

## Pipeline Architecture and Anti-Bias Protocol

```mermaid
flowchart LR
    A["Hugging Face Parquet<br/>(154,221 Raw Entries)"] --> B["9-Stage Data Cleaning<br/>(11,866 Active Games, 0 Nulls)"]
    B --> C["4 Core Features<br/>(max |r| = 0.7412)"]
    C --> D["Strict 80/20 Split<br/>(9,492 Train / 2,374 Test)"]
    D --> E["Train-Only Winsorize (1%-99%)<br/>+ StandardScaler + PCA-2D (80.0%)"]
    E --> F["4-Model Comparison<br/>K-Means | Ward | DBSCAN | GMM"]
    F --> G["5 Behavioral Archetypes<br/>& Genre Lift Analysis"]
    F --> H["6-Check Anti-Bias Audit<br/>Bootstrap | Holdout | Metadata CV"]
```

### Anti-Bias and Leak-Free Integrity Rules
To prevent inflated, artificial metrics (`96-100%` or `1.00`) and ensure manuscript-ready scientific rigor:
1. **Zero Data Leakage:** Winsorization (`1st-99th` percentiles), `StandardScaler`, and `PCA` are fit **only on the 80% training split** (`9,492` games) and applied identically to the unseen 20% test split (`2,374` games).
2. **Domain-Only Data Cleaning:** Missing records, duplicate titles, software utilities, non-standalone listings (playtests, demos, soundtracks, servers, SDKs), and inactive apps are removed strictly via neutral domain rules rather than metric chasing.
3. **Winsorization Over Silent Deletion:** Legitimate mega-hit outliers (identified via IQR diagnostics) are clipped at training `1st-99th` bounds instead of being silently deleted.
4. **Collinearity Control and PCA Compression:** Redundant proxies (`log_med_playtime`, `log_owners`, `log_negative`) are excluded from clustering inputs, and `PCA(n_components=2)` retains **`79.98%`** of variance across the 4 core features (aligned with `Demo_3` Part 7).
5. **No Circular Label Evaluation:** External predictability is audited using **31 disjoint metadata features** (top 15 genres, top 10 categories, OS support, release year, achievements, and `is_free`), never the clustering inputs.
6. **Honest Multi-Metric Reporting:** Every sweep (`k = 2` to `8`), DBSCAN noise share, ablation baseline, bootstrap stability ARI, holdout agreement, and metadata CV score is reported transparently.

---

## Comprehensive Data Cleaning and Quality Audit (Objective 1)

### Raw Dataset Diagnostics (`154,221` Rows)
- **Missing Values:** `genres` (`8,438`, `5.47%`), `categories` (`8,977`, `5.82%`), `developers` (`8,466`, `5.49%`), `publishers` (`8,952`, `5.80%`), and `name` (`3`, `<0.01%`).
- **Duplicates and Non-Standalone Entries:** `1,605` duplicate trimmed titles, `3` empty names, `0` duplicate `app_id` rows, and `9,021` regex-matched non-standalone listings (playtests, demos, soundtracks, OSTs, dedicated servers, SDKs, betas, benchmarks, and prologues).
- **Zero-Value Inflation:** `71,004` zero-review titles (`46.0%`), `128,607` zero-playtime titles (`83.4%`), `134,498` zero-CCU titles (`87.2%`), `130,557` zero-DLC titles (`84.7%`), and `45,879` rows with `estimated_owners = "0 - 0"`.
- **Integrity Checks:** `0` negative prices and `0` unparseable release dates.

### 9-Stage Data Cleaning and Retention Funnel

| Stage | Removed | Remaining | % of Raw Catalog |
|---|---:|---:|---:|
| 1. Raw Hugging Face Dataset | 0 | 154,221 | 100.00% |
| 2. Drop Missing Name / Genres / Categories | 9,415 | 144,806 | 93.90% |
| 3. Deduplicate AppID and Canonical Name (Keep Most Reviewed) | 1,555 | 143,251 | 92.89% |
| 4. Exclude Non-Game Software and Utilities | 499 | 142,752 | 92.56% |
| 5. Exclude Playtests, Demos, OSTs, Servers, and SDKs | 786 | 141,966 | 92.05% |
| 6. Exclude Unowned Listings (`estimated_owners != "0 - 0"`) | 36,413 | 105,553 | 68.44% |
| 7. Review Reliability (`total_reviews >= 100`) | 83,303 | 22,250 | 14.43% |
| 8. Meaningful Playtime (`avg` and `median >= 10 min`) | 4,665 | 17,585 | 11.40% |
| **9. Live Active Player Base (`peak_ccu >= 1`)** | **5,719** | **11,866** | **7.69%** |

The final cleaned cohort covers **`11,866` standalone active Steam games** (`1997` to `2026`) with **`0` remaining null values**, exported to [steam_games_cleaned.csv](file:///c:/Users/flexycode/Desktop/CCADMACL_GROUP9_FINAL_PROJECT/outputs/steam_games_cleaned.csv). Global cleaned baselines are **`5.87 hrs`** median average playtime (mean **`18.36 hrs`**), **`85.03%`** median positive sentiment (mean **`82.13%`**), and **`1,173`** median total reviews.

### IQR Outlier Diagnosis (Retained for Winsorization and Log Scaling)

| Feature | Q1 | Median | Q3 | Upper IQR Fence | Upper Outliers | Outlier % |
|---|---:|---:|---:|---:|---:|---:|
| `avg_playtime_hours` | 2.93 | 5.87 | 13.77 | 30.02 | 1,275 | 10.74% |
| `total_reviews` | 418.25 | 1,173.00 | 4,036.00 | 9,462.62 | 1,675 | 14.12% |
| `peak_ccu` | 2.00 | 7.00 | 36.00 | 87.00 | 1,959 | 16.51% |
| `dlc_count` | 0.00 | 0.00 | 1.00 | 2.50 | 1,884 | 15.88% |
| `price` | 1.99 | 4.99 | 9.99 | 21.99 | 573 | 4.83% |

![Data Cleaning Funnel, EDA Distributions, and Top 12 Genres](outputs/figures/01_eda_distributions_and_genres.png)

![Candidate Feature Correlation Matrix](outputs/figures/02_feature_correlation_heatmap.png)

---

## Feature Engineering and PCA Compression (`Demo_3` Parts 6 and 7)

Correlation auditing across 11 candidate features revealed four redundant pairs above `|r| > 0.80`: `log_total_reviews` vs. `log_negative` (`r = 0.8900`), `log_total_reviews` vs. `log_owners` (`r = 0.8554`), `log_negative` vs. `log_owners` (`r = 0.8262`), and `log_avg_playtime` vs. `log_med_playtime` (`r = 0.8231`).

To avoid Euclidean dilution from sparse zero-inflated attributes (`dlc_count`, `price`), the clustering model uses **4 core behavioral dimensions** (`max |r| = 0.7412`):
- `sentiment_ratio`: positive review proportion (`positive / total_reviews`)
- `log_avg_playtime`: `log1p(average_playtime_forever)`
- `log_total_reviews`: `log1p(total_reviews)`
- `log_peak_ccu`: `log1p(peak_ccu)`

After train-only `1st-99th` percentile winsorization and `StandardScaler`, `PCA(n_components=2)` retains **`79.98%`** of total variance (**`PC1 = 55.53%`** capturing engagement and scale; **`PC2 = 24.45%`** capturing review sentiment with a `+0.958` loading on `sentiment_ratio`).

![PCA Scree Plot and Feature Loadings](outputs/figures/03_pca_scree_and_loadings.png)

### Ablation Comparison: Baseline Unreduced 7D vs. Cleaned 4D `PCA-2D` (`K-Means, k=5`)

| Pipeline Configuration | Train Silhouette | Test Silhouette | Train DBI (lower better) | Train CHI (higher better) |
|---|---:|---:|---:|---:|
| Baseline Unreduced 7D `StandardScaler` | 0.1545 | 0.1580 | 1.6978 | 2,068.14 |
| **Cleaned 4D `StandardScaler` + `PCA-2D`** | **0.3634** | **0.3533** | **0.8608** | **7,698.77** |
| **Net Improvement** | **+0.2088 (+135.2%)** | **+0.1953 (+123.6%)** | **-0.8370 (-49.3%)** | **+5,630.63 (+272.3%)** |

---

## Empirical Findings

### 1. Consumer Loyalty Across Top 12 Steam Genres (Objective 2)

| Genre | Active Games | Median Avg Playtime | Mean Sentiment | Median Peak CCU | Mean DLCs |
|---|---:|---:|---:|---:|---:|
| **Indie** | 7,029 | 4.83 hrs | 83.42% | 5.0 | 2.26 |
| **Action** | 5,058 | 5.63 hrs | 81.26% | 7.0 | 2.56 |
| **Adventure** | 4,938 | 5.38 hrs | 83.04% | 6.0 | 1.66 |
| **Simulation** | 3,326 | 7.14 hrs | 80.69% | 10.0 | 3.28 |
| **Casual** | 3,292 | 4.60 hrs | 83.72% | 5.0 | 1.88 |
| **Strategy** | 3,215 | 8.10 hrs | 79.75% | 10.0 | 3.82 |
| **RPG** | 3,195 | 8.62 hrs | 80.74% | 9.0 | 4.69 |
| **Free To Play** | 844 | 6.28 hrs | 75.19% | 15.0 | 8.61 |
| **Early Access** | 764 | 6.98 hrs | 80.77% | 13.5 | 0.68 |
| **Sports** | 501 | 7.13 hrs | 80.06% | 8.0 | 3.44 |
| **Massively Multiplayer** | 456 | **13.26 hrs** | **71.27%** | **33.0** | 3.09 |
| **Racing** | 412 | 5.88 hrs | 80.53% | 8.0 | 3.96 |

**Massively Multiplayer** games clearly embody the platform paradox at the genre level: they record the highest median playtime (**`13.26 hrs`**) and highest median peak CCU (**`33.0`**), yet suffer the lowest mean positive sentiment (**`71.27%`**).

### 2. Multi-Algorithm Unsupervised Clustering Comparison (Objective 3)

We swept `k = 2` to `8` for K-Means and GMM, built a Ward hierarchical dendrogram (`n = 1,500`), and tuned DBSCAN (`min_samples = 20`, selecting `eps = 0.3184`). Selecting **`k = 5`** yields balanced clusters (`min = 11.57%`) while isolating a dedicated **High-Playtime / Polarized-Sentiment Paradox** segment distinct from both high-scale loyal communities and low-playtime disappointments.

| Algorithm | Scope | Clusters | Noise % | Min Cluster % | Silhouette (higher better) | Davies-Bouldin (lower better) | Calinski-Harabasz (higher better) |
|---|---|---:|---:|---:|---:|---:|---:|
| **K-Means (`k=5`)** | **4k Benchmark** | **5** | **0.00%** | **11.62%** | **0.3601** | **0.8632** | **3,222.21** |
| Agglomerative Ward (`k=5`) | 4k Benchmark | 5 | 0.00% | 7.40% | 0.3499 | 0.9679 | 2,595.26 |
| DBSCAN (`eps=0.3184`) | 4k Benchmark (non-noise) | 2 | 5.75% | 0.55% | 0.4347 | 0.4579 | 106.65 |
| GMM Full-Cov (`k=5`) | 4k Benchmark | 5 | 0.00% | 5.22% | 0.2679 | 1.1540 | 2,357.33 |
| **K-Means (`k=5`)** | **Full Train (`n=9,492`)** | **5** | **0.00%** | **11.57%** | **0.3634** | **0.8608** | **7,698.77** |
| **K-Means (`k=5`)** | **Unseen Test (`n=2,374`)** | **5** | **0.00%** | **12.09%** | **0.3533** | **0.8589** | **1,877.11** |

While DBSCAN achieves a higher non-noise Silhouette (`0.4347`), it merges 93.7% of active games into one dense blob plus a tiny 0.55% outlier pocket (`CHI = 106.65`). **K-Means (`k=5`)** delivers the strongest balanced multi-archetype segmentation across all internal criteria and generalizes cleanly to unseen test data (`Silhouette` gap = `0.0101`).

![K-Means k-Selection Metrics](outputs/figures/04_kmeans_k_selection.png)

![Hierarchical Clustering Ward Dendrogram](outputs/figures/05_hierarchical_dendrogram.png)

![DBSCAN k-Distance Plot](outputs/figures/06_dbscan_kdistance.png)

![Multi-Algorithm PCA Comparison](outputs/figures/07_algorithm_comparison_pca.png)

### 3. Discovered Behavioral Archetypes and Genre Lift

| Cluster | Behavioral Archetype | Games | Share | Median Avg Playtime | Mean Sentiment | Median Peak CCU | Median Reviews | Median Neg Reviews | Mean DLCs | Median Price | Free % |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **0** | **Short & Acclaimed Indie Gems** | 4,122 | 34.74% | 2.94 hrs | 86.92% | 2.0 | 486.0 | 57.0 | 0.80 | \$4.19 | 6.5% |
| **1** | **High-Scale Long-Term Communities** | 1,502 | 12.66% | **27.51 hrs** | 87.24% | **448.0** | **23,563.5** | 2,545.5 | **12.01** | \$7.99 | 14.0% |
| **2** | **Play-and-Quit Disappointments** | 1,848 | 15.57% | 3.79 hrs | **63.16%** | 2.0 | 420.5 | 147.0 | 1.13 | \$2.99 | 13.5% |
| **3** | **Acclaimed Mid-Tier Favorites** | 2,992 | 25.21% | 7.85 hrs | **90.16%** | 19.0 | 2,820.5 | 247.0 | 1.81 | \$5.99 | 5.6% |
| **4** | **High-Playtime / Polarized-Sentiment Paradox** | 1,402 | 11.82% | **14.17 hrs** | **70.41%** | 22.0 | 2,329.5 | 632.5 | 5.61 | \$5.99 | **17.7%** |

**Genre-to-Archetype Lift Highlights:**
- **High-Playtime / Polarized-Sentiment Paradox (Cluster 4):** Over-represented by **Free To Play (`2.13x` lift)**, **Sports (`1.60x`)**, **RPG (`1.38x`)**, **Strategy (`1.34x`)**, **Simulation (`1.30x`)**, and **Early Access (`1.26x`)**.
- **High-Scale Long-Term Communities (Cluster 1):** Over-represented by **Free To Play (`1.59x`)**, **Action (`1.26x`)**, **Early Access (`1.22x`)**, and **RPG (`1.20x`)**, averaging **`12.01` DLCs** per title.
- **Play-and-Quit Disappointments (Cluster 2):** Over-represented by **Free To Play (`1.35x`)** and **Strategy (`1.27x`)**.
- **Short & Acclaimed Indie Gems (Cluster 0):** Over-represented by **Casual (`1.27x`)**, **Indie (`1.18x`)**, and **Adventure (`1.09x`)**.

![Behavioral Archetype Profiles Heatmap](outputs/figures/08_cluster_profiles_heatmap.png)

![Playtime vs Review Sentiment Paradox Quadrant Map](outputs/figures/09_playtime_sentiment_paradox_quadrant.png)

### 4. Notable Playtime and Sentiment Paradox Exemplars

Using the post-hoc diagnostic $\text{Paradox Score} = z(\log(1 + \text{avg\_playtime})) - z(\text{sentiment\_ratio})$ on titles with `>= 1,000` reviews, `>= 15h` average playtime, and `< 65%` positive reviews:

| Game | Assigned Archetype | Avg Playtime | Median Playtime | Positive % | Total Reviews | Peak CCU | Paradox Score |
|---|---|---:|---:|---:|---:|---:|---:|
| **Feed the Cups** | High-Playtime / Polarized-Sentiment Paradox | 39.7 hrs | 12.2 hrs | 29.69% | 13,208 | 1,161 | 5.574 |
| **Towns** | High-Playtime / Polarized-Sentiment Paradox | 27.7 hrs | 22.1 hrs | 26.63% | 2,801 | 4 | 5.538 |
| **Mirror 2: Project X** | High-Playtime / Polarized-Sentiment Paradox | 21.6 hrs | 2.6 hrs | 24.61% | 116,712 | 11 | 5.503 |
| **ATLAS** | High-Scale Long-Term Communities *(mega-scale boundary)* | 164.4 hrs | 24.0 hrs | 47.36% | 42,534 | 468 | 5.281 |
| **On The Road - The Truck Simulator** | High-Playtime / Polarized-Sentiment Paradox | 153.4 hrs | 3.3 hrs | 48.44% | 1,125 | 4 | 5.141 |
| **BlackShot: Mercenary Warfare FPS** | High-Playtime / Polarized-Sentiment Paradox | 261.0 hrs | 2.0 hrs | 54.18% | 3,027 | 14 | 5.100 |
| **Kerbal Space Program 2** | High-Playtime / Polarized-Sentiment Paradox | 18.0 hrs | 13.0 hrs | 29.55% | 29,384 | 62 | 4.970 |
| **PUBG: BATTLEGROUNDS** | High-Scale Long-Term Communities *(mega-scale boundary)* | 420.2 hrs | 96.5 hrs | 60.54% | 2,741,215 | 831,036 | 4.967 |
| **Cultivation Tales** | High-Playtime / Polarized-Sentiment Paradox | 40.4 hrs | 25.0 hrs | 37.58% | 13,639 | 7 | 4.963 |
| **Life is Feudal: MMO** | High-Playtime / Polarized-Sentiment Paradox | 51.1 hrs | 3.4 hrs | 40.67% | 7,291 | 9 | 4.902 |
| **Madden NFL 24** | High-Playtime / Polarized-Sentiment Paradox | 88.8 hrs | 34.0 hrs | 46.28% | 8,604 | 168 | 4.888 |

*Note on mega-scale boundary titles:* Because `PC1` weights total reviews and live CCU alongside playtime, blockbuster paradox games such as **PUBG: BATTLEGROUNDS** (`2.74M` reviews, `831k` CCU) and **ATLAS** (`42.5k` reviews) sit on the upper-right boundary of Cluster 1 (*High-Scale Long-Term Communities*), while the post-hoc `paradox_score` reliably captures both Cluster 4 paradox titles and mega-scale boundary outliers. *(Full top-15 list saved in [top_paradox_games.csv](file:///c:/Users/flexycode/Desktop/CCADMACL_GROUP9_FINAL_PROJECT/outputs/top_paradox_games.csv).)*

---

## Anti-Bias and Stability Audit Results

All six methodological integrity checks passed without artificial `96-100%` or `1.00` inflation:

| Audit Check | Observed Result | Acceptance Criterion | Status |
|---|---|---|---|
| **Balanced Cluster Sizes** | **11.57%** minimum cluster share | `>= 5.0%` | **PASS** |
| **Strong Realistic Silhouette** | **0.3634** (Full Train) / **0.3533** (Test) | `0.35 to 0.85` (no `>=0.95` artifact) | **PASS** |
| **Train vs. Unseen Test Silhouette Gap** | **0.0101** | `< 0.0300` | **PASS** |
| **Bootstrap Resample Stability (10x 80%)** | **ARI = 0.9131** ($\pm 0.0483$), **NMI = 0.8896** | `0.70 to 0.98` (honest, non-`1.00`) | **PASS** |
| **Out-of-Sample Holdout Agreement** | **89.17%** (`ARI = 0.7588`, `NMI = 0.7595`) | `75.0% to 96.0%` | **PASS** |
| **Leak-Free Disjoint Metadata CV Accuracy** | **42.06%** ($\pm 0.19\%$, vs. `34.74%` baseline) | `> Baseline` and `< 95%` | **PASS** |

![Stability, Silhouette Upgrade, and Per-Cluster Audit](outputs/figures/10_stability_and_bias_audit.png)

---

## Repository Structure

```text
CCADMACL_GROUP9_FINAL_PROJECT/
├── .gitignore
├── IMPLEMENTATION_PLAN.md              # Phased roadmap, consultation revisions, and governance rules
├── README.md                           # Project documentation and verified empirical findings
├── notebooks/
│   └── steam_playtime_sentiment_paradox.ipynb   # Executed end-to-end cleaning & ML notebook
├── outputs/
│   ├── figures/                        # 10 manuscript-ready visualizations (01 to 10)
│   ├── results_summary.json            # Machine-readable verified metrics and profiles
│   ├── steam_games_cleaned.csv         # Cleaned active dataset (11,866 games, 0 nulls)
│   └── top_paradox_games.csv           # Top 15 high-playtime / low-sentiment paradox titles
└── source/
    ├── asset/consultation/             # Professor consultation revision notes
    ├── docs/                           # Original proposal presentation PDF
    ├── hugging-face/                   # Local cache for Parquet shards (gitignored)
    └── reference-demo/                 # Course reference demos (Demo_1 to Demo_5)
```

---

## Reproducibility and Quickstart

### Run Locally
1. Ensure Python 3.10+ with `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`, `pyarrow`, `requests`, and `nbconvert` installed.
2. Execute the notebook (downloads and caches the Hugging Face Parquet shards into `source/hugging-face/` on first run):
   ```bash
   python -m nbconvert --to notebook --execute --inplace notebooks/steam_playtime_sentiment_paradox.ipynb --ExecutePreprocessor.timeout=600
   ```
3. All plots, `steam_games_cleaned.csv`, `top_paradox_games.csv`, and `results_summary.json` are generated automatically inside `outputs/`.

### Run in Google Colab
Open [steam_playtime_sentiment_paradox.ipynb](file:///c:/Users/flexycode/Desktop/CCADMACL_GROUP9_FINAL_PROJECT/notebooks/steam_playtime_sentiment_paradox.ipynb) in Colab and run all cells. The notebook fetches the dataset directly from Hugging Face over HTTPS with no API keys required.

---

## Limitations and Data-Bias Notes
- **Observational Platform Snapshot:** `estimated_owners` and `average_playtime_forever` represent cumulative storefront estimates rather than longitudinal player logs. Idle or card-farming titles can inflate raw playtime averages (mitigated here via standalone filtering, minimum review/playtime thresholds, and `1st-99th` percentile winsorization).
- **Continuous Market Spectrum:** Active Steam games occupy a continuous engagement-sentiment space rather than isolated islands (`Silhouette = 0.3634`), so mega-scale paradox titles near cluster borders benefit from combining cluster labels with the post-hoc `paradox_score`.
- **Cumulative Review Ratios:** Lifetime `positive` and `negative` counts aggregate reviews across a game's entire lifespan; temporary review bombing or post-launch redemption arcs appear only as cumulative ratios in static snapshots.
