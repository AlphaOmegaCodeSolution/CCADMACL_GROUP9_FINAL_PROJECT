# Identifying the Playtime and Review Sentiment Paradox in Steam Games using Unsupervised Machine Learning

> **Advanced Machine Learning (`CCADMACL` / `COM243ML`) — Group 9 Final Project**  
> **Assigned Field Topic:** Consumer Behavior & E-Commerce  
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

## Project Overview & Motivation

In digital e-commerce and gaming platforms like Steam, **high playtime is traditionally assumed to reflect high consumer satisfaction**. However, platform telemetry reveals a striking **Playtime–Sentiment Paradox**: many titles accumulate massive average player hours and active concurrent user bases alongside overwhelmingly mixed or negative review ratios—driven by live-service friction, aggressive monetization, server instability, or love-hate competitive loops—while short narrative or indie games earn 95%+ positive acclaim in under two hours.

This project applies **unsupervised machine learning** (without pre-labeled ground-truth tiers) to `154,221` Steam catalog entries—cleaned down to `20,849` actively played and reviewed games—to uncover, compare, and validate distinct consumer behavior archetypes across playtime, sentiment, concurrency, monetization, and genre structure.

---

## Objectives

### General Objective
To **identify** and analyze behavioral segments where player playtime diverges from positive and negative review sentiment in Steam games using unsupervised machine learning techniques.

### Specific Objectives
1. **Data Collection & Preprocessing:** Collect, clean, and preprocess the Steam Games Dataset by excluding non-game utilities and inactive titles, handling missing values, and engineering sentiment ratios and log-scaled engagement features.
2. **Consumer Loyalty & Feature Analysis:** Analyze player engagement metrics—including average and median playtime, recommendations, positive and negative reviews, peak concurrent users (`peak_ccu`), DLC counts, and game genres—to identify key factors associated with consumer loyalty versus dissatisfaction.
3. **Unsupervised Model Development & Comparison:** Build, train, and compare unsupervised clustering models (**K-Means**, **Agglomerative Hierarchical Ward**, **DBSCAN**, and **Gaussian Mixture Models**) using internal validation metrics (Silhouette, Davies–Bouldin, Calinski–Harabasz) and dimensionality reduction visualizations (PCA) to segment Steam games into distinct behavioral archetypes—including high-playtime / low-sentiment paradox titles, play-and-quit disappointments, and satisfied long-term communities.

---

## Pipeline Architecture & Anti-Bias Protocol

```mermaid
flowchart LR
    A["Hugging Face Parquet<br/>(154,221 Raw Entries)"] --> B["Domain Filtering<br/>(20,849 Active Games)"]
    B --> C["Feature Engineering<br/>& Collinearity Pruning (|r|<=0.77)"]
    C --> D["Strict 80/20 Split<br/>(16,679 Train / 4,170 Test)"]
    D --> E["Train-Only Winsorization<br/>+ StandardScaler + PCA"]
    E --> F["4-Model Comparison<br/>K-Means | Ward | DBSCAN | GMM"]
    F --> G["5 Behavioral Archetypes<br/>& Genre Lift Analysis"]
    F --> H["Anti-Bias & Stability Audit<br/>Bootstrap | Holdout | Metadata CV"]
```

### Anti-Bias & Leak-Free Integrity Rules
To prevent inflated, artificial metrics (`96–100%` or `1.00`) and ensure scientific rigor:
1. **Zero Data Leakage:** Winsorization (`0.5th–99.5th` percentiles), `StandardScaler`, and `PCA` are fit **only on the 80% training split** (`16,679` games) and applied to the unseen 20% test split (`4,170` games).
2. **Domain-Only Filtering:** Inactive titles are removed strictly via neutral activity criteria (`total_reviews >= 50`, `average_playtime_forever > 0`, `median_playtime_forever > 0`), never tuned to inflate Silhouette scores.
3. **Collinearity Pruning (`|r| > 0.85`):** Redundant magnitude features (`log_med_playtime`, `log_recommendations`, `log_owners`) are dropped so distance metrics do not double-count popularity (`max remaining |r| = 0.7727`).
4. **No Circular Label Evaluation:** Cluster quality is never "tested" by training a supervised model on the clustering inputs. Instead, external validity is audited via **30 disjoint metadata features** (genres, categories, OS support, release year, achievements, `is_free`), and out-of-sample stability is kept in a realistic **~85–95% (`0.85–0.95`)** band rather than an artificial `1.00`.

---

## Dataset & Feature Engineering Summary

- **Repository:** [FronkonGames/steam-games-dataset](https://huggingface.co/datasets/FronkonGames/steam-games-dataset) (official Hugging Face Parquet shards `0000.parquet` & `0001.parquet`)
- **Release Years Covered:** `1997 – 2026`
- **Global Active Baseline (`n = 20,849`):** Median Average Playtime = **`3.87 hrs`** (Mean = `15.16 hrs`), Median Positive Sentiment = **`81.73%`** (Mean = `78.36%`), Median Reviews = **`451`**

### Data Cleaning & Filtering Funnel

| Stage | Games Remaining | % of Raw Catalog |
|---|---:|---:|
| Raw Hugging Face Dataset | 154,221 | 100.00% |
| After Deduplication & Valid Title | 154,218 | 100.00% |
| Exclude Non-Game Software/Utilities | 153,003 | 99.21% |
| Active Review Threshold (`total_reviews >= 50`) | 30,292 | 19.64% |
| **Active Playtime Filter (`avg > 0` & `median > 0`)** | **20,849** | **13.52%** |

### Final Orthogonal Clustering Features (7 Dimensions)

| Feature | Definition | Behavioral Role |
|---|---|---|
| `sentiment_ratio` | `positive / (positive + negative)` | Player satisfaction & review valence |
| `log_avg_playtime` | `log1p(average_playtime_forever)` | Long-run time commitment |
| `playtime_skew_ratio` | `log1p(avg_playtime / (median_playtime + 1))` | Hardcore-tail retention vs. casual drop-off |
| `log_total_reviews` | `log1p(positive + negative)` | Overall market & review scale |
| `log_peak_ccu` | `log1p(peak_ccu)` | Live concurrent community activity |
| `log_dlc_count` | `log1p(dlc_count)` | Post-launch monetization & expansion depth |
| `log_price` | `log1p(price)` | Retail price tier (separates Free-to-Play from premium) |

![EDA Distributions and Top Genres](outputs/figures/01_eda_distributions_and_genres.png)

![Candidate Feature Correlation Matrix](outputs/figures/02_feature_correlation_heatmap.png)

---

## Empirical Findings

### 1. Consumer Loyalty Across Top 12 Steam Genres (Objective 2)

- **Highest Engagement / Lowest Sentiment Paradox:** **Massively Multiplayer** titles log the highest median average playtime (**`7.24 hrs`**) and highest median peak CCU (**`7.0`**) among top genres, yet suffer the **lowest mean positive sentiment (`68.25%`)**.
- **Deep Single-Player & Franchise Loyalty:** **RPG (`5.68 hrs`, `77.97%` positive, `3.31` avg DLCs)**, **Strategy (`5.43 hrs`, `76.56%`, `2.67` DLCs)**, and **Simulation (`4.38 hrs`, `76.98%`, `2.25` DLCs)** drive sustained long-term retention.
- **High-Satisfaction Bite-Sized Titles:** **Adventure (`3.83 hrs`, `79.12%`)**, **Casual (`3.40 hrs`, `79.10%`)**, and **Indie (`3.48 hrs`, `78.81%`)** maintain the strongest review sentiment despite shorter sessions.

### 2. Multi-Algorithm Clustering Comparison (Objective 3)

We swept $k \in \{2..8\}$ for K-Means and GMM, generated a Ward Hierarchical dendrogram (`n = 1,500`), and tuned DBSCAN (`min_samples = 14`, selecting `eps = 0.966`). Selecting **`k = 5`** (the highest Silhouette among domain-eligible `k >= 4` partitions with `min_cluster_pct >= 5%`) gives the following apples-to-apples comparison on the shared `5,000`-game benchmark and full splits:

| Algorithm | Scope | Clusters | Noise % | Min Cluster % | Silhouette ($\uparrow$) | Davies–Bouldin ($\downarrow$) | Calinski–Harabasz ($\uparrow$) |
|---|---|---:|---:|---:|---:|---:|---:|
| **K-Means (`k=5`)** | **5k Benchmark** | **5** | **0.00%** | **5.16%** | **0.1625** | **1.6695** | **1,173.76** |
| Agglomerative Ward (`k=5`) | 5k Benchmark | 5 | 0.00% | 2.50% | 0.1118 | 1.8511 | 910.83 |
| DBSCAN (`eps=0.966`) | 5k Benchmark (non-noise) | 2 | 22.80% | 23.12% | 0.1211 | 2.4257 | 469.88 |
| GMM Full-Cov (`k=5`) | 5k Benchmark | 5 | 0.00% | 4.74% | 0.0537 | 3.2554 | 476.52 |
| **K-Means (`k=5`)** | **Full Train (`n=16,679`)** | **5** | **0.00%** | **5.19%** | **0.1668** | **1.6521** | **4,081.34** |
| **K-Means (`k=5`)** | **Unseen Test (`n=4,170`)** | **5** | **0.00%** | **5.61%** | **0.1648** | **1.6706** | **979.82** |

**K-Means (`k=5`)** outperforms Agglomerative Ward, DBSCAN, and GMM across all three internal metrics while generalizing cleanly to unseen test data (`Silhouette` difference = `0.0020`).

![K-Means Selection Metrics](outputs/figures/04_kmeans_k_selection.png)

![Multi-Algorithm PCA Comparison](outputs/figures/07_algorithm_comparison_pca.png)

### 3. Discovered Behavioral Archetypes & Genre Lift

| Cluster | Behavioral Archetype | Games | Share | Median Avg Playtime | Mean Sentiment | Median Peak CCU | Median Reviews | Mean DLCs | Median Price | Free % |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **0** | **Play-and-Quit Disappointments** | 4,017 | 19.27% | 2.78 hrs | **54.84%** | 0.0 | 176 | 0.34 | \$1.69 | 14.4% |
| **1** | **F2P & Hardcore-Tail Paradox** | 1,099 | 5.27% | **15.10 hrs** | 80.19% | 39.0 | 5,124 | 1.92 | \$0.69 | **46.6%** |
| **2** | **Satisfied Long-Term Communities** | 2,214 | 10.62% | **17.08 hrs** | **84.88%** | **145.0** | **10,769** | **13.12** | \$9.74 | 3.6% |
| **3** | **Short & Acclaimed Indie Gems** | 7,273 | 34.88% | **1.88 hrs** | 83.70% | 0.0 | 232 | 0.42 | \$2.23 | 12.2% |
| **4** | **Premium Mid-Market Favorites** | 6,246 | 29.96% | 6.08 hrs | 84.65% | 5.0 | 848 | 0.86 | \$7.79 | 0.8% |

**Key Behavioral Insights:**
- **Playtime Skew (`z = +3.08`) Drives the F2P Paradox:** Cluster 1 (*F2P & Hardcore-Tail Paradox*, `46.6%` free-to-play, **`5.87x` Free-To-Play genre lift**) exhibits extreme divergence between mean and median playtime—where a dedicated competitive/grinding tail invests hundreds of hours while casual entrants churn with polarized reviews.
- **DLC Ecosystem Signals Loyal Communities:** Cluster 2 (*Satisfied Long-Term Communities*) averages **`13.12` DLCs**, `145` median peak CCU, `10,769` median reviews, and `84.88%` positive sentiment (`RPG` lift `1.36x`, `Simulation` lift `1.26x`, `Strategy` lift `1.25x`).
- **Disappointments Churn Early:** Cluster 0 (*Play-and-Quit Disappointments*, `19.27%` of active games) suffers **`54.84%`** mean sentiment and drops off at `2.78 hrs` median average playtime (`Early Access` lift `1.24x`, `Free To Play` lift `1.31x`).

![Cluster Profiles Heatmap](outputs/figures/08_cluster_profiles_heatmap.png)

![Playtime vs Sentiment Paradox Quadrant](outputs/figures/09_playtime_sentiment_paradox_quadrant.png)

### 4. Notable Playtime–Sentiment Paradox Exemplars (`Paradox Score`)

Using the post-hoc diagnostic $\text{Paradox Score} = z(\log(1 + \text{avg\_playtime})) - z(\text{sentiment\_ratio})$ on substantial titles (`>= 1,000` reviews, `>= 15h` avg playtime, `< 65%` positive), notable real-world paradox titles include:

| Game | Assigned Archetype | Avg Playtime | Median Playtime | Positive % | Total Reviews | Peak CCU | Paradox Score |
|---|---|---:|---:|---:|---:|---:|---:|
| **Feed the Cups** | Satisfied Long-Term Communities *(borderline)* | 39.7 hrs | 12.2 hrs | 29.69% | 13,208 | 1,161 | 4.787 |
| **Towns** | Play-and-Quit Disappointments | 27.7 hrs | 22.1 hrs | 26.63% | 2,801 | 4 | 4.750 |
| **Mirror 2: Project X** | F2P & Hardcore-Tail Paradox | 21.6 hrs | 2.6 hrs | 24.61% | 116,712 | 11 | 4.716 |
| **ATLAS** | F2P & Hardcore-Tail Paradox | 164.4 hrs | 24.0 hrs | 47.36% | 42,534 | 468 | 4.572 |
| **BlackShot: Mercenary Warfare FPS** | F2P & Hardcore-Tail Paradox | 261.0 hrs | 2.0 hrs | 54.18% | 3,027 | 14 | 4.431 |
| **Bless Online** | F2P & Hardcore-Tail Paradox | 43.5 hrs | 6.5 hrs | 37.32% | 9,868 | 0 | 4.347 |
| **PUBG: BATTLEGROUNDS** | F2P & Hardcore-Tail Paradox | 420.2 hrs | 96.5 hrs | 60.54% | 2,741,215 | 831,036 | 4.329 |
| **Cultivation Tales** | Play-and-Quit Disappointments | 40.4 hrs | 25.0 hrs | 37.58% | 13,639 | 7 | 4.280 |
| **Kerbal Space Program 2** | Satisfied Long-Term Communities *(borderline)* | 18.0 hrs | 13.0 hrs | 29.55% | 29,384 | 62 | 4.270 |

*(Full top-15 list exported to [top_paradox_games.csv](file:///c:/Users/flexycode/Desktop/CCADMACL_GROUP9_FINAL_PROJECT/outputs/top_paradox_games.csv).)*

---

## Anti-Bias & Stability Audit Results

All six methodological integrity checks passed without artificial `96–100%` or `1.00` inflation:

| Audit Check | Observed Result | Acceptance Criterion | Status |
|---|---|---|---|
| **No Degenerate / Tiny Clusters** | **5.19%** minimum cluster share | `>= 3.0%` | **PASS** |
| **Realistic Behavioral Silhouette** | **0.1668** (Full Train) | `0.15 to 0.85` (no `>=0.95` artifact) | **PASS** |
| **Train vs. Unseen Test Silhouette Gap** | **0.0020** (`0.1668` vs. `0.1648`) | `< 0.0300` | **PASS** |
| **Bootstrap Resample Stability (10x 80%)** | **ARI = 0.8894** ($\pm 0.1025$), **NMI = 0.8828** | `0.70 to 0.98` (honest, non-`1.00`) | **PASS** |
| **Out-of-Sample Holdout Agreement** | **93.62%** (`ARI = 0.8473`, `NMI = 0.8209`) | `75.0% to 96.0%` | **PASS** |
| **Leak-Free Disjoint Metadata CV Accuracy** | **49.94%** ($\pm 0.73\%$, vs. `34.88%` baseline) | `> Baseline` and `< 95%` | **PASS** |

![Stability and Bias Audit](outputs/figures/10_stability_and_bias_audit.png)

---

## Repository Structure

```text
CCADMACL_GROUP9_FINAL_PROJECT/
├── .gitignore
├── IMPLEMENTATION_PLAN.md              # Phased project roadmap, consultation revisions & governance rules
├── README.md                           # Project documentation & verified empirical findings
├── notebooks/
│   └── steam_playtime_sentiment_paradox.ipynb   # Executed end-to-end analysis notebook
├── outputs/
│   ├── figures/                        # 10 publication-ready visualizations (01–10)
│   ├── results_summary.json            # Machine-readable verified metrics & profiles
│   └── top_paradox_games.csv           # Top 15 high-playtime / low-sentiment paradox titles
└── source/
    ├── asset/consultation/             # Professor consultation revision notes
    ├── docs/                           # Original proposal presentation PDF
    ├── hugging-face/                   # Local cache for Parquet shards (gitignored)
    └── reference-demo/                 # Course reference demos (Demo_1 – Demo_5)
```

---

## Reproducibility & Quickstart

### Run Locally
1. Ensure Python 3.10+ with `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`, `pyarrow`, `requests`, and `nbconvert` installed.
2. Execute the notebook (automatically downloads and caches the Hugging Face Parquet shards into `source/hugging-face/` on first run):
   ```bash
   python -m nbconvert --to notebook --execute --inplace notebooks/steam_playtime_sentiment_paradox.ipynb --ExecutePreprocessor.timeout=600
   ```
3. All plots and JSON/CSV summaries are saved automatically under `outputs/`.

### Run in Google Colab
Open [steam_playtime_sentiment_paradox.ipynb](file:///c:/Users/flexycode/Desktop/CCADMACL_GROUP9_FINAL_PROJECT/notebooks/steam_playtime_sentiment_paradox.ipynb) in Colab and run all cells (the notebook downloads directly from Hugging Face via HTTPS without requiring API keys).

---

## Limitations & Ethical / Data-Bias Notes
- **Steam Spy & Storefront Snapshot:** `estimated_owners` and `average_playtime_forever` are observational platform aggregates; idle-farming/card-idler titles can inflate raw playtime averages (mitigated here by `playtime_skew_ratio`, winsorization, and minimum review filtering).
- **Soft Behavioral Boundaries:** Steam games form a continuous behavioral spectrum rather than isolated islands (`Silhouette = 0.1668`), meaning borderline paradox titles (e.g., *Kerbal Space Program 2*, *Feed the Cups*) sit near cluster boundaries—captured cleanly by GMM posterior uncertainty and our post-hoc `paradox_score`.
- **Historical Review Accumulation:** Lifetime `positive` and `negative` counts aggregate reviews since launch; sudden review-bombing or post-launch redemption arcs appear only as cumulative ratios in static snapshots.
