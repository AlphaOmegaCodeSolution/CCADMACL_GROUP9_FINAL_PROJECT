# Implementation Plan — Identifying the Playtime and Review Sentiment Paradox in Steam Games using Unsupervised Machine Learning

**Course:** Advanced Machine Learning (`CCADMACL` / `COM243`)  
**Assigned Field Topic:** Consumer Behavior & E-Commerce  
**Group:** Group 9 *(Group Name: TBD — previously drafted as `TEAMBA` in proposal slides)*  
**Group Leader:** Lasay, Francis Adrian M.  
**Members:**
- Dela Rosa, Mackie Dean L.
- Galvez, Clifford Ais S.
- Masirag, Gabrielle Joshua R.
- Talosig, Jay Arre P.

**Primary Executable Notebook:** [steam_playtime_sentiment_paradox.ipynb](file:///c:/Users/flexycode/Desktop/CCADMACL_GROUP9_FINAL_PROJECT/notebooks/steam_playtime_sentiment_paradox.ipynb)  
**Verified Empirical Outputs:** [results_summary.json](file:///c:/Users/flexycode/Desktop/CCADMACL_GROUP9_FINAL_PROJECT/outputs/results_summary.json) | [top_paradox_games.csv](file:///c:/Users/flexycode/Desktop/CCADMACL_GROUP9_FINAL_PROJECT/outputs/top_paradox_games.csv)

---

## 1. Project Charter & Consultation Revision Traceability

During consultation on the proposal documents ([Proposal Slides](file:///c:/Users/flexycode/Desktop/CCADMACL_GROUP9_FINAL_PROJECT/source/docs/White%20And%20Blue%20Modern%20Technology%20For%20Everyone%20Presentation.pdf) and [Consultation Notes](file:///c:/Users/flexycode/Desktop/CCADMACL_GROUP9_FINAL_PROJECT/source/asset/consultation/Advance%20Machine%20Learning%20Project.jpg)), the professor required specific terminology, scope, and anti-bias adjustments:

| Item | Original Proposal Draft | Revised & Implemented Version |
|---|---|---|
| **Project Title** | *"Playtime and Review Sentiment Paradox Discovery in Steam Games using Machine Learning"* | **"Identifying the Playtime and Review Sentiment Paradox in Steam Games using Unsupervised Machine Learning"** *(revised `"Discovery"` $\to$ `"Identifying"`)* |
| **General Objective Verb** | *"To discover and analyze behavioral segments..."* | **"To identify and analyze behavioral segments where player playtime diverges from positive and negative review sentiment in Steam games using unsupervised machine learning techniques."** *(revised `"discover"` $\to$ `"identify"`)* |
| **Specific Objectives 3 & 4** | Separate objectives for model building and evaluation | **Merged into Specific Objective 3 ("Comparison"):** build, train, and **compare** multiple unsupervised clustering algorithms (K-Means, Agglomerative Ward, DBSCAN, GMM) using Silhouette, Davies–Bouldin, Calinski–Harabasz, and PCA visualizations |
| **Anti-Bias / Metric Integrity** | Risk of inflated metrics (`96–100%` or `1.00`) from data leakage or circular evaluation | Strict **6-Rule Anti-Bias & Leak-Free Validation Protocol** (80/20 split prior to transform fitting, domain-only activity filter, collinearity pruning, bootstrap stability, and disjoint-metadata CV audit) |
| **Group Name** | Drafted as `TEAMBA` on proposal cover | **Group 9** *(Official Group Name: TBD)* |

---

## 2. Phased Technical Implementation Roadmap

Aligned directly with the course curriculum (`Demo_3_Feature_Engineerin.ipynb`, `Demo_4_Unsupervised_Learning.ipynb`, and `Demo_5_Clustering_Algorithms.ipynb`):

### Phase 1: Data Acquisition, Cleaning & Activity Filtering (Objective 1)
- **Source:** Official Hugging Face Parquet shards (`0000.parquet` and `0001.parquet`) of [`FronkonGames/steam-games-dataset`](https://huggingface.co/datasets/FronkonGames/steam-games-dataset) (`154,221` raw records, `46` schema columns).
- **Schema Selection:** Load `21` behavioral, review, monetization, and metadata columns and normalize to `snake_case`.
- **Transparent Domain Filtering Funnel:**
  1. Deduplicate on `app_id` and drop missing titles (`154,218` remaining).
  2. Exclude strictly non-game software/utility entries (`Utilities`, `Video Production`, `Audio Production`, etc., leaving `153,003` games).
  3. Apply minimum review reliability threshold `total_reviews >= 50` (`30,292` games).
  4. Require active engagement (`average_playtime_forever > 0` and `median_playtime_forever > 0`), yielding **`20,849` active Steam games (`13.52%` of raw catalog)**.
- **Parsing:** Convert `estimated_owners` intervals to numeric midpoints, `release_date` to `release_year` (`1997–2026`), and comma-separated `genres`/`categories` into structured lists.

### Phase 2: Exploratory Data Analysis & Consumer Loyalty Drivers (Objective 2)
- Quantify heavy right-skew across engagement counts (`avg_playtime_hours` median `3.87h` vs mean `15.16h`; `sentiment_ratio` median `81.73%`).
- Aggregate engagement and loyalty metrics across the **Top 12 Steam Genres** (`Indie`, `Action`, `Adventure`, `Casual`, `Simulation`, `Strategy`, `RPG`, `Free To Play`, `Early Access`, `Sports`, `Racing`, `Massively Multiplayer`) to isolate retention vs. friction patterns (e.g., *Massively Multiplayer* holds the highest median playtime at `7.24h` alongside the lowest mean positive sentiment at `68.25%`).
- Inspect full pairwise correlations across `10` candidate behavioral features.

### Phase 3: Feature Engineering, Collinearity Pruning & Leak-Free Preprocessing (`Demo_3`)
- **Log1p & Ratio Engineering:** Construct `sentiment_ratio`, `log_avg_playtime`, `log_med_playtime`, `playtime_skew_ratio = log1p(avg_playtime / (med_playtime + 1))`, `log_total_reviews`, `log_recommendations`, `log_peak_ccu`, `log_dlc_count`, `log_price`, and `log_owners`.
- **Collinearity Pruning (`|r| > 0.85`):** Drop `log_med_playtime` (`r = 0.9053` with `log_avg_playtime`), `log_recommendations`, and `log_owners`, leaving **`7` orthogonal behavioral features** with maximum pairwise `|r| = 0.7727`:
  `['sentiment_ratio', 'log_avg_playtime', 'playtime_skew_ratio', 'log_total_reviews', 'log_peak_ccu', 'log_dlc_count', 'log_price']`.
- **Strict 80/20 Train/Test Split (`random_state=42`):** Split into `16,679` training and `4,170` unseen test games **before** fitting `0.5th/99.5th` winsorization clipping bounds, `StandardScaler`, and `PCA` (`60.16%` 2D cumulative variance: `PC1 = 43.70%`, `PC2 = 16.47%`).

### Phase 4: Multi-Algorithm Clustering & Comparison (`Demo_4` & `Demo_5` — Objective 3)
- **K-Means (`k = 2..8`, `n_init=20`):** Evaluate Elbow Inertia, Silhouette, Davies–Bouldin (DBI), Calinski–Harabasz (CHI), and minimum cluster share. Select **`k = 5`** (highest Silhouette among domain-eligible `k >= 4` with `min_cluster_pct >= 5%`).
- **Hierarchical / Agglomerative Clustering (Ward Linkage):** Plot truncated dendrogram (`n = 1,500` subsample) and evaluate `k = 5` on a shared `5,000`-game deterministic benchmark.
- **DBSCAN (`min_samples = 14`):** Sweep $k$-distance percentiles (`20th–90th`); select `eps = 0.966`, capturing `2` dense cores while flagging `22.80%` sparse/extreme titles as noise (`-1`).
- **Gaussian Mixture Model (GMM, Full Covariance, `k = 2..8`):** Track BIC/AIC and compare `k = 5` soft probabilistic clustering against K-Means, Ward, and DBSCAN.

### Phase 5: Behavioral Archetype Interpretation & Paradox Identification
- Profile all `5` K-Means clusters in original units (playtime hours, sentiment %, peak CCU, total reviews, DLC count, price, free-to-play %, top genres).
- Apply **Genre-to-Archetype Lift Analysis** (analogous to `Demo_4` association rules) to measure which genres are over-represented in each archetype (`Free To Play` achieves a **`5.87x` lift** in the *F2P & Hardcore-Tail Paradox* cluster).
- Compute a post-hoc diagnostic `paradox_score = z(log_avg_playtime) - z(sentiment_ratio)` (never used in clustering) to extract high-playtime / low-sentiment paradox exemplars (e.g., *PUBG: BATTLEGROUNDS*, *ATLAS*, *Mirror 2: Project X*, *Kerbal Space Program 2*).

### Phase 6: Anti-Bias, Stability & Generalization Audit
- Execute 4 quantitative integrity checks (Bootstrap Resample Stability, Out-of-Sample Holdout Transfer Agreement, Leak-Free Disjoint-Metadata 5-Fold CV Predictability, and Automated Red-Flag Thresholds) to prove results are non-leaked, stable, and free of artificial `96–100%` or `1.00` bias.

---

## 3. Anti-Bias & Metric Integrity Governance Rules

| Rule | Why It Prevents Bias | Implemented Enforcement |
|---|---|---|
| **1. Zero Preprocessing Leakage** | Fitting scalers or quantile clippers on the full dataset leaks test distribution statistics into training. | `train_test_split(test_size=0.20)` precedes winsorization, `StandardScaler`, `PCA`, and all clustering fits. |
| **2. Realistic Internal Metric Bounds** | On continuous consumer datasets, Silhouette `>= 0.95` only occurs from tiny outlier-blob clusters or trivial 1D thresholds. | Require `0.15 <= Silhouette < 0.85` and `min_cluster_pct >= 3%` (observed Full Train `Sil = 0.1668`, `min_cluster = 5.19%`). |
| **3. Target Stability Band (`~85–95%`, never `1.00`)** | Perfect `1.00` stability or `96–100%` agreement signals deterministic threshold rules or duplicate leakage rather than real clustering. | Observed Bootstrap ARI = `0.8894`, Holdout Hungarian Agreement = `93.62%` (both naturally inside the non-trivial target band). |
| **4. No Circular Label Classification** | Training a supervised classifier on clustering inputs to predict cluster labels yields ~98–100% by tautology. | External predictability uses **only 30 disjoint metadata features** (genres, categories, OS, release year, achievements, `is_free`), yielding `49.94%` CV accuracy vs. `34.88%` majority baseline. |
| **5. Transparent Activity Filtering** | Tuning review thresholds to maximize Silhouette is cherry-picking. | Fixed domain rule (`total_reviews >= 50`, positive playtime) justified solely by statistical review reliability. |
| **6. Full Sweep Disclosure** | Hiding unfavorable $k$ or failing algorithms misleads reviewers. | Report all $k \in \{2..8\}$, all DBSCAN $\varepsilon$ sweeps (`22.8%` noise), and lower GMM/Ward Silhouette values honestly. |

---

## 4. Group 9 Role & Responsibility Matrix

| Member | Role | Core Responsibilities |
|---|---|---|
| **Lasay, Francis Adrian M.** | Group Leader & Pipeline Lead | Project coordination, Hugging Face Parquet ingestion, leak-free preprocessing pipeline, and GitHub repository documentation |
| **Dela Rosa, Mackie Dean L.** | EDA & Feature Engineering Lead | Activity filtering funnel, genre loyalty analysis, `log1p` transforms, and `|r| > 0.85` collinearity pruning |
| **Galvez, Clifford Ais S.** | Unsupervised Modeling Lead | K-Means $k$-sweep, Hierarchical Ward dendrogram, DBSCAN $k$-distance tuning, and GMM comparison |
| **Masirag, Gabrielle Joshua R.** | Validation & Anti-Bias Lead | Bootstrap ARI/NMI stability runs, unseen holdout transfer audit, and leak-free disjoint-metadata CV check |
| **Talosig, Jay Arre P.** | Visualization & Archetype Lead | PCA projections, centroid heatmaps, Playtime–Sentiment Paradox quadrant mapping, and final presentation slides |

---

## 5. Risk Register & Mitigation

| Risk | Likelihood | Impact | Mitigation Implemented |
|---|---|---|---|
| **Heavy feature collinearity distorting Euclidean distances** | High | High | Pruned `log_med_playtime`, `log_recommendations`, and `log_owners`, capping max pairwise `|r|` at `0.7727`. |
| **Live-service mega-outliers pulling K-Means centroids** | High | Medium | Applied `0.5th–99.5th` percentile winsorization fit on training data only (`Demo_3` best practice). |
| **Non-game Steam software skewing playtime outliers** | Medium | Medium | Excluded software-only categories (`Utilities`, `Video Production`, etc., `1,215` apps) prior to modeling. |
| **Professor rejecting artificially inflated `96–100%` metrics** | High | Critical | Enforced 6-rule anti-bias audit proving `Sil = 0.1668`, Bootstrap ARI = `0.8894`, Holdout Agreement = `93.62%`, and Metadata CV = `49.94%`. |
