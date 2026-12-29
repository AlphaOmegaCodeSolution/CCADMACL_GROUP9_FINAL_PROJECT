# Implementation Plan: Identifying the Playtime and Review Sentiment Paradox in Steam Games using Unsupervised Machine Learning

**Course:** Advanced Machine Learning (`CCADMACL` / `COM243`)  
**Assigned Field Topic:** Consumer Behavior and E-Commerce  
**Group:** Group 9 *(Group Name: TBD, previously drafted as `TEAMBA` in proposal slides)*  
**Group Leader:** Lasay, Francis Adrian M.  
**Members:**
- Dela Rosa, Mackie Dean L.
- Galvez, Clifford Ais S.
- Masirag, Gabrielle Joshua R.
- Talosig, Jay Arre P.

**Primary Executable Notebook:** [steam_playtime_sentiment_paradox.ipynb](file:///c:/Users/flexycode/Desktop/CCADMACL_GROUP9_FINAL_PROJECT/notebooks/steam_playtime_sentiment_paradox.ipynb)  
**Cleaned Dataset Export:** [steam_games_cleaned.csv](file:///c:/Users/flexycode/Desktop/CCADMACL_GROUP9_FINAL_PROJECT/outputs/steam_games_cleaned.csv)  
**Verified Empirical Outputs:** [results_summary.json](file:///c:/Users/flexycode/Desktop/CCADMACL_GROUP9_FINAL_PROJECT/outputs/results_summary.json) | [top_paradox_games.csv](file:///c:/Users/flexycode/Desktop/CCADMACL_GROUP9_FINAL_PROJECT/outputs/top_paradox_games.csv)

---

## 1. Project Charter and Consultation Revision Traceability

Across two consultation rounds ([Proposal Slides](file:///c:/Users/flexycode/Desktop/CCADMACL_GROUP9_FINAL_PROJECT/source/docs/White%20And%20Blue%20Modern%20Technology%20For%20Everyone%20Presentation.pdf) and [Consultation Notes](file:///c:/Users/flexycode/Desktop/CCADMACL_GROUP9_FINAL_PROJECT/source/asset/consultation/Advance%20Machine%20Learning%20Project.jpg)), the professor required terminology updates, explicit data cleaning, stronger Silhouette separation, and strict anti-bias governance:

| Item | Previous Draft | Final Revised Implementation |
|---|---|---|
| **Project Title** | *"Playtime and Review Sentiment Paradox Discovery in Steam Games using Machine Learning"* | **"Identifying the Playtime and Review Sentiment Paradox in Steam Games using Unsupervised Machine Learning"** *(revised `"Discovery"` to `"Identifying"`)* |
| **General Objective Verb** | *"To discover and analyze behavioral segments..."* | **"To identify and analyze behavioral segments where player playtime diverges from positive and negative review sentiment in Steam games using unsupervised machine learning techniques."** *(revised `"discover"` to `"identify"`)* |
| **Specific Objectives 3 and 4** | Separate objectives for modeling and evaluation | **Merged into Specific Objective 3 (Comparison):** build, train, and compare K-Means, Agglomerative Ward, DBSCAN, and GMM using Silhouette, Davies-Bouldin, Calinski-Harabasz, and PCA |
| **Data Cleaning** | Basic activity filtering without raw quality audit or CSV export | **Full 9-Stage Data Cleaning and Audit** (`9,415` incomplete rows dropped, `1,555` duplicates, `499` software utilities, `786` non-standalone entries, activity filters, IQR outlier diagnosis, exported `outputs/steam_games_cleaned.csv` with `0` nulls) |
| **Silhouette Separation** | Unreduced 7D space yielded weak `Silhouette = 0.1668` (`DBI = 1.65`) | **4D `StandardScaler` + `PCA-2D` (`79.98%` variance, `Demo_3` Parts 6 and 7)** raised K-Means Silhouette to **`0.3634` Train / `0.3533` Test** (`+135.2%` over 7D baseline `0.1545`) and lowered DBI to **`0.8608`** |
| **Anti-Bias Integrity** | Risk of inflated `96-100%` or `1.00` metrics | **6-Rule Anti-Bias Audit (All 6 PASS):** Bootstrap ARI = `0.9131`, Holdout Agreement = `89.17%`, Metadata CV = `42.06%` vs. `34.74%` baseline |
| **Documentation Style** | Included em-dashes in prose | **Zero em-dashes** in `README.md`, `IMPLEMENTATION_PLAN.md`, and notebook markdown/titles |

---

## 2. Phased Technical Implementation Roadmap

Aligned directly with `Demo_3_Feature_Engineerin.ipynb`, `Demo_4_Unsupervised_Learning.ipynb`, and `Demo_5_Clustering_Algorithms.ipynb`:

### Phase 1: Data Collection, Cleaning, and Quality Audit (Objective 1)
- Fetch official Hugging Face Parquet shards (`0000.parquet` and `0001.parquet`) of [`FronkonGames/steam-games-dataset`](https://huggingface.co/datasets/FronkonGames/steam-games-dataset) (`154,221` raw rows, `23` selected columns normalized to `snake_case`).
- Audit missing values, duplicate IDs/names, zero-value inflation, negative prices, unparseable dates, and non-standalone title patterns.
- Execute the 9-stage cleaning funnel (`154,221` -> `144,806` non-null -> `143,251` deduplicated -> `142,752` games only -> `141,966` standalone -> `105,553` valid owners -> `22,250` with `>=100` reviews -> `17,585` with `>=10m` avg and median playtime -> **`11,866` live active games with `peak_ccu >= 1`**).
- Run IQR outlier diagnostics on raw playtime, reviews, CCU, DLC count, and price; export clean snapshot to `outputs/steam_games_cleaned.csv` (`0` nulls).

### Phase 2: Exploratory Data Analysis and Consumer Loyalty Drivers (Objective 2)
- Compute descriptive statistics and skewness across engagement, review, concurrency, pricing, and ownership metrics.
- Aggregate engagement and loyalty metrics across the Top 12 Steam genres (identifying *Massively Multiplayer* as the leading genre paradox: `13.26 hrs` median playtime and `33.0` median CCU vs. `71.27%` mean sentiment).
- Inspect pairwise correlations across 11 candidate features (`|r| > 0.80` redundancies flagged).

### Phase 3: Feature Engineering, Standardization, and PCA Compression (`Demo_3`)
- Select 4 core behavioral dimensions (`sentiment_ratio`, `log_avg_playtime`, `log_total_reviews`, `log_peak_ccu`, max `|r| = 0.7412`).
- Perform a strict **80/20 Train/Test split** (`9,492` train / `2,374` test) **prior** to fitting `1st-99th` percentile winsorization, `StandardScaler`, and `PCA(n_components=2)` (`79.98%` variance retained: `PC1 = 55.53%`, `PC2 = 24.45%`).
- Run an ablation benchmark comparing unreduced 7D `StandardScaler` (`Sil = 0.1545`, `DBI = 1.6978`) against the 4D `PCA-2D` pipeline (`Sil = 0.3634`, `DBI = 0.8608`).

### Phase 4: Multi-Algorithm Clustering and Comparison (`Demo_4` and `Demo_5`, Objective 3)
- **K-Means (`k = 2` to `8`, `n_init = 30`):** Evaluate Elbow Inertia, Silhouette, DBI, CHI, and minimum cluster share; select **`k = 5`** (`Sil = 0.3634` Train / `0.3533` Test, `DBI = 0.8608`, `min = 11.57%`).
- **Agglomerative Hierarchical Clustering (Ward Linkage):** Truncated dendrogram (`n = 1,500`) and shared `4,000`-game benchmark (`Sil = 0.3499`, `DBI = 0.9679`).
- **DBSCAN (`min_samples = 20`):** `k`-distance sweep selecting `eps = 0.3184` (`2` clusters, `5.75%` noise, non-noise `Sil = 0.4347`, `CHI = 106.65`).
- **Gaussian Mixture Model (Full Covariance, `k = 2` to `8`):** Evaluate BIC, AIC, and internal metrics (`k = 5` `Sil = 0.2744` Full Train, `DBI = 1.1443`).

### Phase 5: Behavioral Archetype Profiling, Genre Lift, and Paradox Identification
- Profile all 5 K-Means clusters across playtime, sentiment, CCU, reviews, negative reviews, DLCs, price, free-to-play %, and top genres.
- Compute Genre-to-Archetype Lift (`Free To Play` reaches `2.13x` lift in *High-Playtime / Polarized-Sentiment Paradox*).
- Compute post-hoc `paradox_score = z(log_avg_playtime) - z(sentiment_ratio)` and export the top 15 paradox titles to `outputs/top_paradox_games.csv`.

### Phase 6: Anti-Bias, Stability, and Generalization Audit
- Validate all 6 quantitative integrity checks: Balanced cluster sizes (`11.57%`), Realistic strong Silhouette (`0.3634`), Train/Test Silhouette gap (`0.0101`), Bootstrap ARI (`0.9131 +/- 0.0483`), Out-of-sample Holdout Agreement (`89.17%`), and Leak-free 31-feature Disjoint Metadata CV (`42.06%` vs. `34.74%` baseline).

---

## 3. Anti-Bias and Metric Integrity Governance Rules

| Rule | Purpose | Observed Verification |
|---|---|---|
| **1. Zero Preprocessing Leakage** | Prevents test distribution stats from leaking into training | 80/20 split precedes winsorization, `StandardScaler`, and `PCA` |
| **2. Strong Non-Artifact Silhouette** | Avoids degenerate tiny outlier blobs yielding `>=0.95` | `Sil = 0.3634` Train / `0.3533` Test, `min cluster = 11.57%` (**PASS**) |
| **3. Honest Stability Band (`< 0.98` / `< 96%`)** | Confirms stability is genuine rather than trivial `1.00` rules | Bootstrap `ARI = 0.9131`, Holdout Agreement = `89.17%` (**PASS**) |
| **4. Non-Circular External Validation** | Forbids classifying cluster IDs from clustering inputs | 31 disjoint metadata features: `42.06%` CV vs. `34.74%` base (**PASS**) |
| **5. Domain-Only Cleaning** | Prevents cherry-picking thresholds for higher metrics | 9 neutral quality/activity rules documented in full (**PASS**) |
| **6. Full Disclosure** | Reports all algorithms, noise %, and ablation baseline | Unreduced 7D baseline (`0.1545`), GMM (`0.2679`), and DBSCAN (`5.75%` noise) reported honestly (**PASS**) |

---

## 4. Group 9 Role and Responsibility Matrix

| Member | Role | Core Responsibilities |
|---|---|---|
| **Lasay, Francis Adrian M.** | Group Leader and Pipeline Lead | Project coordination, Hugging Face Parquet ingestion, leak-free pipeline, and repository documentation |
| **Dela Rosa, Mackie Dean L.** | Data Cleaning and EDA Lead | 9-stage cleaning audit, `steam_games_cleaned.csv`, IQR outlier check, and genre loyalty analysis |
| **Galvez, Clifford Ais S.** | Unsupervised Modeling Lead | K-Means sweep, Ward dendrogram, DBSCAN `k`-distance tuning, GMM comparison, and ablation check |
| **Masirag, Gabrielle Joshua R.** | Validation and Anti-Bias Lead | Bootstrap ARI/NMI stability, unseen holdout transfer check, and disjoint-metadata 5-fold CV |
| **Talosig, Jay Arre P.** | Visualization and Manuscript Lead | Figures `01` to `10`, archetype profiling, paradox quadrant mapping, and final manuscript assembly |

---

## 5. Risk Register and Mitigation

| Risk | Likelihood | Impact | Mitigation Implemented |
|---|---|---|---|
| **Incomplete or non-game Steam entries corrupting clusters** | High | High | Dropped `9,415` missing-meta rows, `1,555` duplicates, `499` utilities, and `786` non-standalone listings |
| **Euclidean dilution from sparse zero-inflated features** | High | High | Ablation benchmarked 7D (`Sil = 0.1545`) vs. 4D `StandardScaler` + `PCA-2D` (`Sil = 0.3634`, `+135.2%`) |
| **Extreme live-service outliers distorting centroids** | High | Medium | Train-only `1st-99th` percentile winsorization applied before `StandardScaler` |
| **Inflated `96-100%` or `1.00` bias rejected during defense** | High | Critical | All 6 anti-bias checks PASS (`Sil = 0.3634`, `ARI = 0.9131`, Holdout = `89.17%`, Metadata CV = `42.06%`) |
