<div align="center">

# 🏧 ATM Cash Optimization

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB.svg?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Machine%20Learning-XGBoost-blue?style=for-the-badge&logo=scikit-learn" alt="Machine Learning" />
  <img src="https://img.shields.io/badge/Optimization-Linear%20Programming-success?style=for-the-badge" alt="Optimization" />
  <img src="https://img.shields.io/badge/License-MIT-purple?style=for-the-badge" alt="License" />
</p>

### *An ML pipeline that cuts ATM cash demand forecasting error by 49% using geographic clustering, XGBoost, and Linear Programming optimization.*

[**Explore the Docs**](#-architecture) · [**Report Bug**](#-key-learnings) · [**Request Feature**](#-pipeline-steps)

</div>

<br />

## 🎯 Key Results

By shifting from individual ATM predictions to cluster-level forecasting, we achieved significant improvements in accuracy with zero changes to the underlying model!

| Metric | Individual ATM | Cluster-Level | Improvement |
| :--- | :---: | :---: | :---: |
| **MAPE (Error)** | `44.16%` | `22.35%` | 📉 **49% Reduction** |
| **Best Model** | XGBoost | XGBoost | — |
| **R² Score** | `0.686` | `0.436` | — |

---

## 💡 Core Insight

Individual ATM demand data is notoriously noisy. Attempting to forecast cash needs for a single machine typically yields an error rate of ~44%. 

**The Solution:** By clustering geographically proximate ATMs using K-Nearest Neighbors and grouping their demand, the noise naturally averages out. Using the **exact same XGBoost model**, the MAPE drops to 22.4% — a massive **49% improvement**.

---

## 🏗️ Architecture

```mermaid
graph LR
    A[Data Simulation<br/>152 ATMs] --> B[KNN Clustering<br/>24 Clusters]
    B --> C[Feature Engineering<br/>115 Features]
    C --> D[ML Forecasting<br/>4 Models]
    D --> E[LP Optimization<br/>7-Day Intervals]
    E --> F[Evaluation & Reports]
    
    style A fill:#ECECFC,stroke:#9381FF,stroke-width:2px,color:#000
    style B fill:#ECECFC,stroke:#9381FF,stroke-width:2px,color:#000
    style C fill:#D4E4BC,stroke:#96A13A,stroke-width:2px,color:#000
    style D fill:#FFF3B0,stroke:#E2C842,stroke-width:2px,color:#000
    style E fill:#FBC4AB,stroke:#F08080,stroke-width:2px,color:#000
    style F fill:#F8AD9D,stroke:#F4978E,stroke-width:2px,color:#000
```

---

## 📁 Project Structure

```text
ATM-Cash-Optimization/
├── main.py                          # 🚀 Entry point — runs full pipeline
├── src/
│   ├── __init__.py
│   ├── data_simulation.py           # 🎲 Synthetic ATM txn generator
│   ├── clustering.py                # 🗺️ KNN geographic clustering
│   ├── feature_engineering.py       # 📊 Lags, rolling stats, calendar
│   ├── forecasting.py               # 🤖 Ridge, RF, XGBoost, LSTM
│   ├── optimization.py              # 📈 Linear Programming replenishment
│   └── evaluation.py                # 📉 Metrics, plots & reports
├── data/                            # 📂 Generated data (auto-created)
├── outputs/                         # 📊 Results & figures (auto-created)
├── requirements.txt                 # 📦 Dependencies
└── README.md                        # 📘 You are here
```

---

## 🚀 Quick Start

### 1️⃣ Clone & Install

```bash
git clone https://github.com/YOUR_USERNAME/ATM-Cash-Optimization.git
cd ATM-Cash-Optimization

# Create and activate virtual environment
python -m venv .venv

# On Windows:
.venv\Scripts\activate
# On Linux/Mac:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2️⃣ Run the Pipeline

```bash
python main.py
```

> **Note:** The pipeline runs all 6 steps sequentially and takes approximately ~5 minutes. Outputs are saved immediately to the `outputs/` directory.

<br />

## 📊 Pipeline Steps in Detail

<details>
<summary><b>Step 1: Data Simulation</b></summary>
<br/>

- Generates synthetic daily transactions for **152 ATMs** across **20 Istanbul districts**.
- Date range: Jan 2020 – Jun 2022 (2.5 years, **138,624 records**).
- Simulates seasonal patterns, district-level demand profiles, and realistic noise.
</details>

<details>
<summary><b>Step 2: Geographic Clustering</b></summary>
<br/>

- Uses **K-Nearest Neighbors** to group proximate ATMs based on geographic location and demand profiles.
- Successfully limits to **24 clusters** (avg 6.3 ATMs per cluster).
- Evaluates cohesiveness via silhouette scoring.
</details>

<details>
<summary><b>Step 3: Feature Engineering</b></summary>
<br/>

- **Individual Level**: Extracts 77 features (lags of 1-7 days, rolling aggregates 7/14/30 days, day-of-week/month/district encodings).
- **Cluster Level**: Compiles 38 features utilizing weekly aggregations to seamlessly capture pay cycles and weekend spikes.
</details>

<details>
<summary><b>Step 4: Multi-Model Forecasting</b></summary>
<br/>

Evaluates 4 architectures on both individual and cluster-bound data:

| Model | Individual MAPE | Cluster MAPE | Cluster R² |
|-------|----------------|-------------|------------|
| Linear Regression | `44.30%` | `22.41%` | `0.169` |
| Random Forest | `44.47%` | `23.27%` | `0.358` |
| **XGBoost** | `44.16%` | **`22.35%`** | **`0.436`** |
| LSTM | — | `27.29%` | `0.297` |

</details>

<details>
<summary><b>Step 5: Replenishment Optimization</b></summary>
<br/>

- Connects predictions to a **Linear Programming (PuLP) model**.
- Minimizes aggregate costs (transport dispatch, idle capital opportunity cost, stockout penalties).
- Respects constraints: `ATM balance ≥ safety buffer`, vehicle capacities.
- **Result:** Establishes a 7-day interval for 22 clusters, and a 6-day cycle for the 2 highest-demand regions.
</details>

<details>
<summary><b>Step 6: Evaluation & Reporting</b></summary>
<br/>

- Compiles stunning plots and holistic reports.
- Automatically pushes results out to `outputs/figures/` and `outputs/reports/`.
</details>

---

## 🛠️ Tech Stack & Ecosystem

<p>
  <img src="https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white" />
  <img src="https://img.shields.io/badge/XGBoost-%23150458.svg?style=for-the-badge&logo=xgboost&logoColor=white" />
  <img src="https://img.shields.io/badge/TensorFlow-%23FF6F00.svg?style=for-the-badge&logo=TensorFlow&logoColor=white" />
  <img src="https://img.shields.io/badge/pandas-%23150458.svg?style=for-the-badge&logo=pandas&logoColor=white" />
  <img src="https://img.shields.io/badge/numpy-%23013243.svg?style=for-the-badge&logo=numpy&logoColor=white" />
  <img src="https://img.shields.io/badge/Matplotlib-%23ffffff.svg?style=for-the-badge&logo=Matplotlib&logoColor=black" />
</p>

* Plus **PuLP** for heavy-lifting linear programming optimization!

---

## 📈 Output Visualizations Example

Outputs are generated in the `outputs/figures/` directory. Expect clean, professional matplotlib plots for:

* **Geographic Topologies:** Understand what physical zones clusters belong to.
* **Cost Optimizations:** Visualize Baseline Cost vs. Post-LP Optimized cost.
* **Forecast Realities:** Direct Actual vs. Predicted scatter correlations.
* **Feature Importance:** Peek into the XGBoost and RF neural-trees.

---

## 🧠 Key Learnings

1. **Aggregate Before You Model:** Granular is not always better. Eliminating individual-level variance by grouping slashed error rates practically in half.
2. **XGBoost > LSTM:** For tabular time-series of this scale, tree-based models handled feature interactions much more cleanly than sequence models.
3. **Noise is the Enemy:** Masked signals in individual ATM logs are completely rectified at the cluster viewpoint.
4. **Operations Research & ML Combine Beautifully:** Providing predictive estimates *into* linear programming formulations optimizes physical supply chains to near perfection.

---

<div align="center">

**[⬆ Back to Top](#-atm-cash-optimization)**

*If this repository helped or inspired you, don't forget to star it! ⭐*

</div>
