# Retail Demand Forecasting

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://retail-demand-forecasting-huqqkuhmunykt78wquzyrr.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Forecasting-009688)
![Streamlit](https://img.shields.io/badge/Streamlit-Deployed-FF4B4B?logo=streamlit&logoColor=white)
![Research](https://img.shields.io/badge/Research-Retail%20Analytics-6C63FF)

A retail demand forecasting project combining machine learning, time-series analysis, probabilistic forecasting and rigorous experimental validation.

Developed during a Data Mining internship at **Miningful Analytics**, the project investigates how reliably future retail demand can be predicted across different product categories, forecasting horizons and operational lead times.

---

## 🚀 Interactive Web Application

The project includes an interactive Streamlit application called **Demand Intelligence**, designed to explore experimental results and generate demand forecasts.

### [Launch the Live Application →](https://retail-demand-forecasting-huqqkuhmunykt78wquzyrr.streamlit.app/)

The application provides the following functionalities:

- **Overview** — Explore key performance indicators and research findings.
- **Data Explorer** — Analyze historical sales patterns, seasonality and demand variability.
- **Forecast Lab** — Experiment with different forecast windows and lead times.
- **Model Benchmark** — Compare forecasting algorithms and their predictive performance.
- **Validation** — Investigate data leakage and evaluation reliability.
- **Uncertainty** — Explore probabilistic forecasts and prediction intervals.
- **Live Forecasting** — Upload historical daily sales data, evaluate models and generate future demand forecasts.
- **Export** — Download forecasting results for further analysis.

### Custom dataset support

Users can upload their own cleaned daily retail sales datasets in CSV format.

The required structure is:

| Date | Category | Quantity |
|------|----------|----------|
| 2025-01-01 | Electronics | 120 |
| 2025-01-02 | Electronics | 135 |
| 2025-01-03 | Electronics | 98 |
| 2025-01-04 | Electronics | 142 |

The uploaded dataset must contain:

- A valid `Date` column.
- A `Category` column identifying each demand series.
- A non-negative numeric `Quantity` column.
- One observation per category per day.
- A complete daily calendar for each category.
- Sufficient historical observations for training and validation.

The example above illustrates the expected format. A longer history is required to generate forecasts.

The live forecasting module trains models on the uploaded data, evaluates their performance using chronological validation and generates cumulative demand predictions.

Archived experimental results remain available independently of uploaded datasets.

---

## 📌 Project Overview

The main objective is to forecast the total number of units sold per product category over the next **X days**, computed **Y days in advance**.

The project uses the UCI Online Retail dataset.

| Characteristic | Description |
|----------------|-------------|
| Dataset | UCI Online Retail |
| Product categories | 54 |
| Historical period | December 2010 – December 2011 |
| Historical observations | 374 days |
| Temporal granularity | Daily |
| Forecasting target | Cumulative future demand |
| Reference forecast window | 7 days |
| Reference lead time | 7 days |
| Reference feature set | 30 features |
| Primary evaluation metric | WAPE |

The project began as a modelling exercise and evolved into an investigation of **evaluation reliability, horizon choice, forecast errors, feature selection and predictive uncertainty**.

---

## 🎯 Research Questions

The project investigates the following questions:

1. How accurately can retail demand be predicted using historical sales data?
2. Can machine learning models consistently outperform simple forecasting baselines?
3. How reliable is validation-based model selection?
4. How does the splitting strategy influence estimated forecasting performance?
5. How do forecast windows and operational lead times affect prediction accuracy?
6. Can feature selection improve model stability?
7. Can foundation models improve forecasting performance without task-specific tuning?
8. How reliable are probabilistic demand forecasts?
9. How can temporal data leakage be detected and prevented?

---

## 🧠 Forecasting Methodology

### Forecasting target

For a reference date $t$, the forecasting target is defined as:

$$
D_t^{(X,Y)} = \sum_{i=Y}^{Y+X-1} Q_{t+i}
$$

Where:

- $Q_t$ represents the quantity sold on day $t$.
- $X$ represents the forecasting window.
- $Y$ represents the operational lead time.

For example, with **X = 7** and **Y = 7**, the objective is to predict the total quantity sold from day $t+7$ through day $t+13$.

This formulation supports operational decisions involving inventory management, replenishment planning and procurement.

### Forecasting pipeline

```mermaid
flowchart TD
    A[Raw Retail Transactions] --> B[Data Cleaning]
    B --> C[Cancellation Matching]
    C --> D[Daily Sales Aggregation]
    D --> E[Feature Engineering]
    E --> F[Temporal Data Splitting]
    F --> G[Model Training]
    G --> H[Validation and Model Selection]
    H --> I[Out-of-Sample Evaluation]
    I --> J[Error Analysis]
    I --> K[Probabilistic Forecasting]
    I --> L[Interactive Dashboard]
```

---

## 📊 Models and Approaches

The project investigates several forecasting approaches across the main and exploratory experiments.

| Model | Family | Purpose |
|-------|--------|---------|
| 7-Day Rolling Sum | Baseline | Historical demand reference |
| Linear Regression | Statistical learning | Linear relationships |
| Random Forest | Ensemble learning | Nonlinear relationships |
| XGBoost | Gradient boosting | Nonlinear feature interactions |
| LightGBM | Gradient boosting | Extended model comparison |
| TabFM | Tabular foundation model | Zero-shot prediction |
| Quantile regression | Probabilistic forecasting | Conditional demand quantiles |
| Conformal calibration | Uncertainty quantification | Prediction interval adjustment |

The final 54-category benchmark focuses on the baseline, Linear Regression, Random Forest and XGBoost.

Additional approaches are investigated through dedicated experiments.

---

## 🔧 Feature Engineering

The forecasting pipeline constructs features using information available at prediction time.

The reference configuration includes 30 features covering several dimensions of historical demand.

- Lagged demand observations.
- Rolling sums and averages.
- Historical demand variability.
- Short-term and long-term demand patterns.
- Calendar information.
- Day-of-week effects.
- Holiday indicators.
- Demand dynamics.

Historical rolling statistics are shifted to prevent future information from entering the input features.

Feature selection experiments additionally investigate mutual information-based ranking using training data only.

---

## 📈 Evaluation Metrics

The project uses complementary evaluation metrics to assess forecasting accuracy and reliability.

### Weighted Absolute Percentage Error — WAPE

$$
WAPE = \frac{\sum_{i=1}^{n}|y_i-\hat{y}_i|}{\sum_{i=1}^{n}|y_i|}\times 100
$$

WAPE measures total absolute forecasting error relative to total actual demand.

### Mean Absolute Error — MAE

$$
MAE = \frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|
$$

### Root Mean Squared Error — RMSE

$$
RMSE = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
$$

### Coefficient of Determination — R²

$$
R^2 = 1-\frac{\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}{\sum_{i=1}^{n}(y_i-\bar{y})^2}
$$

Additional evaluation criteria include:

- Forecast bias.
- Validation and test performance differences.
- Model selection reliability.
- Performance variability across repeated splits.
- Prediction interval coverage.
- Prediction interval width.
- Computational cost.
- Target-window overlap.

---

## 🏆 Final Results

The final evaluation uses a **purged chronological split**.

Models are trained on historical observations and evaluated on future observations. Boundary rows are removed to prevent overlapping target windows across data partitions.

The measured target-window overlap is **0%**.

The final experiment covers 54 categories and four forecasting approaches, with model selection performed using validation WAPE.

### Standard vs Purged Chronological Evaluation

Both experiments use the same models, the same features and the same forecasting configuration.

**X = 7 days, Y = 7 days**

| Metric | Standard Random Split | Purged Chronological Split |
|--------|----------------------:|---------------------------:|
| Target-window overlap | 100% | **0%** |
| Median test WAPE — selected model | 20.3% | **35.4%** |
| Median test WAPE — baseline | 49.7% | 35.8% |
| Categories with positive test R² | 53 / 54 | 2 / 54 |
| Selected model better than baseline | 54 | 17 |
| Selected model equal to baseline | 0 | 15 |
| Selected model worse than baseline | 0 | 22 |

The test observations differ between the two splitting strategies.

The random split distributes observations across the year, while the chronological split evaluates performance during the final period, approximately October–December.

Consequently, the comparison reflects both temporal overlap and differences in the evaluation periods.

### Forecast window and lead-time sensitivity

The final grid analysis investigates the following configurations:

- Forecast windows $X \in \{7,14,28\}$
- Lead times $Y \in \{1,7,14\}$

Across the 54 categories, median test WAPE ranges approximately between **32% and 40%**.

Depending on the configuration, the selected model:

- Outperforms the baseline in 13 to 19 categories.
- Underperforms the baseline in 19 to 26 categories.

Detailed results are available in [`results/xy_grid_summary.csv`](results/xy_grid_summary.csv).

Different forecast windows define different forecasting tasks. WAPE values across different window lengths must therefore be interpreted carefully.

### Main conclusion

Retail demand can be predicted with a typical category-level error of approximately **35% WAPE** under the reference chronological evaluation.

With approximately one year of historical observations, machine learning models do not consistently outperform the simple historical-demand baseline.

Regular, high-volume categories tend to produce more reliable forecasts.

Examples include:

- Cake Cases & Baking Accessories
- Tealight Holders & Sets
- Furniture
- Bags

Smaller and irregular categories remain more challenging.

Examples include:

- Jewellery
- Easter products
- Doormats

---

## 🔬 Main Research Findings

> [!IMPORTANT]
> The following findings originate from exploratory experiments involving block-shuffled and demand-stratified splits with overlapping target windows. These results can be optimistic. The purged chronological results above should be used as the primary reference for prospective forecasting performance.

### 1. Model selection reliability

Selecting the model with the lowest validation WAPE identified the model with the lowest test WAPE in only **13 of 54 categories (24%)**.

For comparison, uniform random selection among four models has a selection probability of 25%.

This descriptive comparison does not establish that validation-based model selection performs at chance level in general.

### 2. Fixed model vs category-specific selection

A fixed Random Forest performed better than validation-based model selection in the reference exploratory experiment.

| Strategy | Mean Test WAPE |
|----------|---------------:|
| Per-category model selection | 41.9% |
| Fixed Random Forest | **37.7%** |

The fixed Random Forest also produced 10 instances where its WAPE exceeded the lowest observed test WAPE by more than 10 percentage points, compared with 17 instances for validation-based selection.

These findings describe the evaluated data and splitting configurations.

### 3. WAPE sensitivity

Across 30 repeated splits, the following correlations were observed.

| Metric | Correlation with actual demand denominator |
|--------|------------------------------------------:|
| WAPE | −0.587 |
| MAE | +0.863 |

Changes in the amount and timing of demand included in an evaluation set can materially affect WAPE rankings.

WAPE should therefore be interpreted alongside MAE and actual demand volume, particularly when comparing forecasting experiments.

### 4. Splitting strategy and stability

Demand-stratified splitting reduced measured performance variability by ordering 14-day blocks according to their mean demand before assigning them to training, validation and test partitions.

| Category | Initial WAPE standard deviation | Stratified WAPE standard deviation |
|----------|--------------------------------:|-----------------------------------:|
| Christmas Decorations | 42.8 | 8.8 |
| Jewellery – Earrings | 53.5 | 4.6 |

However, overlapping forecasting targets remain a source of temporal leakage.

Reduced variability alone does not guarantee reliable prospective evaluation.

### 5. Data quality and cancellation matching

An extreme test R² value of **−2211** revealed an important data-cleaning issue.

Two unusually large transactions were identified:

- 74,215 units.
- 80,995 units.

Both transactions had been cancelled within 30 minutes.

The original preprocessing pipeline removed cancellation rows while retaining the associated purchases, artificially inflating historical demand.

Matching cancellations to their originating transactions substantially improved the measured performance of the affected category.

| Preprocessing strategy | Test WAPE |
|------------------------|----------:|
| Before cancellation matching | 440.5% |
| After cancellation matching | **15.6%** |

This experiment highlights the importance of transaction-level auditing before forecasting.

---

## 🤖 Foundation Model Experiment — TabFM

The project includes an exploratory evaluation of a pretrained tabular foundation model for retail demand forecasting.

Google's TabFM was evaluated without task-specific tuning across five representative product categories.

### Predictive performance

TabFM achieved lower forecasting error in **15 out of 20 paired comparisons**.

### Computational performance

| Model | Hardware | Fit-and-predict time |
|-------|----------|---------------------:|
| Random Forest | Intel i5-1135G7 CPU | 1.26 s |
| TabFM | Intel i5-1135G7 CPU | 536.7 s |
| TabFM | Tesla T4 GPU | 10.5 s |

In the measured environment:

- TabFM was approximately **426× slower** than Random Forest on the local CPU.
- GPU execution was approximately **51× faster** than the local TabFM CPU benchmark.
- Regression weights required approximately **6.6 GB**.

Runtime depends strongly on hardware and model configuration.

The pretrained weights are distributed under a non-commercial licence.

These findings motivate further investigation into the accuracy, scalability and computational efficiency of foundation models for retail forecasting.

---

## 📅 Forecasting Windows and Lead Times

A dedicated exploratory analysis investigated the joint influence of forecast windows and lead times across five representative categories.

| Parameter | Evaluated values |
|-----------|------------------|
| Forecast window X | 7, 14, 28 days |
| Lead time Y | 1, 7, 14 days |
| Repeated splits | 10 per configuration |
| Product categories | 5 |

Common reference dates were used within each category.

Increasing the lead time frequently increased forecasting error at a fixed window length, although the relationship depended on the category and forecast window.

For example:

- At X = 14, Jewellery – Earrings validation WAPE increased from **60.89%** at Y = 1 to **130.49%** at Y = 14.
- Cake Cases & Baking Accessories remained comparatively stable across lead times at X = 28, with validation WAPE ranging from **11.14% to 11.66%**.

Longer forecast windows often produced lower WAPE, partly because the cumulative demand denominator increases with the window length.

A lower WAPE at X = 28 does not independently establish better forecasting performance than at X = 7.

The operational decision should determine the forecasting window and lead time before model comparison.

---

## 🧩 Feature Selection Analysis

Feature selection experiments were conducted using mutual information ranking.

The analysis compared:

- All 30 reference features.
- The 15 highest-ranked features.
- The 10 highest-ranked features.

Feature ranking was performed using training data only within each of 10 repeated splits.

The forecasting configuration remained fixed at X = 7 and Y = 7.

### Mean validation WAPE

| Category | 30 Features | 10 Features |
|----------|------------:|------------:|
| Jewellery – Earrings | 75.23% | 73.61% |
| Christmas Decorations | 33.82% | 33.36% |

### Validation WAPE standard deviation

| Category | 30 Features | 10 Features |
|----------|------------:|------------:|
| Jewellery – Earrings | 6.60 | 11.81 |
| Christmas Decorations | 10.18 | 12.93 |

Reducing the number of features slightly improved average validation accuracy in these experiments.

However, forecasting variability increased across repeated splits.

The original 30-feature configuration remains the reference setup.

---

## 📉 Error Analysis

Detailed error analysis of Jewellery – Earrings revealed systematic underprediction during abrupt increases in future demand.

Additional features were introduced to capture differences between short-term and long-term demand regimes.

Although these features improved performance on one test split, the improvement was inconsistent across 30 paired splits.

An exploratory experiment also investigated whether future demand jumps could be detected using information available at prediction time.

The results remained unstable because the observed jump rows represented only a small number of distinct demand episodes, with overlapping target windows increasing their apparent frequency.

These observations highlight the challenges associated with:

- Abrupt demand changes.
- Irregular purchasing behaviour.
- Limited historical information.
- Rare events.
- Unobserved external demand drivers.

---

## 📐 Probabilistic Forecasting and Uncertainty

The project extends point forecasting through probabilistic demand estimation.

The objective is to estimate conditional quantiles of future cumulative demand.

### Quantile forecasting

Three quantiles are considered:

| Quantile | Interpretation |
|----------|----------------|
| Q10 | Lower demand estimate |
| Q50 | Median demand estimate |
| Q90 | Upper demand estimate |

The interval between Q10 and Q90 defines a nominal **80% prediction interval**.

Quantile estimation uses the pinball loss function:

$$
L_{\alpha}(y,\hat{y}) =
\begin{cases}
\alpha(y-\hat{y}), & y \geq \hat{y} \\
(1-\alpha)(\hat{y}-y), & y < \hat{y}
\end{cases}
$$

### Conformal calibration

Validation-based conformal calibration was investigated to improve empirical prediction interval coverage.

For Jewellery – Earrings, using X = 7 and Y = 7:

| Indicator | Coverage |
|-----------|---------:|
| Nominal coverage | 80.00% |
| Raw empirical coverage | 26.19% |
| Calibrated empirical coverage | 52.38% |

Calibration improved empirical coverage but remained below the nominal target.

None of the seven high-demand test observations fell inside the calibrated prediction intervals.

Across the five evaluated categories, calibration increased empirical coverage, although results varied substantially.

Some categories achieved high coverage through relatively wide prediction intervals, while abrupt demand spikes remained difficult to capture.

An effective uncertainty evaluation must consider both:

- Prediction interval coverage.
- Prediction interval width.

The conformal results remain exploratory because temporal dependence, overlapping targets and the evaluation protocol limit the applicability of standard exchangeability-based coverage guarantees.

---

## ⚙️ Installation and Reproducibility

### 1. Clone the repository

```bash
git clone https://github.com/wll-hayat04/retail-demand-forecasting.git
cd retail-demand-forecasting
```

### 2. Install dependencies

```bash
pip install -e . --no-deps
pip install -r requirements.txt
```

### 3. Prepare the dataset

Place the following files in `data/raw/`:

- `Online Retail.xlsx`
- `products_to_categories.json`

Generate the cleaned daily dataset:

```python
from src.data import build_daily_dataset

build_daily_dataset()
```

The generated dataset is saved in:

```text
data/processed/daily_category_sales_clean.csv
```

### 4. Run the forecasting pipeline

```python
import pandas as pd

from src import config
from src import pipeline as pipe

daily = pd.read_csv(
    config.DAILY_CLEAN,
    parse_dates=["Date"]
)

daily = daily[
    ~daily["Category"].isin(config.EXCLUDED_CATEGORIES)
]

res = pipe.run_pipeline(
    daily,
    "Tealight Holders & Sets",
    X=7,
    Y=7,
    split_strategy="purged_chronological"
)

print(res["results"])
```

The purged chronological strategy orders observations chronologically and removes boundary rows to prevent target-window overlap between partitions.

### 5. Run the main experiments

```bash
python run_split_comparison.py
```

Compare standard and purged chronological splitting strategies using the same models.

```bash
python run_purged_54.py --all
```

Evaluate the final forecasting configuration across all 54 categories.

```bash
python run_xy_grid.py
```

Investigate the forecasting configurations for:

- X ∈ {7, 14, 28}
- Y ∈ {1, 7, 14}

### 6. Evaluate model differences

```python
from src import validation as val

rep = val.repeated_evaluation(
    daily,
    "Tealight Holders & Sets",
    seeds=range(30),
    stratified=True,
)

val.summarise_repeats(rep)

val.is_difference_meaningful(
    rep,
    "Random Forest",
    "7-Day Rolling Sum Baseline",
)
```

The `is_difference_meaningful` function compares models evaluated on the same splits.

If the reported confidence interval for their difference includes zero, the experiment does not establish a clear difference at the specified confidence level.

This does not prove that both models have identical predictive performance.

The demand-stratified repeated evaluation remains exploratory.

---

## 🌐 Running the Streamlit Application Locally

The interactive application is maintained in the dedicated [`streamlit-v4`](https://github.com/wll-hayat04/retail-demand-forecasting/tree/streamlit-v4) branch.

To run it locally, clone the application branch into a separate directory.

```bash
git clone --branch streamlit-v4 https://github.com/wll-hayat04/retail-demand-forecasting.git retail-demand-app

cd retail-demand-app

pip install -r requirements.txt

streamlit run app.py
```

Alternatively, access the deployed version directly.

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://retail-demand-forecasting-huqqkuhmunykt78wquzyrr.streamlit.app/)

---

## 📁 Project Structure

The main research branch is organized as follows:

```text
retail-demand-forecasting/
│
├── src/
│   ├── config.py
│   ├── data.py
│   ├── features.py
│   ├── splits.py
│   ├── metrics.py
│   ├── models.py
│   ├── pipeline.py
│   └── validation.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_data_preparation.ipynb
│   ├── 02_modeling.ipynb
│   ├── 03_split_strategy.ipynb
│   ├── 05_new_models.ipynb
│   ├── 06_horizon_sensitivity.ipynb
│   ├── 07_dataset_II.ipynb
│   ├── 08_probabilistic_forecasting.ipynb
│   ├── pipeline.ipynb
│   └── tabfm.ipynb
│
├── scripts/
│   └── audit_cancellations.py
│
├── experiments/
│   └── legacy/
│
├── results/
│   └── README.md
│
├── docs/
├── tests/
│
├── run_purged_54.py
├── run_split_comparison.py
├── run_xy_grid.py
├── requirements.txt
└── README.md
```

### Source modules

| Module | Description |
|--------|-------------|
| `config.py` | Paths, holidays, features and default configuration |
| `data.py` | Data cleaning, cancellation matching and daily aggregation |
| `features.py` | Target construction, lags, rolling statistics and calendar features |
| `splits.py` | Data splitting strategies and overlap measurement |
| `metrics.py` | MAE, RMSE, WAPE, R² and forecast bias |
| `models.py` | Model registry and optional TabFM integration |
| `pipeline.py` | Forecasting pipeline, feature scores and horizon search |
| `validation.py` | Repeated evaluation and paired model comparisons |

The model registry in `src/models.py` allows new forecasting models to be added using a function and a decorator.

The project also includes 25 automated tests.

---

## 📚 Experimental Notebooks

| Notebook | Description |
|----------|-------------|
| `01_data_preparation.ipynb` | Data cleaning and daily sales aggregation |
| `02_modeling.ipynb` | Original exploratory modelling study |
| `03_split_strategy.ipynb` | Comparison of four splitting strategies |
| `05_new_models.ipynb` | LightGBM and extended model comparison |
| `06_horizon_sensitivity.ipynb` | Forecast window and lead-time sensitivity |
| `07_dataset_II.ipynb` | Secondary dataset experiments |
| `08_probabilistic_forecasting.ipynb` | Quantile forecasting and conformal calibration |
| `pipeline.ipynb` | Reusable forecasting pipeline demonstration |
| `tabfm.ipynb` | Zero-shot tabular foundation model evaluation |

---

## 📂 Results and Documentation

Detailed experimental results and methodological analyses are available in:

- [Final forecasting results — 54 categories](results/purged_chronological_54_models.csv)
- [Forecast window and lead-time analysis](results/xy_grid_summary.csv)
- [Results documentation](results/README.md)
- [Revised experimental analysis](docs/RESULTS_REVISED.md)
- [54-category and TabFM analysis](docs/RESULTS_54_AND_TABFM.md)

The `results/` directory distinguishes final chronological evaluation results from legacy exploratory experiments.

---

## ⚠️ Methodological Notes and Limitations

### Temporal leakage

Several data splitting strategies were investigated:

- Standard random splitting.
- Chronological splitting.
- Time-series splitting.
- Block-shuffled splitting.
- Demand-stratified splitting.
- Purged chronological splitting.

Consecutive forecasting targets share X − 1 days.

For X = 7, two consecutive observations share six future demand days.

Random splitting can therefore place highly overlapping forecasting targets in different partitions, resulting in optimistic performance estimates.

Block-shuffled splits can also retain overlapping target windows across partitions.

Demand-stratified splitting additionally uses observed target demand to construct the partitions, which limits its suitability for prospective validation.

The purged chronological strategy removes boundary observations until labels in an earlier partition are fully observable before the following partition begins.

The `split_overlap_report` function checks target-window overlap between partitions.

### Recommended evaluation strategy

The default configuration in `config.DEFAULT_SPLIT` is `random_standard`, corresponding to the original standard random split requested by the supervisor.

For prospective forecasting evaluation, explicitly use:

```python
split_strategy="purged_chronological"
```

Every result row includes:

- `split_label`
- `test_overlap_with_train_pct`

These indicators help identify the evaluation protocol and quantify temporal overlap.

For the final chronological results, refer to:

[`results/purged_chronological_54_models.csv`](results/purged_chronological_54_models.csv)

### Metrics and forecasting horizons

WAPE normalizes absolute forecasting error by actual demand.

Its denominator changes with the evaluation sample and forecasting window.

Model comparisons should therefore use:

- Identical forecasting targets.
- Identical forecast windows and lead times.
- Identical evaluation observations.
- Paired experimental splits.

MAE, WAPE and actual demand scale should be reported together.

### Limited historical data

Approximately one year of historical observations contains only one annual seasonal cycle and a limited number of distinct abrupt-demand episodes.

This restricts the ability of forecasting models to learn rare seasonal events.

Additional information available at prediction time could improve future investigations, including:

- Planned promotions.
- Product prices.
- Stock availability.
- Marketing campaigns.
- External demand indicators.

### Scope of conclusions

The detailed feature-selection, horizon-sensitivity, error-analysis and probabilistic forecasting experiments concern selected product categories.

Their conclusions should be interpreted within their experimental settings and should not automatically be generalized to all categories or independent future periods.

---

## 🔮 Future Research Directions

Potential extensions of the project include:

- Multi-dataset retail forecasting benchmarks.
- Automated preprocessing of heterogeneous retail datasets.
- Zero-shot time-series forecasting.
- Evaluation of Chronos, TimesFM and Moirai.
- General-purpose LLMs for numerical forecasting.
- Zero-shot and few-shot prompting strategies.
- Cross-dataset transfer learning.
- Cold-start forecasting for new products.
- Intermittent demand forecasting.
- Rolling-origin evaluation.
- Hierarchical forecasting.
- Explainable forecasting using SHAP.
- Improved probabilistic forecasting and uncertainty calibration.
- Forecast-driven inventory optimization.
- Safety stock and replenishment recommendations.
- Computational efficiency and inference cost analysis.

These extensions aim to investigate the relationship between forecasting accuracy, data availability, computational efficiency and operational decision-making.

They represent planned research directions.

---

## 🛠️ Technologies

| Area | Technologies |
|------|--------------|
| Programming | Python |
| Data manipulation | Pandas, NumPy |
| Machine learning | Scikit-learn, XGBoost, LightGBM |
| Foundation models | TabFM |
| Visualization | Matplotlib, Plotly |
| Interactive application | Streamlit |
| Experimentation | Jupyter Notebook |
| Version control | Git, GitHub |
| Deployment | Streamlit Community Cloud |

---

## 👩‍💻 Author

**Hayat Waldi**

Engineering Student — Mathematical Modelling and Scientific Computing (MIS)

École Mohammadia d'Ingénieurs (EMI)  
Mohammed V University, Rabat, Morocco

- GitHub — [wll-hayat04](https://github.com/wll-hayat04)
- Live Application — [Demand Intelligence](https://retail-demand-forecasting-huqqkuhmunykt78wquzyrr.streamlit.app/)

---

## Acknowledgements

This project was developed during a Data Mining internship at **Miningful Analytics**, Pisa, Italy, from June to August 2026.

**Internship Supervisor:** Nevio Dubbini

---

*Retail Demand Forecasting — Machine Learning, Time-Series Analysis and Uncertainty Quantification for Retail Decision Support.*