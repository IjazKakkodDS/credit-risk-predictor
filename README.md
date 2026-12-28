# Credit Risk Evaluation

**Quantitative Credit Risk · Probability Calibration · Machine Learning Validation**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.2.3-150458?style=flat-square&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-2.2.6-013243?style=flat-square&logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.10.1-11557C?style=flat-square)
![Tests](https://img.shields.io/badge/Tests-38%20passed-238636?style=flat-square)
[![CI](https://github.com/IjazKakkodDS/credit-risk-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/IjazKakkodDS/credit-risk-predictor/actions/workflows/ci.yml)
[![Licence](https://img.shields.io/badge/Licence-MIT-238636?style=flat-square)](LICENSE.txt)

A credit risk model can rank borrowers effectively while producing unreliable estimates of default probability.

The distinction matters whenever predicted probabilities influence lending decisions, expected loss calculations, portfolio analysis or the allocation of credit review resources.

I developed this credit risk evaluation system to investigate how feature availability, class imbalance, temporal partitioning and probability calibration affect the reliability of credit default estimates.

The reference experiment uses historical LendingClub loan observations. The workflow separates model fitting, probability calibration, threshold selection and final evaluation, with additional experiments measuring performance and computational requirements across increasing data volumes.

[Validation results](#model-validation) · [Probability calibration](#probability-calibration) · [Threshold analysis](#decision-threshold-analysis) · [Architecture](#system-architecture) · [Scale benchmarks](#performance-and-scalability) · [Quick start](#quick-start) · [Engineering evidence](#engineering-evidence)

---

## The problem

Consider two credit risk models that rank a portfolio of borrowers in approximately the same order.

The first assigns a borrower a default probability of 10%. The second assigns the same borrower a probability of 25%.

Both models may achieve similar ranking performance. Their implications for financial exposure, lending strategy and portfolio risk assessment can be substantially different.

A credit risk evaluation therefore needs to address several questions.

- Was every predictive feature available when the lending decision would have been made?
- Can the model distinguish between borrowers with different credit outcomes?
- Do predicted probabilities correspond to observed default frequencies?
- How does the decision threshold affect missed defaults and unnecessary investigations?
- Does model performance remain consistent across borrower segments and observation periods?
- How do execution time and memory consumption change as the dataset grows?

The system evaluates these questions through a reproducible statistical modelling and validation workflow.

## Engineering at a glance

| Capability | Implementation |
|---|---|
| Reference dataset | LendingClub accepted loans |
| Modelling objective | Binary credit default classification |
| Prediction context | Application-time credit risk assessment |
| Reference source sample | 100,000 observations |
| Eligible reference observations | 87,892 |
| Largest completed source sample | 1,000,000 observations |
| Eligible observations at maximum tested scale | 571,494 |
| Predictive inputs | 27 |
| Transformed features | 103 |
| Reference estimator | Logistic regression |
| Class imbalance treatment | Balanced class weights |
| Probability calibration | Platt sigmoid calibration |
| Validation design | Chronologically ordered training, calibration and test partitions |
| Decision threshold selection | Calibration-partition F1 optimisation |
| Segment analysis | Six segmentation dimensions |
| Largest synthetic inference batch | 500,000 observations |
| Recorded automated test results | 38 passed |

[Model card](docs/evidence/model_card.md) · [Validation evidence](reports/model_validation/README.md) · [Scale benchmark report](reports/scale_benchmark_report.md)

---

## Principal findings

The reference experiment produced three findings that influence how the model should be interpreted.

### Probability calibration materially improved probability accuracy

On 17,579 held-out test observations, Platt calibration reduced the Brier score from **0.2130 to 0.1470**, a relative reduction of approximately **31%**.

ROC-AUC remained unchanged at 0.7322.

The result demonstrates that improving the numerical quality of probability estimates can be achieved without changing the model's ranking of borrowers.

### Threshold selection changed the operational workload

At a calibrated probability threshold of 0.50, the model identified 625 of the 3,773 positive outcomes in the test partition.

At the calibration-selected threshold of 0.20, it identified 2,582.

The lower threshold captured an additional 1,957 positive outcomes while generating 4,512 additional false positives.

Whether that trade-off is economically justified depends on the cost of missed defaults, the consequences of unnecessary interventions and available review capacity.

### Performance varied across larger source samples

ROC-AUC declined from 0.7322 in the 100,000-row experiment to 0.6955 in the one-million-row experiment.

The larger experiments contain different combinations of eligible observations, issue periods and borrower characteristics.

The observed variation warrants further investigation into population composition, outcome maturity and temporal generalisation.

[Uncalibrated results](reports/model_validation/metrics.json) · [Calibrated results](reports/model_validation/calibrated_metrics.json) · [Scale benchmark results](reports/scale_benchmark_results.json)

---

## System architecture

The architecture separates data eligibility, feature preparation, statistical modelling, probability calibration and validation evidence generation.

A dedicated benchmark workflow measures the computational characteristics of training and batch inference independently of model evaluation.

### System context

![Credit risk evaluation architecture showing the LendingClub data source, feature availability controls, model development, probability calibration, threshold analysis and validation evidence.](docs/architecture/01_system_context.svg)

[Open the full-size architecture diagram](docs/architecture/01_system_context.svg)

### Component responsibilities

| Component | Engineering responsibility |
|---|---|
| Data ingestion | Read deterministic source samples from the local loan dataset |
| Outcome eligibility | Retain observations with eligible resolved loan outcomes |
| Feature selection | Restrict predictors according to the intended prediction moment |
| Temporal partitioning | Order observations by issue date and allocate distinct evaluation partitions |
| Preprocessing | Fit numerical and categorical transformations using training observations |
| Model fitting | Estimate credit risk scores using balanced logistic regression |
| Probability calibration | Fit a sigmoid transformation using the calibration partition |
| Threshold analysis | Compare candidate classification thresholds using calibration observations |
| Final evaluation | Measure ranking, probability accuracy and classification performance |
| Segment analysis | Investigate performance across borrower and loan characteristics |
| Scale benchmarking | Measure execution time, memory consumption and predictive performance |
| Provenance | Record execution parameters, environment information and artefact fingerprints |

<details>
<summary><strong>View the model validation lifecycle</strong></summary>

![Model validation lifecycle covering data ingestion, outcome filtering, feature preparation, model fitting, probability calibration, threshold selection and held-out test evaluation.](docs/architecture/02_validation_lifecycle.svg)

[Open the full-size diagram](docs/architecture/02_validation_lifecycle.svg)

</details>

<details>
<summary><strong>View the temporal partitioning design</strong></summary>

![Temporal partitioning design showing chronologically ordered observations allocated to training, calibration and test partitions.](docs/architecture/03_temporal_split_design.svg)

[Open the full-size diagram](docs/architecture/03_temporal_split_design.svg)

</details>

<details>
<summary><strong>View probability calibration and threshold selection</strong></summary>

![Probability calibration and threshold selection workflow showing the fitted base estimator, calibration observations, analytical threshold selection and final test evaluation.](docs/architecture/04_calibration_threshold_flow.svg)

[Open the full-size diagram](docs/architecture/04_calibration_threshold_flow.svg)

</details>

<details>
<summary><strong>View the scale benchmarking architecture</strong></summary>

![Scale benchmarking architecture showing the 100,000, 500,000 and 1,000,000 source-row experiments and their associated runtime, memory and model performance records.](docs/architecture/05_scale_benchmark_flow.svg)

[Open the full-size diagram](docs/architecture/05_scale_benchmark_flow.svg)

</details>

<details>
<summary><strong>View artefact management and experiment provenance</strong></summary>

![Experiment provenance architecture showing model artefacts, preprocessing transformations, evaluation reports, environment metadata and integrity checks.](docs/architecture/06_artifact_provenance_flow.svg)

[Open the full-size diagram](docs/architecture/06_artifact_provenance_flow.svg)

</details>

[Training implementation](scripts/train_credit_risk_model.py) · [Scale benchmarking](scripts/run_scale_benchmarks.py) · [Batch inference](scripts/benchmark_inference.py)

---

## Credit risk modelling

### Modelling objective

The modelling objective is to estimate the probability of an adverse credit outcome given the information available at the intended prediction time.

For an observation with characteristics $X=x$, the estimated probability can be expressed as:

$$
\hat{p}(x) \approx P(Y=1 \mid X=x)
$$

The positive class represents an eligible adverse loan outcome, while the negative class represents a fully repaid loan.

| Recorded loan status | Target value | Interpretation |
|---|---:|---|
| `Fully Paid` | 0 | Loan repaid |
| `Charged Off` | 1 | Adverse credit outcome |
| `Default` | 1 | Adverse credit outcome |

Other loan statuses are excluded from the reference classification experiment.

The resulting probability estimates describe the observed outcome definition within the eligible historical population.

A formally defined probability-of-default model would additionally require a specified performance horizon, observation window and outcome policy.

### Reference population

The reference dataset contains historical LendingClub accepted-loan observations.

The modelling workflow reads a deterministic prefix of the source file and applies the outcome eligibility criteria.

| Population measure | Observations |
|---|---:|
| Requested source rows | 100,000 |
| Eligible resolved outcomes | 87,892 |
| Excluded observations | 12,108 |
| Positive-class proportion | 20.03% |

Using accepted loans introduces an important population boundary. Repayment outcomes are observed for originated loans, while rejected applications are absent from the modelling population.

Generalising the resulting model to an unrestricted applicant population would require additional evidence addressing selection effects and differences in borrower composition.

[Data scale context](docs/evidence/data_scale_context.md) · [Reference training record](reports/model_validation/training_run.json)

### Financial interpretation

Default probability is one component of credit loss estimation.

A simplified expected loss relationship is:

$$
EL = PD \times LGD \times EAD
$$

Where:

- $PD$ represents probability of default.
- $LGD$ represents loss given default.
- $EAD$ represents exposure at default.

For a portfolio of otherwise identical exposures, systematic overestimation or underestimation of default probabilities would affect the resulting expected loss calculation.

This relationship motivates the emphasis on probability calibration throughout the validation workflow.

The current implementation evaluates the credit outcome probability component. Loss severity, exposure modelling and portfolio-level expected loss estimation remain separate modelling tasks.

---

## Feature availability and leakage prevention

A model can achieve strong retrospective performance by using information that would have been unavailable when a lending decision was made.

The feature availability policy defines the intended prediction moment as application-time assessment, before the lending decision and before repayment outcomes become observable.

The reference experiment uses 27 inputs drawn from application information, requested loan characteristics and credit-file attributes.

### Predictive information

| Feature category | Examples |
|---|---|
| Requested loan characteristics | Loan amount and term |
| Income and affordability | Annual income and debt-to-income ratio |
| Employment | Employment history |
| Housing | Home ownership |
| Loan purpose | Stated borrowing purpose |
| Credit history | Existing accounts, enquiries and delinquency information |
| Credit utilisation | Outstanding revolving balances and utilisation |
| Credit score | Available FICO score ranges |
| Application characteristics | Application type and geographical information |

The availability of individual fields must be verified against the actual lending workflow before operational use.

### Excluded information

| Feature or category | Reason for exclusion |
|---|---|
| `grade` | Underwriting output |
| `sub_grade` | Underwriting output |
| `int_rate` | Pricing decision |
| `issue_d` | Used exclusively for temporal ordering |
| Payment history after origination | Information generated after the prediction moment |
| Principal repayments | Subsequent repayment information |
| Recoveries | Information arising after adverse loan outcomes |
| Collection recovery fees | Post-outcome information |
| Outstanding principal | Subsequent loan account state |
| Hardship and settlement information | Events occurring during the loan lifecycle |

The `grade` field is retained for diagnostic segment analysis and excluded from model fitting.

This distinction allows the model to be examined across existing underwriting categories without using those categories as predictors.

[Feature availability policy](docs/evidence/feature_availability_policy.md)

### Preprocessing

The preprocessing workflow uses separate transformations for numerical and categorical variables.

| Input type | Transformation |
|---|---|
| Numerical missing values | Median imputation |
| Numerical scaling | Standardisation |
| Categorical missing values | Most frequent category |
| Categorical representation | One-hot encoding |
| Unseen categories | Ignored by the fitted encoder |
| Minimum category frequency | 5 |

The preprocessing transformer is fitted on the training partition.

Calibration and test observations are transformed using the fitted training parameters.

The 27 original model inputs produced **103 transformed features** in the reference experiment.

[Preprocessing and training implementation](scripts/train_credit_risk_model.py)

---

## Temporal validation design

Credit populations change over time. Borrower composition, underwriting practices, interest rates and economic conditions can all influence observed repayment behaviour.

Random partitioning may distribute observations from different periods across the training and evaluation samples, making it more difficult to assess temporal generalisation.

The reference workflow orders eligible observations using `issue_d` and assigns them to three separate partitions.

| Partition | Observations | Positive rate | Responsibility |
|---|---:|---:|---|
| Training | 52,735 | 19.25% | Fit preprocessing transformations and the base estimator |
| Calibration | 17,578 | 20.92% | Fit probability calibration and select the analytical threshold |
| Test | 17,579 | 21.46% | Evaluate the completed modelling workflow |
| **Total** | **87,892** | **20.03%** | |

### Observed date coverage

| Partition | Earliest issue month | Latest issue month |
|---|---|---|
| Training | October 2015 | December 2015 |
| Calibration | December 2015 | December 2015 |
| Test | December 2015 | December 2015 |

The reference implementation uses stable chronological ordering followed by row-based partition boundaries.

Multiple observations share the same issue month. Consequently, December 2015 appears across all three partitions.

The test observations remain excluded from preprocessing fitting, estimator fitting, probability calibration and threshold selection.

The experiment establishes separation at the observation level. A stronger out-of-time assessment would enforce non-overlapping issue periods and account for the time required for repayment outcomes to mature.

[Recorded split summary](reports/model_validation/split_summary.json) · [Validation methodology](reports/model_validation/README.md)

---

## Model validation

### Reference estimator

The modelling workflow uses logistic regression with balanced class weights.

Logistic regression provides an interpretable statistical reference for examining ranking performance, class imbalance and probability calibration.

The fitted probability has the general form:

$$
P(Y=1 \mid X=x) =
\frac{1}{1+\exp[-(\beta_0+\beta^\top x)]}
$$

The reference population contains considerably more fully repaid loans than adverse outcomes.

Balanced class weights increase the relative contribution of the minority class during estimation.

This changes the optimisation objective and can affect the numerical interpretation of the resulting probabilities. The calibration stage evaluates how these estimates align with observed outcome frequencies.

[Class imbalance policy](docs/evidence/class_imbalance_policy.md)

### Reference experiment

| Experimental parameter | Configuration |
|---|---|
| Dataset | LendingClub accepted loans |
| Source observations requested | 100,000 |
| Eligible observations | 87,892 |
| Model inputs | 27 |
| Transformed features | 103 |
| Estimator | Logistic regression |
| Class weighting | Balanced |
| Probability calibration | Platt sigmoid |
| Temporal ordering | `issue_d` |
| Random state | 42 |
| Threshold selection | Maximum calibration-partition F1 |
| Selected probability threshold | 0.20 |

### Held-out test results

| Evaluation metric | Observed result |
|---|---:|
| ROC-AUC | **0.7322** |
| Average precision | **0.4437** |
| Uncalibrated Brier score | 0.2130 |
| Calibrated Brier score | **0.1470** |
| Precision at threshold 0.20 | 34.32% |
| Recall at threshold 0.20 | 68.43% |
| F1 score at threshold 0.20 | 0.4572 |
| Accuracy at threshold 0.20 | 65.12% |

The repository records average precision under the metric name `pr_auc`. It is calculated using scikit-learn's `average_precision_score`.

### Ranking performance

ROC-AUC measures the model's ability to rank positive outcomes above negative outcomes across classification thresholds.

Average precision provides an additional perspective on the concentration of positive outcomes among higher-scoring observations.

The positive-class prevalence in the held-out test partition was 21.46%. The model achieved an average precision of 44.37%.

This provides evidence of useful ranking information within the evaluated population.

<details>
<summary><strong>View the receiver operating characteristic curve</strong></summary>

<p align="center">
  <a href="reports/model_validation/roc_curve.png">
    <img src="reports/model_validation/roc_curve.png" width="720" alt="Receiver operating characteristic curve for the reference credit risk estimator">
  </a>
</p>

[Open the full-size visualisation](reports/model_validation/roc_curve.png)

</details>

<details>
<summary><strong>View the precision-recall curve</strong></summary>

<p align="center">
  <a href="reports/model_validation/pr_curve.png">
    <img src="reports/model_validation/pr_curve.png" width="720" alt="Precision-recall curve for the credit default classification experiment">
  </a>
</p>

[Open the full-size visualisation](reports/model_validation/pr_curve.png)

</details>

[Uncalibrated metrics](reports/model_validation/metrics.json) · [Calibrated metrics](reports/model_validation/calibrated_metrics.json)

---

## Probability calibration

A borrower ranking model and a probability estimation model are evaluated against different requirements.

Ranking performance concerns the ordering of observations. Probability calibration concerns the correspondence between predicted probabilities and observed outcomes.

For example, among a sufficiently large and representative group of observations receiving a predicted probability close to 20%, a well-calibrated model would be expected to produce an observed event frequency close to 20%.

### Calibration methodology

The base logistic regression estimator is fitted using the training partition.

The fitted estimator is then frozen, and a sigmoid calibration function is estimated using the separate calibration partition.

The calibrated probabilities are evaluated against held-out test observations.

This design prevents the calibration routine from refitting the underlying classifier on the final evaluation sample.

### Brier score

The Brier score measures the mean squared difference between predicted probabilities and observed binary outcomes.

$$
BS = \frac{1}{n}\sum_{i=1}^{n}(p_i-y_i)^2
$$

Lower values indicate greater probability accuracy.

| Evaluation partition | Before calibration | After calibration |
|---|---:|---:|
| Calibration | 0.2096 | 0.1470 |
| Held-out test | 0.2130 | 0.1470 |

The held-out test Brier score decreased by approximately **31%** relative to the uncalibrated estimator.

### Effect on discrimination

| Metric | Uncalibrated | Calibrated |
|---|---:|---:|
| ROC-AUC | 0.7322 | 0.7322 |
| Average precision | 0.4437 | 0.4437 |
| Brier score | 0.2130 | 0.1470 |

The calibrated model retained its ranking performance while improving the accuracy of the probability estimates.

The Brier score captures several aspects of probabilistic performance. Reliability curves and segment-level calibration diagnostics provide additional evidence when assessing the quality of those estimates.

### Calibration curve

<p align="center">
  <a href="reports/model_validation/calibration_curve.png">
    <img src="reports/model_validation/calibration_curve.png" width="750" alt="Credit risk probability calibration curve comparing predicted probabilities with observed event frequencies">
  </a>
</p>

<p align="center">
  <em>Predicted credit outcome probabilities compared with observed frequencies in the evaluation sample.</em>
</p>

[Open the full-size visualisation](reports/model_validation/calibration_curve.png) · [Calibration results](reports/model_validation/calibrated_metrics.json)

---

## Decision threshold analysis

A probability estimate becomes a classification decision when a threshold is applied.

The appropriate threshold depends on the consequences of missed adverse outcomes, unnecessary interventions and the resources available to investigate flagged applications.

### Threshold selection

The validation workflow evaluates candidate thresholds from 0.05 to 0.95 in increments of 0.05.

Each threshold is assessed using the calibration partition.

The reference experiment selects the threshold achieving the highest calibration-partition F1 score. The selected threshold is subsequently applied to the held-out test observations.

| Selection parameter | Configuration |
|---|---|
| Threshold search range | 0.05–0.95 |
| Step size | 0.05 |
| Candidate thresholds | 19 |
| Selection partition | Calibration |
| Selection criterion | Maximum F1 score |
| Selected threshold | **0.20** |

### Classification trade-offs

The following comparison uses calibrated probabilities from the same held-out test partition.

| Measure | Threshold 0.50 | Threshold 0.20 |
|---|---:|---:|
| True positives | 625 | 2,582 |
| False positives | 429 | 4,941 |
| True negatives | 13,377 | 8,865 |
| False negatives | 3,148 | 1,191 |
| Total flagged observations | 1,054 | 7,523 |
| Precision | 59.30% | 34.32% |
| Recall | 16.57% | 68.43% |
| F1 score | 0.2590 | 0.4572 |
| Accuracy | 79.65% | 65.12% |

Lowering the threshold from 0.50 to 0.20 identified **1,957 additional adverse outcomes**.

It also increased the number of flagged observations from 1,054 to 7,523.

If every flagged observation required manual review, the resulting workload would increase by approximately seven times.

This is a material operational consideration when selecting a threshold for an investigation workflow.

### Confusion matrix

| Actual outcome | Predicted negative | Predicted positive |
|---|---:|---:|
| Fully Paid | 8,865 | 4,941 |
| Charged Off or Default | 1,191 | 2,582 |

<details>
<summary><strong>View the confusion matrix at the selected threshold</strong></summary>

<p align="center">
  <a href="reports/model_validation/confusion_matrix.png">
    <img src="reports/model_validation/confusion_matrix.png" width="680" alt="Confusion matrix for credit outcome classification at the selected threshold">
  </a>
</p>

[Open the full-size visualisation](reports/model_validation/confusion_matrix.png)

</details>

### From statistical thresholds to lending policy

An economically informed threshold would require explicit assumptions about the financial and operational consequences of each decision.

A simplified classification cost function can be expressed as:

$$
C(t) = C_{FN}FN(t) + C_{FP}FP(t)
$$

Where:

- $t$ is the classification threshold.
- $C_{FN}$ is the assumed cost of a missed positive outcome.
- $C_{FP}$ is the assumed cost of an unnecessary positive classification.

A lending application may additionally require exposure-level loss estimates, expected revenue, intervention effectiveness and review-capacity constraints.

The selected threshold of 0.20 is an analytical reference. An approved operating threshold would require a separately defined decision objective.

[Threshold policy](docs/evidence/threshold_policy.md) · [Complete threshold analysis](reports/model_validation/threshold_analysis.json)

---

## Segment stability

Aggregate model performance can conceal substantial variation across borrower groups.

The validation workflow examines six segmentation dimensions to identify areas requiring further investigation.

| Segment dimension | Groups measured | Groups available |
|---|---:|---:|
| Loan grade | 6 | 7 |
| Loan purpose | 8 | 12 |
| Home ownership | 3 | 4 |
| State | 35 | 49 |
| Application type | 1 | 2 |
| Loan term | 2 | 2 |

Groups containing fewer than 100 observations or insufficient variation in the target are excluded from metric calculation. The reason for exclusion is retained in the report.

### Interpreting segment-level results

The recorded results illustrate how model behaviour can vary within an existing underwriting classification.

| Grade | Observations | Positive rate | ROC-AUC | Recall |
|---|---:|---:|---:|---:|
| A | 3,341 | 5.84% | 0.6490 | 5.13% |
| B | 5,434 | 13.73% | 0.6165 | 37.00% |

The same analytical threshold produces substantially different recall across these two groups.

Differences in outcome prevalence, score distributions and within-group discrimination all warrant investigation before applying a common decision rule across a heterogeneous portfolio.

Loan grade is used for this diagnostic analysis and excluded from the predictive feature set.

The segment analysis supports model investigation. A formal fairness assessment requires additional governance, appropriate group definitions and justified evaluation criteria.

[Segment stability report](reports/model_validation/segment_stability.md) · [Machine-readable segment results](reports/model_validation/segment_stability.json)

---

## Performance and scalability

I evaluated the workflow at progressively larger source sample sizes to examine two separate questions.

How does predictive performance change as the eligible population changes?

How much additional computation and memory are required to complete the modelling workflow?

### Training experiments

The benchmark executes three deterministic source prefixes.

Each experiment applies the same outcome eligibility rules and training workflow.

| Requested source rows | Eligible observations | Training observations | Eligibility rate |
|---:|---:|---:|---:|
| 100,000 | 87,892 | 52,735 | 87.89% |
| 500,000 | 391,168 | 234,700 | 78.23% |
| 1,000,000 | 571,494 | 342,896 | 57.15% |

The difference between requested source rows and eligible observations reflects the outcome filtering applied before model fitting.

The largest completed experiment processed one million source observations and retained 571,494 eligible records.

### Predictive performance across scale

| Requested rows | ROC-AUC | Average precision | Brier score | Calibrated Brier score |
|---:|---:|---:|---:|---:|
| 100,000 | 0.7322 | 0.4437 | 0.2130 | 0.1470 |
| 500,000 | 0.7195 | 0.3980 | 0.2044 | 0.1453 |
| 1,000,000 | 0.6955 | 0.3727 | 0.2130 | 0.1588 |

Probability calibration improved the recorded Brier score at all three sample sizes.

The lowest calibrated Brier score was observed in the 500,000-row experiment, while the highest measured ranking performance occurred in the 100,000-row experiment.

The experiments use different training and evaluation populations. They therefore provide evidence of performance variation across source samples, with additional controlled experiments required to isolate the effect of training volume.

### Computational performance

| Requested rows | Model fitting | Pipeline execution | Wall time | Peak RSS |
|---:|---:|---:|---:|---:|
| 100,000 | 1.0432 s | 2.9906 s | 5.4140 s | 505.54 MB |
| 500,000 | 12.0387 s | 20.6102 s | 22.9369 s | 1,790.68 MB |
| 1,000,000 | 17.2885 s | 32.3325 s | 35.3143 s | 3,241.73 MB |

The one-million-row experiment completed with a recorded wall time of **35.31 seconds** and peak process-tree resident memory of approximately **3.24 GB**.

Model fitting accounted for approximately 17.29 seconds. The remaining execution time included data preparation, calibration, evaluation and supporting operations.

<details>
<summary><strong>View measurement definitions and experimental boundaries</strong></summary>

| Measurement | Definition |
|---|---|
| Requested source rows | Number of source observations requested from the CSV |
| Eligible observations | Records retained after outcome filtering |
| Training observations | Eligible records allocated to estimator fitting |
| Model fitting | Recorded estimator training duration |
| Pipeline execution | Duration recorded by the modelling workflow |
| Wall time | Total elapsed time observed by the benchmark runner |
| Peak RSS | Maximum recorded resident memory across the measured process tree |

The benchmarks were executed locally. Runtime and memory consumption depend on the host hardware, software environment, filesystem performance and dataset composition.

The available source dataset contains approximately 2.26 million observations. Completed training benchmark evidence extends to one million requested observations.

Full-source execution and larger-volume performance remain unmeasured.

</details>

[Scale benchmark report](reports/scale_benchmark_report.md) · [Recorded measurements](reports/scale_benchmark_results.json) · [Benchmark implementation](scripts/run_scale_benchmarks.py)

### Batch inference

The batch benchmark measures preprocessing and probability prediction using the persisted model and preprocessing artefacts.

Synthetic observations are generated for the benchmark, with categorical values drawn from the fitted transformer vocabularies.

Each recorded batch size was evaluated through repeated local execution.

| Batch size | Median latency | P95 latency | Throughput | Peak RSS |
|---:|---:|---:|---:|---:|
| 10,000 | 28.26 ms | 31.79 ms | 353,865 rows/s | 156.97 MB |
| 100,000 | 188.80 ms | 191.19 ms | 529,658 rows/s | 178.43 MB |
| 500,000 | 1.2857 s | 1.8073 s | 388,899 rows/s | 264.12 MB |

The highest observed throughput was approximately **529,658 observations per second** at a batch size of 100,000.

Increasing the batch size to 500,000 reduced measured throughput while increasing peak memory consumption.

The result illustrates why batch size should be treated as a configurable execution parameter. Larger batches do not necessarily provide higher throughput.

These measurements describe local batch execution. Network overhead, concurrent requests, queueing behaviour and service-level tail latency remain outside the benchmark scope.

[Batch benchmark report](reports/batch_benchmark_report.md) · [Machine-readable results](reports/batch_benchmark_results.json) · [Inference benchmark implementation](scripts/benchmark_inference.py)

---

## Reproducibility and experiment provenance

A model evaluation is easier to investigate when the reported metrics can be connected to the input dataset, execution environment, training configuration and generated artefacts.

The validation workflow records this information alongside its statistical outputs.

### Recorded execution environment

| Component | Reference environment |
|---|---|
| Operating system | Windows 11 |
| Python | 3.13.1 |
| scikit-learn | 1.6.1 |
| pandas | 2.2.3 |
| NumPy | 2.2.6 |
| Random state | 42 |
| Reference experiment date | 14 June 2026 |

### Provenance records

| Evidence | Purpose |
|---|---|
| Training command | Record the execution parameters |
| Dataset fingerprint | Identify the local source file used during training |
| Dataset size | Support source consistency checks |
| Training script fingerprint | Identify the implementation used during execution |
| Source revision | Record the associated repository revision |
| Working tree status | Identify uncommitted changes present during generation |
| Dependency versions | Support environment reconstruction |
| Artefact checksums | Verify the integrity of generated outputs |
| Split summary | Preserve evaluation populations and date coverage |

The recorded reference experiment identifies a modified working tree at generation time. The training script fingerprint provides additional evidence for identifying the implementation used during that execution.

Future reference runs should be generated from a clean, version-controlled revision to strengthen reproducibility.

[Experiment provenance](reports/model_validation/provenance.json) · [Artefact checksums](reports/model_validation/artifact_checksums.json) · [Training record](reports/model_validation/training_run.json)

---

## Testing and reliability

The repository includes automated checks covering the modelling workflow, validation evidence, transformations, benchmark outputs and repository structure.

| Verification area | Recorded status |
|---|---|
| Automated tests | 38 passed in the documented run |
| Source compilation | Documented as successful |
| Continuous integration | GitHub Actions |
| CI Python environment | Python 3.11 |
| Raw dataset required for the existing fast test suite | No |

<details>
<summary><strong>View automated test coverage by engineering component</strong></summary>

| Component | Coverage |
|---|---|
| Feature transformations | Preprocessing behaviour and transformation utilities |
| Training artefacts | Expected model validation outputs |
| Validation metrics | Required metric fields and report structure |
| Temporal validation | Split evidence and partition records |
| Benchmark execution | Benchmark generation and output contracts |
| Scale benchmarking | Recorded scale experiments and associated measurements |
| Batch inference | Batch benchmark evidence |
| Provenance | Execution records, model documentation and artefact integrity |
| Repository integrity | File structure, dependencies and implementation boundaries |
| Documentation | Markdown structure and evidence references |
| Continuous integration | Workflow configuration and verification commands |

The fast test suite checks implementation contracts and committed evidence without repeating the full LendingClub training experiment.

Reproducing the model metrics and scale benchmarks requires the corresponding source dataset and execution environment.

</details>

Run the test suite from the repository root.

```bash
python -m pytest tests/ -v --tb=short
```

Check source compilation.

```bash
python -m compileall . -q
```

[Automated tests](tests/) · [Continuous integration workflow](.github/workflows/ci.yml) · [GitHub Actions](https://github.com/IjazKakkodDS/credit-risk-predictor/actions)

---

## Engineering decisions

### Feature selection at the prediction moment

The availability of information is assessed against the intended lending decision.

Removing underwriting decisions and subsequent repayment information reduces the risk of evaluating a model using variables unavailable at application time.

The feature availability policy makes these assumptions explicit and independently reviewable.

### Separating model fitting from probability calibration

Balanced class weighting changes the contribution of different observations during estimation.

A separate calibration partition allows the relationship between fitted scores and observed event frequencies to be estimated without changing the underlying classifier.

The reference experiment demonstrates a measurable improvement in probability accuracy through this separation.

### Preserving the final evaluation sample

The final test partition is excluded from threshold selection.

This prevents the reported test performance from being directly optimised through repeated threshold comparisons on the same evaluation observations.

The calibration partition currently supports both probability calibration and analytical threshold selection. A separate policy-selection partition or nested validation procedure would provide additional separation between these activities.

### Chronological ordering and outcome maturity

Ordering observations by loan issue date provides a basis for evaluating the relationship between model development and subsequent observations.

The current row-based boundaries permit overlapping issue months.

A stronger validation design would use distinct loan vintages and establish a common outcome horizon so that each evaluated observation has sufficient time to develop an observable credit outcome.

### Evaluating statistical and operational performance together

A model with higher recall may identify more adverse outcomes while placing greater demand on manual review resources.

The threshold analysis therefore records false positives, false negatives and the number of flagged observations alongside conventional classification metrics.

This makes the operational implications of a statistical decision rule visible.

### Measuring scale using eligible observations

The number of rows loaded from a source file does not necessarily represent the number of observations available for model fitting.

The scale benchmark records requested rows, eligible outcomes and actual training observations separately.

This distinction is particularly important when unresolved loans represent a substantial proportion of the original population.

---

## Technology stack

| Engineering layer | Technologies |
|---|---|
| Programming | Python |
| Data processing | pandas, NumPy |
| Statistical learning | Logistic regression |
| Machine learning | scikit-learn |
| Probability calibration | Platt sigmoid calibration |
| Feature engineering | ColumnTransformer, OneHotEncoder, StandardScaler |
| Missing-value treatment | SimpleImputer |
| Statistical evaluation | ROC-AUC, average precision, Brier score, classification metrics |
| Visualisation | Matplotlib |
| Resource measurement | psutil |
| Testing | pytest |
| Continuous integration | GitHub Actions |

[Python dependencies](requirements.txt) · [Training implementation](scripts/train_credit_risk_model.py)

---

## Quick start

### 1. Clone the repository

```bash
git clone https://github.com/IjazKakkodDS/credit-risk-predictor.git
cd credit-risk-predictor
```

### 2. Create an isolated Python environment

The reference experiment used Python 3.13.1. The continuous integration workflow is configured for Python 3.11.

**Windows PowerShell**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**Linux and macOS**

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3. Prepare the reference dataset

Obtain the LendingClub accepted-loan dataset in accordance with its applicable access and usage conditions.

The training and scale benchmark scripts use the following default location.

```text
data/lending_club_accepted_loans.csv
```

Alternatively, specify the location of an existing source file using `--data-path`.

The raw loan dataset is excluded from version control.

The reference experiments use deterministic source prefixes. Reproducing the recorded results requires matching the original dataset contents and row ordering.

[Dataset context](docs/evidence/data_scale_context.md) · [Recorded source fingerprint](reports/model_validation/provenance.json)

### 4. Run the reference validation workflow

```bash
python scripts/train_credit_risk_model.py --sample-rows 100000 --split-strategy temporal
```

To use a different dataset location:

```bash
python scripts/train_credit_risk_model.py --data-path "data/lending_club_accepted_loans.csv" --sample-rows 100000 --split-strategy temporal
```

The workflow generates fitted model artefacts, preprocessing transformations, calibration results, threshold comparisons, segment diagnostics and validation reports.

<details>
<summary><strong>View generated validation output locations</strong></summary>

| Location | Contents |
|---|---|
| `artifact/` | Fitted estimator and preprocessing transformer |
| `reports/model_validation/metrics.json` | Uncalibrated test metrics |
| `reports/model_validation/calibrated_metrics.json` | Calibrated evaluation results |
| `reports/model_validation/training_run.json` | Training configuration and execution statistics |
| `reports/model_validation/split_summary.json` | Observation counts and date coverage |
| `reports/model_validation/threshold_analysis.json` | Threshold search and selected decision rule |
| `reports/model_validation/segment_stability.json` | Segment-level evaluation |
| `reports/model_validation/provenance.json` | Environment and source information |
| `reports/model_validation/artifact_checksums.json` | Generated artefact integrity records |

</details>

### 5. Run the training scale benchmarks

```bash
python scripts/run_scale_benchmarks.py --sizes 100000 500000 1000000
```

To begin with a smaller experiment:

```bash
python scripts/run_scale_benchmarks.py --sizes 100000
```

The benchmark produces the following reports.

```text
reports/scale_benchmark_results.json
reports/scale_benchmark_report.md
```

The largest recorded experiment required approximately 3.24 GB of peak process-tree resident memory. Allow additional memory for the operating system and other running applications.

### 6. Run the batch inference benchmark

Ensure that compatible fitted model and preprocessing artefacts are available.

```bash
python scripts/benchmark_inference.py --rows 10000 100000 500000 --runs 5
```

For a smaller verification run:

```bash
python scripts/benchmark_inference.py --rows 10000
```

The benchmark generates the following reports.

```text
reports/batch_benchmark_results.json
reports/batch_benchmark_report.md
```

### 7. Run automated verification

```bash
python -m pytest tests/ -v --tb=short
```

```bash
python -m compileall . -q
```

Training and benchmark execution can replace previously generated evidence files. Preserve the reference outputs before running alternative experimental configurations.

---

## Repository structure

| Path | Responsibility |
|---|---|
| [scripts/train_credit_risk_model.py](scripts/train_credit_risk_model.py) | Reference training, calibration and validation workflow |
| [scripts/run_scale_benchmarks.py](scripts/run_scale_benchmarks.py) | Training scale experiments and resource measurements |
| [scripts/benchmark_inference.py](scripts/benchmark_inference.py) | Local batch inference benchmarking |
| [scripts/](scripts/) | Supporting execution and reporting utilities |
| [reports/model_validation/](reports/model_validation/) | Statistical evaluation and model validation evidence |
| [reports/](reports/) | Training and inference benchmark reports |
| [docs/evidence/](docs/evidence/) | Modelling policies and technical evidence |
| [docs/architecture/](docs/architecture/) | Architecture and validation workflow diagrams |
| [tests/](tests/) | Automated verification |
| [src/components/](src/components/) | Earlier modular modelling experiments |
| [requirements.txt](requirements.txt) | Python dependencies |
| [.github/workflows/ci.yml](.github/workflows/ci.yml) | Continuous integration configuration |
| [LICENSE.txt](LICENSE.txt) | MIT licence |

### Implementation boundaries

The reference results documented in this repository are generated through `scripts/train_credit_risk_model.py` and the associated benchmark scripts.

Earlier modelling components remain available under `src/components/` for historical context. They are separate from the implementation used to generate the current validation evidence.

<details>
<summary><strong>View the active and historical implementation boundaries</strong></summary>

![Implementation boundary map distinguishing the active credit risk evaluation workflow from retained historical modelling components.](docs/architecture/07_legacy_boundary_map.svg)

[Open the full-size diagram](docs/architecture/07_legacy_boundary_map.svg)

</details>

---

## Engineering evidence

The following records provide supporting statistical results, implementation details and experimental conditions.

| Documentation | Contents |
|---|---|
| [Model card](docs/evidence/model_card.md) | Intended use, evaluation methodology and limitations |
| [Feature availability policy](docs/evidence/feature_availability_policy.md) | Prediction-time assumptions and leakage exclusions |
| [Class imbalance policy](docs/evidence/class_imbalance_policy.md) | Class weighting and evaluation considerations |
| [Threshold policy](docs/evidence/threshold_policy.md) | Threshold selection and operating-policy requirements |
| [Reference validation report](reports/model_validation/README.md) | Consolidated model evaluation evidence |
| [Training record](reports/model_validation/training_run.json) | Model configuration and execution statistics |
| [Split summary](reports/model_validation/split_summary.json) | Partition sizes, event rates and observed issue periods |
| [Uncalibrated metrics](reports/model_validation/metrics.json) | Reference estimator performance |
| [Calibration results](reports/model_validation/calibrated_metrics.json) | Probability accuracy and classification results |
| [Threshold analysis](reports/model_validation/threshold_analysis.json) | Candidate thresholds and classification trade-offs |
| [Segment stability](reports/model_validation/segment_stability.md) | Diagnostic performance across groups |
| [Segment results](reports/model_validation/segment_stability.json) | Machine-readable subgroup metrics |
| [Scale benchmark report](reports/scale_benchmark_report.md) | Training performance across source sample sizes |
| [Scale benchmark results](reports/scale_benchmark_results.json) | Recorded runtime, memory and evaluation measurements |
| [Batch benchmark report](reports/batch_benchmark_report.md) | Inference latency and throughput |
| [Batch benchmark results](reports/batch_benchmark_results.json) | Machine-readable batch execution evidence |
| [Resource profile](docs/evidence/resource_profile.md) | Computational requirements and measurement limitations |
| [Data scale context](docs/evidence/data_scale_context.md) | Source dataset size and completed experiment boundaries |
| [Experiment provenance](reports/model_validation/provenance.json) | Source fingerprint and execution environment |
| [Artefact checksums](reports/model_validation/artifact_checksums.json) | Evidence integrity verification |

---

## Engineering roadmap

The next development priorities focus on temporal generalisation, probability quality and the economic interpretation of model decisions.

### Temporal and population validation

- Introduce non-overlapping loan vintage partitions.
- Define a consistent credit outcome observation horizon.
- Account for incomplete outcome maturity and right-censoring.
- Evaluate rolling and expanding-window validation strategies.
- Measure generalisation across independent economic periods.
- Investigate selection effects arising from accepted-loan data.

### Probability estimation

- Compare sigmoid and isotonic calibration.
- Measure calibration intercept and slope.
- Estimate uncertainty around probability and discrimination metrics.
- Examine calibration stability across loan characteristics and origination periods.
- Evaluate alternative estimators using common evaluation populations.

### Financial decision modelling

- Extend threshold analysis with exposure-weighted classification costs.
- Incorporate expected loss and review-capacity constraints.
- Evaluate decision sensitivity to changes in credit risk appetite.
- Investigate the relationship between default probability, exposure and loss severity.
- Compare statistical thresholds with economically defined decision policies.

### Model governance

- Establish independent validation criteria for model changes.
- Introduce versioned feature availability policies.
- Record model comparison evidence against a fixed reference population.
- Extend subgroup diagnostics through a formally defined fairness assessment.
- Generate reference experiments from clean repository revisions.

### Computational performance

- Evaluate memory-efficient ingestion and transformation strategies.
- Investigate the reasons for throughput variation across batch sizes.
- Extend training experiments to the complete source dataset where resources permit.
- Measure repeated execution variability and confidence intervals.
- Evaluate concurrent inference and tail latency if an online serving requirement is introduced.

---

## System scope

The Credit Risk Evaluation system supports statistical modelling, probability calibration, threshold investigation, segment diagnostics and computational benchmarking using historical accepted-loan observations.

The reference experiments establish measured performance within the documented evaluation populations.

The current implementation does not issue lending decisions, determine credit limits, assign interest rates or calculate accounting provisions.

Operational adoption would require independently validated prediction horizons, representative applicant data, appropriate governance controls, economic decision criteria and ongoing performance monitoring.

The statistical results and analytical thresholds are intended to support technical investigation and model review.

---

## Licence

Licensed under the [MIT License](LICENSE.txt).

---

## Author

**Ijaz Kakkod**  
AI/ML Systems Engineer

Applied AI · Machine Learning Infrastructure · Distributed Systems · Quantitative Modelling

[GitHub](https://github.com/IjazKakkodDS) · [Engineering Portfolio](https://github.com/IjazKakkodDS/IjazKakkodDS)
