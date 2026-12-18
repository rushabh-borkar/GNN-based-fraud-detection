# Elliptic · Can graph aggregation improve transaction fraud ranking?

This is a standalone continuation of code(6).ipynb after the neighbourhood audit. The original exploratory notebook remains unchanged. Elliptic.ipynb and experiment.py implement the same experiment. Use either one. The notebook contains saved results assembled from CPU runs of the individual stages.

## Reproduce

Use Python 3.12 in a fresh environment. From this directory run

    python -m pip install -r requirements.txt
    python experiment.py

The three original Elliptic CSVs can be placed under data/ or a folder specified by ELLIPTIC_DIR. Otherwise KaggleHub downloads ellipticco/elliptic-data-set. Internet or Kaggle login may be required. The raw dataset is excluded. The code runs on CPU and writes into results/. Copy that directory first if you want to preserve the supplied run. For Jupyter install jupyterlab and select the same Python environment.

To score an original headerless feature file using the included forest, run

    python predict.py data/elliptic_txs_features.csv --out predictions.csv

Only load trusted joblib files. Columns must match the original release, including ID, time, then the original standardized feature sequence. This model cannot accept raw Bitcoin payments or identify real-world criminal activity.

## Protocol

- Match labels by ID. Use periods 1–30 for training, 31–39 for validation and 40–49 for retrospective testing. The original notebook had already inspected the test period. Further model changes require a fresh external evaluation.
- Use X00 through X20 in original order. Remove ID and period first. The feature restriction reduces exposure to address aggregates. It does not certify prediction-time availability. Anonymous inputs and dataset-wide standardization limit real-time claims.
- Every edge stays within a time period. Keep incoming payment direction and unknown nodes for propagation. Exclude unknown labels from loss and metrics. Time bins alone cannot establish exact within-period chronology.
- Compare 200-tree Random Forest, weighted MLP, GCN with two or four layers and mean GraphSAGE. GCN2 and MLP share widths 21/64/2. GraphSAGE learns separate neighbour and root transformations. The four-layer model uses 21/64/32/16/2. Each neural model uses Adam at 0.001 for up to 100 epochs with patience 15 on validation AP. Direct initialization changes individual weights compared with replacing the first layer after construction.
- Select by mean validation AP over seeds 42, 43 and 44. Seed variability describes initialization sensitivity, not population uncertainty. Export the forest at seed 42 if its family wins. RF epoch 0 means no epoch-based training. Choose the highest validation F1 operating point, breaking ties toward the lowest threshold. A real alert queue would need cost and capacity constraints.
- Historical validation benchmarks from the original notebook include 0.9706 AP for the 93-column RF and 0.9667 for address-only RF. These are separate feature sets. They do not quantify how much of the gain came from leakage.

## Reading the output

AP rewards finding illicit transactions near the top of a ranked list. Compare it to the illicit fraction in the same period. AUC measures ordering over positive-negative pairs. A fixed threshold turns scores into flags. The matrix in metrics.json uses true classes as rows, predicted classes as columns, ordered licit then illicit.

results/runs.csv records the best AP checkpoint per seed and its corresponding AUC. history.csv contains neural learning curves. layers.csv summarizes the seed-42 four-layer model over labelled training nodes. Layer zero is the input. Cosine measures alignment. Class gap is the equally weighted mean of the two within-class similarities minus cross-class similarity. Zero vectors are excluded from cosine. ReLU, width and learned weights change these statistics too. Variance is scale dependent.

TreeSHAP explains the forest only. The expected score plus the 21 signed contributions reconstructs each score. The notebook asserts this identity on 128 random validation examples. Positive values increase the illicit score, negative values lower it. The ranking uses mean absolute contributions. Correlated inputs can share credit. Feature numbers identify columns, not causal explanations. example.csv describes the highest scoring sampled row. shap_values.csv contains signed contributions, base and score. test_scores.csv contains retrospective flags. Scores are uncalibrated.

Dataset: https://www.kaggle.com/datasets/ellipticco/elliptic-data-set
Feature reconstruction study: https://www.sciencedirect.com/science/article/pii/S2666281726000818
## Findings and limits

The forest led on mean validation AP (0.7103). The MLP led on mean ROC-AUC (0.8842). AP was the selection criterion because the goal was to prioritize illicit transactions near the top of the review queue. The forest was more consistent across these three seeds. GraphSAGE achieved 0.5623 AP and reached its best score at the 100-epoch limit in all runs. A longer training budget could change the ordering.

GCN2 (0.2986 AP) trailed the matched MLP (0.6308). The model that mixed incoming transactions with each node's features lost ranking quality in this setup. The four-layer GCN's cosine alignment rose and then fell. Its class gap remained near 0.03. This cannot establish oversmoothing as the cause. The 95% same-label edge rate covers only 20,523 of 142,784 training edges. Unknown labels do not imply harmful neighbours.

The seed-42 forest fell from 0.7117 validation AP to 0.3841 retrospective AP. Illicit prevalence fell from 11.27% to 5.69%, which influences AP. AUC also fell from 0.8671 to 0.7826, indicating weaker ranking. At the validation threshold of 0.5874 the model caught 260 of 636 illicit transactions and raised 211 false alerts. Treat it as a research benchmark. The 94.75% accuracy masks 376 missed illicit transactions.

For transaction 355094039, the forest's baseline was 0.1097. X04 added 0.1981, X13 added 0.1244 and X17 added 0.1041. All 21 contributions together raised the score to 1.0. This is a model score, not certainty. X04 was also the largest contributor by average absolute magnitude in the validation sample.

## Error analysis
Run python error_analysis.py from the project directory after scoring. See results/errors.csv and results/errors_by_period.csv. At the fixed validation threshold, recall fell from 258/467 in time steps 40–42 to 2/169 in steps 43–49. Five periods had zero detections despite known illicit transactions. This grouping was chosen after inspecting errors. It is descriptive and cannot identify the cause. Avoid tuning on these periods or deploying pending a fresh time-based evaluation.
