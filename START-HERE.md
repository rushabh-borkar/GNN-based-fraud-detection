# Elliptic fraud detection

Extract the ZIP and open START.html in a desktop browser. The interactive dashboard runs offline without Python. Choose steps 43–49 to see where the classifier failed. The slider is a demonstration, never a way to optimize your final test score. Restore threshold returns to the validation choice.

Open Elliptic.ipynb to study the complete restricted-feature comparison. Original exploratory results are summarized separately in README.md. Run python verify.py with the dependencies installed to check saved results. Use python error_analysis.py and python dashboard.py after a rerun to refresh both reports. The included dashboard is self contained. Docker users can also serve it on localhost with these commands.

    docker build -t elliptic-demo .
    docker run --rm -p 127.0.0.1:8080:80 elliptic-demo

## What the later experiments taught us

1. An MLP sees each transaction independently. GCN mixes normalized incoming messages with the transaction itself. GCN2 and MLP had matching widths. The MLP ranked better with this setup. GraphSAGE learns separate transformations of the transaction and its neighbours. That helped relative to GCN but fell short of the MLP.
2. Oversmoothing would make node representations less distinguishable. Cosine similarity tracks direction. Check whether similarity across classes catches up to within-class similarity. We saw no consistent collapse across the hidden layers.
3. SHAP divides the difference between a base score and the model output among features. A contribution of +0.198 adds 19.8 percentage points to the model score. It does not mean a feature caused fraud. Try another validation transaction to see how the sign changes. These scores are uncalibrated.
4. Splitting by time tests how well past patterns transfer. Test steps 40–42 had AP 0.578 and AUC 0.854. Steps 43–49 had AP 0.026 and AUC 0.560. The score ordering weakened substantially. This split was explored after observing errors. The cause remains unknown.
5. The validation F1 threshold balances precision and recall. Lowering it increases or preserves the number of alerts. A production workflow would require timely features, a new evaluation period, review capacity limits and ongoing monitoring. This project demonstrates retrospective research only.
