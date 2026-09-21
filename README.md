# Anomalous Event Detection on Traffic Data

**Diploma Thesis** — Nikolaos Anastasios Kokosalakis (Reg. No. 60706)

## Overview

This thesis studies **anomaly detection in lane-level freeway traffic** using the public [FT-AED dataset](https://arxiv.org/abs/2402.15891) (Coursey et al., 2024) — radar-sensor data (speed, occupancy, volume) from 49 sensors along an 18-mile stretch of Interstate 24 near Nashville, TN, covering 20 weekday mornings (4:00–12:00) of October 2023 (~3.7M measurements, 196 sensor/lane nodes).

Two contributions anchor the work:

1. **A methodological finding:** both major reference works in this space — the FT-AED benchmark (Coursey et al., 2024) and CCB-GraphGAN (Nouri & Ilbeigi, 2026) — select their anomaly-detection threshold on the *same test set* used to report False Positive Rate (FPR) and other metrics. This is a textbook case of **data leakage**, and it is shown to be structurally identical in both papers' public evaluation code (near-identical function names, offset-scanning logic, and train/test split code), suggesting the error was inherited rather than independently made twice.
2. **New architectures + a leakage-free evaluation protocol:** four new hybrid autoencoder architectures are proposed and evaluated under a corrected methodology that introduces an independent **calibration set**, used exclusively for threshold selection, with the test set touched only once, at the very end.

## Key Contributions

- **Proof of data leakage** in the FT-AED and CCB-GraphGAN evaluation pipelines (`metrics.py`, `datautils.py` / `data_utils.py`), verified by reproducing their exact code paths.
- **Quantification of the impact:** correcting the leakage reveals the real (measured) FPR is **3.0–4.5×** higher than the target at FPR=1%, and **2.4–2.8×** higher at FPR=5%, across all four proposed models.
- **A leakage-free evaluation methodology:** day-level train / calibration / test splitting, scalers fit only on clean training data, and thresholds derived only from the calibration set.
- **Four new autoencoder architectures** combining CNNs, Graph Transformers (GAT), and Vision Transformers (ViT) for lane-level anomaly detection.
- **Best-model results (no leakage):** MResTNetViT is best at the strict FPR 1% target (Miss 29.2% ± 5.9%); GT-GT AE is best at the more permissive FPR 5% target (Miss 20.8%, highest AUC = 0.7308).
- Identification of a **distribution shift** between the calibration and test sets as an open problem for future work.

## Background & Related Work

Highway anomaly detection methods are grouped into four families (following Nouri & Ilbeigi, 2026):

- **Prediction-based** (e.g., Kalman filters, PWSL+KNN)
- **Decomposition-based** (tensor low-rank/sparse decomposition)
- **Discriminative learning-based** (supervised classifiers — SVM, Random Forest, NN)
- **Representation learning-based** (unsupervised autoencoders / GANs) — the approach adopted in this thesis

The thesis also references broader multivariate time-series anomaly detection architectures (Anomaly Transformer, TranAD, GDN) as conceptual context, and builds directly on:

- **FT-AED** (Coursey et al., 2024) — the dataset and benchmark autoencoders (MLP, Transformer, GCN, GCN-LSTM, STG-GAT, STG-RGCN AE).
- **CCB-GraphGAN** (Nouri & Ilbeigi, 2026) — a Cycle-Consistent Bidirectional GAN over graph-structured traffic data, built on GAT layers.

## Data Leakage Analysis

Inspection of the public evaluation code of both reference papers shows:

- Datasets are split **only** into `train`/`test` — no independent calibration/validation set exists.
- The anomaly threshold offset needed to hit a target FPR (e.g., 1%, 5%) is computed by scanning offsets and measuring FPR **directly on the test set** (`find_thresholds`, `find_delays` in both codebases).
- As a result, the "target FPR" printed in results is not an independent measurement — it is the very definition used to pick the threshold, applied back onto the same data.

The corrected methodology introduced in this thesis:

- Splits days into **train / calibration / test** (calibration days: 23, 24, 26) *before* any preprocessing.
- Fits per-channel `MinMaxScaler`s only on clean (anomaly-free) training data.
- Selects thresholds **only** from the calibration set; the test set is used exactly once, for the final evaluation.

## Dataset & Preprocessing

- **Source:** FT-AED public subset — Radar Detection System (RDS), I-24, Nashville, TN.
- **Granularity:** speed / occupancy / volume per lane (4 lanes) per milemarker (49), every 30 seconds, 4:00–12:00.
- **Scale:** 20 days × 960 timestamps/day × 49 milemarkers = 940,800 rows (~3.7M individual data points).
- **Labels:** `crash_record` (42 officially reported crashes — used as ground truth) and `human_label` (19 additional visually-identified anomalies — used only to clean the training set, never as a positive label for calibration/test).
- **Splits:** day-level train / calibration (days 23, 24, 26) / test (days 10, 11, 15, 16, 25); day 17 excluded entirely (unusually anomaly-dense).
- **Windowing:** rolling window of K=8 timestamps (4 minutes of history), 3 features, 49 milemarkers, 4 lanes → tensor shape (K=8, F=3, M=49, L=4).
- **Graph structure:** each node = (milemarker, lane); edges connect same-milemarker lanes and lanes of upstream/downstream neighboring milemarkers (undirected, unweighted).
- **Anomaly exclusion from training:** −30 min to +2h around crash records; +2h after human labels.

## Proposed Architectures

All four are **reconstruction-based autoencoders**: trained to reconstruct "normal" traffic only, flagging high reconstruction error as anomalous.

| Model | Encoder | Decoder(s) | Fuser | Parameters |
|---|---|---|---|---|
| **MResTNetViT** | CNN | CNN + Vision Transformer | Yes (α ≈ 0.50) | — |
| **MResTNet V4** (MResGTNet) | CNN | CNN + Graph Transformer | Yes (α ≈ 0.24, favors GT) | 5,342,762 |
| **CNN-GT AE** | CNN | Graph Transformer only (ablation of MResTNet V4, no Fuser) | — | 3,587,843 |
| **GT-GT AE** | Graph Transformer | Graph Transformer | — | 8,411,651 |

The **Fuser** combines two parallel decoder reconstructions via a trainable weight α:

```
x̂ = α · x̂_GT/ViT + (1 − α) · x̂_CNN
```

Its converged value is itself a finding: in MResTNet V4, α converges to ≈0.24 (i.e., ~75% weight on the Graph Transformer decoder) across all seeds — motivating the CNN-GT AE ablation — while in MResTNetViT it converges to ≈0.50 (roughly equal CNN/ViT contribution).

**Training setup:** weighted MSE loss (`3·MSE(speed) + MSE(occupancy) + MSE(volume)`), Adam optimizer (lr=5e-4, weight decay=1e-5), CosineAnnealingLR scheduler, batch size 32, 200 epochs, gradient clipping (max_norm=0.5), 3 seeds (0, 7, 42).

## Evaluation

Metrics (computed on `crash_record` within a ±15-minute window):

- **Miss %** — percentage of the 8 test-set crash events not detected within 15 minutes.
- **Reporting Delay** — mean time (minutes) between detection and official crash report (negative = detected early).
- **Measured FPR** — actual false positive rate on the test set when applying the calibration-derived threshold.
- **AUC** — overall discriminative capability (ROC).

Every result is reported both **with leakage** (reproducing the papers' methodology) and **without leakage** (this thesis's corrected methodology), for target FPR = 1% and 5%.

### Highlights

- Measured FPR without leakage is systematically several times higher than the target (3.0–4.5× at target 1%; 2.4–2.8× at target 5%) — evidence of distribution shift between calibration and test sets.
- Counterintuitively, Miss % under the correct methodology is generally *better* than under leakage (e.g., MResTNet V4 at target 1%: 45.8% with leakage vs. 37.5% without) — the higher real FPR lets models fire more readily on genuine anomalies.
- Reporting Delay improves dramatically without leakage, occasionally going negative (i.e., true early detection), e.g., MResTNet V4 at target 5%: −6.81 min; GT-GT AE: −6.96 min.
- No single architecture dominates: **MResTNetViT** wins at the strict FPR 1% target; **GT-GT AE** wins at FPR 5% (best Miss % and AUC overall).
- Explicit graph-structure modeling (Graph Transformer) is consistently the most influential architectural component, corroborated by both the GT-GT AE results and the Fuser's convergence behavior.

## Conclusions

1. Both FT-AED's and CCB-GraphGAN's published evaluation numbers are unreliable indicators of generalization due to threshold-selection data leakage.
2. A leakage-free protocol (independent calibration set, day-level splitting, train-only scaler fitting) is proposed and applied consistently.
3. Explicit spatial graph modeling is the most decisive architectural factor for this problem; no architecture dominates across all operating points — the choice depends on the desired point on the FPR–Miss% trade-off curve.

## Future Work

- **Contrastive loss** to better separate normal/anomalous reconstruction-error distributions and reduce threshold sensitivity to distribution shift.
- **ST-GAT** (Spatial-Temporal Graph Attention) layers to explicitly model temporal evolution jointly with spatial structure.
- **Adaptive thresholding** — dynamic/periodic recalibration to mitigate distribution shift without full retraining.
- **Generalization to other datasets** — additional highways, seasons, and event types beyond I-24/Nashville, October 2023.

## References

- Coursey, A., et al. (2024). *FT-AED: Benchmark Dataset for Early Freeway Traffic Anomalous Event Detection.*
- Nouri, M., & Ilbeigi, M. (2026). *Early Detection of Freeway Traffic Anomalies With a Cycle-Consistent Bidirectional Generative Adversarial Network.* IEEE Access.
- Xu, J., et al. (2022). *Anomaly Transformer: Time Series Anomaly Detection with Association Discrepancy.* ICLR.
- Tuli, S., Casale, G., & Jennings, N. (2022). *TranAD: Deep Transformer Networks for Anomaly Detection in Multivariate Time Series Data.* VLDB.
- Deng, A., & Hooi, B. (2021). *Graph Neural Network-Based Anomaly Detection in Multivariate Time Series (GDN).* AAAI.
- Veličković, P., et al. (2018). *Graph Attention Networks.*
- Dosovitskiy, A., et al. (2021). *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale (ViT).*
- Donahue, J., Krähenbühl, P., & Darrell, T. (2016). *Adversarial Feature Learning (BiGAN).*
- Kapoor, S., & Narayanan, A. (2023). *Leakage and the Reproducibility Crisis in ML-based Science.*
