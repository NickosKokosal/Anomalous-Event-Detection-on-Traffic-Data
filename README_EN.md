# Anomalous Event Detection on Traffic Data

Thesis by **Nikolaos Anastasios Kokosalakis** for the MSc *Technological & Management Advances on Intelligent Transportation Electrification Systems*.

The goal is **early detection of crashes** on a freeway from traffic sensor data (speed, volume and occupancy per lane). The data come from the **FT-AED** dataset (I-24, Nashville, USA).

The thesis does three things:

1. It develops **five deep learning architectures** based on graphs and transformers.
2. It compares them against two published works, **FT-AED** (NeurIPS 2024) and **CCB-GraphGAN** (IEEE Access 2026), using the authors' **official pretrained weights**.
3. It **critically examines the evaluation methodology**. It shows that both works select the detection threshold on the test set, and it proposes a common, leakage-free evaluation protocol.

---

## Contents

- [Key findings](#key-findings)
- [Architectures](#architectures)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Data and weights](#data-and-weights)
- [How to run](#how-to-run)
- [Evaluation protocol](#evaluation-protocol)
- [Results](#results)
- [Limitations](#limitations)
- [References](#references)

---

## Key findings

- **Threshold selection on the test set:** FT-AED and CCB-GraphGAN choose the threshold offset on the evaluation days.
  - Model training is sound. The leakage affects only the reported operating point.
  - When the threshold is taken from independent data, a "1% FPR" target actually yields 0.25%–3.26%.
- **The papers' models remain stronger:** at equal real FPR, none of the thesis models outperforms the papers' official weights. Differences among the thesis models are within 1–2 crashes (out of 12).
- **GDN:** with **48K parameters** (~67× fewer than the papers' models) it reaches the same miss rate (25%) at the 5% target.
- **Optuna:** hyperparameter tuning did **not** systematically improve detection. The tuning objective (reconstruction error) is not aligned with detection.
- **Threshold rule:** it matters as much as the architecture. With the papers' per-node rule, the FT-AED GCN reproduces the published numbers exactly.
- **AUC:** it is not sufficient to compare methods. A simple time-of-day profile has the same AUC as the deep models but twice the miss rate.
- **Threshold instability:** for every model, a threshold calibrated on 3 days does not transfer reliably to the test set. This is the main open practical problem.

---

## Architectures

| Model | Encoder | Decoder(s) | Fusion | Parameters |
|---|---|---|---|---|
| **MResTNetViT** | CNN + LSTM | CNN + Vision Transformer | Fuser, σ(α) ≈ 0.50 | 7.97M |
| **MResTNet V4** | CNN + LSTM | CNN + Graph Transformer | Fuser, σ(α) ≈ 0.24 | 5.34M |
| **CNN-GT AE** | CNN + LSTM | Graph Transformer | — | 3.59M |
| **GT-GT AE** | Graph Transformer | Graph Transformer | — | 8.41M |
| **GDN** | Temporal conv + learned graph | Forecasting head | — | 0.05M |

Notes:

- **Graph Transformer:** implemented with `TransformerConv` (Shi et al., 2021) on the milemarker × lane graph (49 × 4 = 196 nodes).
- **MResTNet V4 and MResTNetViT:** the idea of two parallel decoders (transformer + CNN) with a trainable fusion comes from **MResTNet** (Detsikas et al., 2024). It was originally proposed for semantic image segmentation and is adapted here to spatiotemporal traffic data.
- **Fusion (Fuser):**

  `x̂ = 0.5 · [w · x̂_CNN + (1 − w) · x̂_GT/ViT] + 0.5 · refine([x̂_CNN, x̂_GT/ViT])`, with `w = σ(α)`

- **GDN:** inspired by the Graph Deviation Network (Deng & Hooi, 2021). It forecasts the next time step instead of reconstructing the window.

---

## Repository structure

```
├── eda_ft_aed.ipynb                                         # Exploratory data analysis
├── GRAPH_NEW_VERSION_WITH&WITHOUT_LEAKAGE.ipynb             # MResTNet V4
├── CNN_GRAPH_NO_FUSER_NEW_VERSION_WITH&WITHOUT_LEAKAGE.ipynb # CNN-GT AE and GT-GT AE
├── ViT_NEW_VERSION_WITH&WITHOUT_LEAKAGE_RETRAINING.ipynb     # MResTNetViT
├── GDN_TRAFFIC_ANOMALY_FORECASTING.ipynb                    # GDN
├── OPTUNA_VERSION/                                          # Same architectures with Optuna tuning
│   ├── GRAPH_NEW_VERSION_WITH&WITHOUT_LEAKAGE.ipynb
│   ├── CNN_GRAPH_NO_FUSER_NEW_VERSION_WITH&WITHOUT_LEAKAGE_OPTUNA.ipynb
│   ├── ViT_NEW_VERSION_WITH&WITHOUT_LEAKAGE_RETRAINING_OPTUNA.ipynb
│   └── GDN_TRAFFIC_ANOMALY_FORECASTING_OPTUNA.ipynb
├── Updateed_final_comparison_notebook.ipynb                 # Final comparison of all models
├── requirements.txt
└── README.md
```

The **final comparison** notebook:

- loads all trained models (3 seeds each) and the papers' official weights,
- runs the classical baselines (Isolation Forest, PCA, time-of-day profile),
- evaluates every method with the same protocol, using both a global and a per-node threshold,
- produces `full_comparison_results.csv` and the figures.

---

## Installation

```bash
git clone https://github.com/NickosKokosal/Anomalous-Event-Detection-on-Traffic-Data.git
cd Anomalous-Event-Detection-on-Traffic-Data

# 1. PyTorch: pick the command for your CUDA/CPU setup
#    https://pytorch.org/get-started/locally/
pip install torch

# 2. Remaining dependencies
pip install -r requirements.txt
```

Python ≥ 3.10 is required. A GPU is recommended for training. Optuna tuning for CNN-GT and GT-GT takes several hours.

---

## Data and weights

1. **Dataset:** download `nashville_freeway_anomaly.csv` from the [FT-AED data repository](https://github.com/acoursey3/freeway-anomaly-data/).
2. **Paper weights** (needed only for the comparison notebook):
   - `model_parameters.pth` from [CCB-GraphGAN](https://github.com/minanouri/CCB-GraphGAN), folder `saved_model/`
   - `gcn.pth` from [freeway-anomaly-detection](https://github.com/acoursey3/freeway-anomaly-detection), folder `code/saved_models/`
3. **Paths:** at the top of each notebook, set:
   - `CSV_PATH`: path to the dataset
   - `BASE`: folder where weights (`.pt`, `.pth`) are saved and loaded

---

## How to run

1. *(Optional)* `eda_ft_aed.ipynb`
2. **Training** with 3 seeds (0, 7, 42). Each notebook saves its own `.pt` files.
   - `GRAPH_NEW_VERSION_...ipynb`
   - `CNN_GRAPH_NO_FUSER_...ipynb`
   - `ViT_NEW_VERSION_...ipynb`
   - `GDN_TRAFFIC_ANOMALY_FORECASTING.ipynb`
3. *(Optional)* The notebooks in `OPTUNA_VERSION/`. They produce `*_best_params.json` and `*_tuned.pt`.
4. **Comparison:** `Updateed_final_comparison_notebook.ipynb` (Restart → Run All). It produces:
   - `full_comparison_results.csv`, `pernode_results.csv`, `baselines_results.csv`
   - `fig_A_main_*.png`: published results, official weights and thesis models
   - `fig_B_tuned_*.png`: original vs. tuned models
   - `fig_C_baselines_*.png`: classical baselines vs. reference models

---

## Evaluation protocol

**Data**

- 20 working days, 04:00–12:00, 30-second steps. Day 17 is excluded.
- 49 milemarkers × 4 lanes = 196 nodes.
- Features: speed, volume, occupancy.
- Model input: a window of 8 time steps (4 minutes).

**Day splits**

| Set | Days | Use |
|---|---|---|
| Train | 1, 2, 3, 4, 5, 8, 9, 12, 18, 19, 22 | Training, on normal data only |
| Calibration | 23, 24, 26 | Threshold selection and Optuna objective |
| Test | 10, 11, 15, 16, 25 | Evaluation, **12 reported crashes** |

**Metrics**

- **Miss %:** share of crashes with no alarm within ±15 minutes of the report.
- **Delay:** minutes from the report to the first alarm. A negative value means detection before the report.
- **Real FPR** on the normal time steps of the test set.
- **AUC.**

**Threshold selection**, for 1% and 5% FPR targets:

| Condition | How the threshold is set | What it answers |
|---|---|---|
| **Oracle** | Percentile of normal scores on the **test** set | Which method separates crashes better, at the **same real FPR** for all. A fair comparison of methods, not realistic performance. |
| **Calibration** | Percentile on the **calibration** days | What the system would deliver in **real operation**. |

The papers report only oracle-equivalent results and present them as realistic performance.

---

## Results

Mean of 3 seeds, global threshold. The papers are evaluated with their official weights under the same protocol. Miss and FPR in %, delay in minutes.

| Model | Oracle 1%<br>miss / delay | Oracle 5%<br>miss / delay | Calibration 1%<br>FPR / miss | Calibration 5%<br>FPR / miss | AUC |
|---|---|---|---|---|---|
| CCB-GraphGAN (weights) | **33.33** / −0.19 | 25.00 / **−12.00** | 0.54 / 50.00 | 6.45 / 25.00 | **0.751** |
| FT-AED GCN AE (weights) | 41.67 / −2.64 | 25.00 / −11.33 | 0.25 / 66.67 | 6.03 / 25.00 | 0.742 |
| MResTNet V4 | 50.00 / −0.14 | 27.78 / −8.41 | 3.91 / 33.33 | 12.78 / 25.00 | 0.716 |
| CNN-GT AE | 44.44 / −0.40 | 30.56 / −8.47 | 3.55 / 30.56 | 12.93 / 25.00 | 0.715 |
| GT-GT AE | 44.44 / −0.85 | 27.78 / −7.89 | 2.96 / 30.56 | 12.01 / 25.00 | 0.731 |
| MResTNetViT | 52.78 / −1.33 | 25.00 / −7.30 | 4.50 / 27.78 | 14.08 / 25.00 | 0.719 |
| GDN | 50.00 / −5.48 | 25.00 / −8.35 | 2.42 / 33.33 | 12.55 / 25.00 | 0.694 |

**Classical baselines** (global threshold):

| Method | Oracle 1% miss | Oracle 5% miss | Calibration 1%<br>FPR / miss | AUC |
|---|---|---|---|---|
| Isolation Forest | 100.00 | 100.00 | — | 0.598 |
| PCA (95% variance) | 83.33 | 25.00 | 3.22 / 25.00 | 0.703 |
| Time-of-day profile | 66.67 | 50.00 | 0.54 / 66.67 | 0.713 |

> With 12 crashes, each crash accounts for 8.33 points of miss rate. The 95% confidence interval of a proportion is roughly ±28 points, so differences of 1–2 crashes are **not** statistically significant.

---

## Limitations

- **Small sample:** only 12 crashes in the test set.
- **Calibration for the papers:** the calibration days (23, 24, 26) are part of the papers' training data, so they are not unseen data for the official weights.
- **One model per paper:** each set of official weights is a single training run, so there is no seed variance for them.
- **One dataset:** a single freeway segment (I-24) over 20 days.
- **Report time:** the time a crash is reported is not the actual time of the event.

---

## References

- Coursey, A., Ji, J., Quinones-Grueiro, M., Barbour, W., Zhang, Y., Derr, T., Biswas, G., & Work, D. B. (2024). *FT-AED: Benchmark Dataset for Early Freeway Traffic Anomalous Event Detection.* NeurIPS 2024, Datasets and Benchmarks Track. [doi:10.52202/079017-0496](https://doi.org/10.52202/079017-0496) · [code](https://github.com/acoursey3/freeway-anomaly-detection) · [data](https://github.com/acoursey3/freeway-anomaly-data)
- Nouri, M., & Ilbeigi, M. (2026). *Early Detection of Freeway Traffic Anomalies With a Cycle-Consistent Bidirectional Generative Adversarial Network.* IEEE Access. [doi:10.1109/ACCESS.2026.3660765](https://doi.org/10.1109/ACCESS.2026.3660765) · [code](https://github.com/minanouri/CCB-GraphGAN)
- Detsikas, N., Mitianoudis, N., & Pratikakis, I. (2024). *MResTNet: A Multi-Resolution Transformer Framework with CNN Extensions for Semantic Segmentation.* Journal of Imaging, 10(6), 125. [doi:10.3390/jimaging10060125](https://doi.org/10.3390/jimaging10060125)
- Deng, A., & Hooi, B. (2021). *Graph Neural Network-Based Anomaly Detection in Multivariate Time Series.* AAAI 2021. [doi:10.1609/aaai.v35i5.16523](https://doi.org/10.1609/aaai.v35i5.16523)
- Shi, Y., et al. (2021). *Masked Label Prediction: Unified Message Passing Model for Semi-Supervised Classification.* IJCAI 2021. [doi:10.24963/ijcai.2021/214](https://doi.org/10.24963/ijcai.2021/214)
- Akiba, T., et al. (2019). *Optuna: A Next-generation Hyperparameter Optimization Framework.* KDD 2019. [doi:10.1145/3292500.3330701](https://doi.org/10.1145/3292500.3330701)
- Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). *Isolation Forest.* ICDM 2008. [doi:10.1109/ICDM.2008.17](https://doi.org/10.1109/ICDM.2008.17)
