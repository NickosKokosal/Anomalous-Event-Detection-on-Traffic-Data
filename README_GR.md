# Anomalous Event Detection on Traffic Data

Διπλωματική εργασία **Νικόλαου Αναστάσιου Κοκοσαλάκη** στο MSc *Technological & Management Advances on Intelligent Transportation Electrification Systems*.

Αντικείμενο της εργασίας είναι η **έγκαιρη ανίχνευση ατυχημάτων** σε αυτοκινητόδρομο από δεδομένα αισθητήρων κυκλοφορίας (ταχύτητα, όγκος, κατάληψη ανά λωρίδα). Τα δεδομένα προέρχονται από το dataset **FT-AED** (I-24, Nashville, ΗΠΑ).

Η εργασία κάνει τρία πράγματα:

1. Αναπτύσσει **πέντε αρχιτεκτονικές** βαθιάς μάθησης βασισμένες σε γράφους και transformers.
2. Τις συγκρίνει με δύο δημοσιευμένες εργασίες, το **FT-AED** (NeurIPS 2024) και το **CCB-GraphGAN** (IEEE Access 2026), χρησιμοποιώντας τα **επίσημα βάρη** των συγγραφέων.
3. Εξετάζει **κριτικά τη μεθοδολογία αξιολόγησης**. Δείχνει ότι και οι δύο εργασίες επιλέγουν το κατώφλι ανίχνευσης πάνω στο test set, και προτείνει ένα κοινό πρωτόκολλο χωρίς διαρροή.

---

## Περιεχόμενα

- [Βασικά ευρήματα](#βασικά-ευρήματα)
- [Αρχιτεκτονικές](#αρχιτεκτονικές)
- [Δομή του repository](#δομή-του-repository)
- [Εγκατάσταση](#εγκατάσταση)
- [Δεδομένα και βάρη](#δεδομένα-και-βάρη)
- [Σειρά εκτέλεσης](#σειρά-εκτέλεσης)
- [Πρωτόκολλο αξιολόγησης](#πρωτόκολλο-αξιολόγησης)
- [Αποτελέσματα](#αποτελέσματα)
- [Περιορισμοί](#περιορισμοί)
- [Αναφορές](#αναφορές)

---

## Βασικά ευρήματα

- **Επιλογή κατωφλίου στο test set:** το FT-AED και το CCB-GraphGAN επιλέγουν το offset του κατωφλίου πάνω στις ημέρες αξιολόγησης.
  - Η εκπαίδευση των μοντέλων είναι σωστή. Η διαρροή αφορά μόνο το δηλωμένο σημείο λειτουργίας.
  - Με κατώφλι από ανεξάρτητα δεδομένα, ένας στόχος «FPR 1%» δίνει στην πράξη 0,25%–3,26%.
- **Τα papers παραμένουν καλύτερα:** στο ίδιο πραγματικό FPR, κανένα μοντέλο της εργασίας δεν ξεπερνά τα επίσημα βάρη των papers. Οι διαφορές μεταξύ των μοντέλων της εργασίας είναι εντός 1–2 ατυχημάτων (σε σύνολο 12).
- **GDN:** με **48 χιλ. παραμέτρους** (~67× λιγότερες από τα papers) φτάνει το ίδιο miss (25%) στον στόχο 5%.
- **Optuna:** η ρύθμιση υπερπαραμέτρων **δεν βελτίωσε** συστηματικά την ανίχνευση. Η συνάρτηση-στόχος (σφάλμα ανακατασκευής) δεν είναι ευθυγραμμισμένη με την ανίχνευση.
- **Κανόνας κατωφλίου:** επηρεάζει τα αποτελέσματα όσο και η αρχιτεκτονική. Με τον κανόνα ανά κόμβο των papers, το FT-AED GCN αναπαράγει ακριβώς τα δημοσιευμένα νούμερα.
- **AUC:** δεν αρκεί για σύγκριση μεθόδων. Ένα απλό προφίλ ώρας ημέρας έχει το ίδιο AUC με τα βαθιά μοντέλα, αλλά διπλάσιο miss.
- **Αστάθεια κατωφλίου:** σε όλα τα μοντέλα, το κατώφλι από 3 ημέρες calibration δεν μεταφέρεται σταθερά στο test set. Είναι το σημαντικότερο ανοιχτό πρακτικό πρόβλημα.

---

## Αρχιτεκτονικές

| Μοντέλο | Encoder | Decoder(s) | Συγχώνευση | Παράμετροι |
|---|---|---|---|---|
| **MResTNetViT** | CNN + LSTM | CNN + Vision Transformer | Fuser, σ(α) ≈ 0,50 | 7,97M |
| **MResTNet V4** | CNN + LSTM | CNN + Graph Transformer | Fuser, σ(α) ≈ 0,24 | 5,34M |
| **CNN-GT AE** | CNN + LSTM | Graph Transformer | — | 3,59M |
| **GT-GT AE** | Graph Transformer | Graph Transformer | — | 8,41M |
| **GDN** | Temporal conv + μαθημένος γράφος | Forecasting head | — | 0,05M |

Σημειώσεις:

- **Graph Transformer:** υλοποιείται με `TransformerConv` (Shi et al., 2021) πάνω στον γράφο milemarker × λωρίδα (49 × 4 = 196 κόμβοι).
- **MResTNet V4 και MResTNetViT:** η ιδέα του διπλού παράλληλου decoder (transformer + CNN) με εκπαιδεύσιμη συγχώνευση προέρχεται από το **MResTNet** (Detsikas et al., 2024). Εκεί είχε προταθεί για semantic segmentation εικόνων και εδώ προσαρμόστηκε σε χωροχρονικά δεδομένα κυκλοφορίας.
- **Συγχώνευση (Fuser):**

  `x̂ = 0,5 · [w · x̂_CNN + (1 − w) · x̂_GT/ViT] + 0,5 · refine([x̂_CNN, x̂_GT/ViT])`, με `w = σ(α)`

- **GDN:** εμπνευσμένο από το Graph Deviation Network (Deng & Hooi, 2021). Προβλέπει την επόμενη χρονική στιγμή αντί να ανακατασκευάζει το παράθυρο.

---

## Δομή του repository

```
├── eda_ft_aed.ipynb                                         # Διερευνητική ανάλυση του dataset
├── GRAPH_NEW_VERSION_WITH&WITHOUT_LEAKAGE.ipynb             # MResTNet V4
├── CNN_GRAPH_NO_FUSER_NEW_VERSION_WITH&WITHOUT_LEAKAGE.ipynb # CNN-GT AE και GT-GT AE
├── ViT_NEW_VERSION_WITH&WITHOUT_LEAKAGE_RETRAINING.ipynb     # MResTNetViT
├── GDN_TRAFFIC_ANOMALY_FORECASTING.ipynb                    # GDN
├── OPTUNA_VERSION/                                          # Ίδιες αρχιτεκτονικές με ρύθμιση Optuna
│   ├── GRAPH_NEW_VERSION_WITH&WITHOUT_LEAKAGE.ipynb
│   ├── CNN_GRAPH_NO_FUSER_NEW_VERSION_WITH&WITHOUT_LEAKAGE_OPTUNA.ipynb
│   ├── ViT_NEW_VERSION_WITH&WITHOUT_LEAKAGE_RETRAINING_OPTUNA.ipynb
│   └── GDN_TRAFFIC_ANOMALY_FORECASTING_OPTUNA.ipynb
├── Updateed_final_comparison_notebook.ipynb                 # Τελική σύγκριση όλων των μοντέλων
├── requirements.txt
└── README.md
```

Το notebook **τελικής σύγκρισης** κάνει τα εξής:

- φορτώνει όλα τα εκπαιδευμένα μοντέλα (3 seeds το καθένα) και τα επίσημα βάρη των papers,
- τρέχει τις κλασικές μεθόδους αναφοράς (Isolation Forest, PCA, προφίλ ώρας ημέρας),
- αξιολογεί όλες τις μεθόδους με το ίδιο πρωτόκολλο, με κατώφλι global και ανά κόμβο,
- παράγει το `full_comparison_results.csv` και τα διαγράμματα.

---

## Εγκατάσταση

```bash
git clone https://github.com/NickosKokosal/Anomalous-Event-Detection-on-Traffic-Data.git
cd Anomalous-Event-Detection-on-Traffic-Data

# 1. PyTorch: επιλέξτε την εντολή για τη δική σας έκδοση CUDA/CPU
#    https://pytorch.org/get-started/locally/
pip install torch

# 2. Υπόλοιπες εξαρτήσεις
pip install -r requirements.txt
```

Απαιτείται Python ≥ 3.10. Συνιστάται GPU για την εκπαίδευση. Η ρύθμιση με Optuna για τα CNN-GT και GT-GT θέλει αρκετές ώρες.

---

## Δεδομένα και βάρη

1. **Dataset:** κατεβάστε το `nashville_freeway_anomaly.csv` από το [FT-AED data repository](https://github.com/acoursey3/freeway-anomaly-data/).
2. **Βάρη των papers**, μόνο για το notebook σύγκρισης:
   - `model_parameters.pth` από το [CCB-GraphGAN](https://github.com/minanouri/CCB-GraphGAN), φάκελος `saved_model/`
   - `gcn.pth` από το [freeway-anomaly-detection](https://github.com/acoursey3/freeway-anomaly-detection), φάκελος `code/saved_models/`
3. **Διαδρομές:** στην αρχή κάθε notebook ενημερώστε τις μεταβλητές:
   - `CSV_PATH`: διαδρομή του dataset
   - `BASE`: φάκελος όπου αποθηκεύονται και διαβάζονται τα βάρη (`.pt`, `.pth`)

---

## Σειρά εκτέλεσης

1. *(Προαιρετικά)* `eda_ft_aed.ipynb`
2. **Εκπαίδευση**, 3 seeds: 0, 7, 42. Κάθε notebook αποθηκεύει τα `.pt` αρχεία του.
   - `GRAPH_NEW_VERSION_...ipynb`
   - `CNN_GRAPH_NO_FUSER_...ipynb`
   - `ViT_NEW_VERSION_...ipynb`
   - `GDN_TRAFFIC_ANOMALY_FORECASTING.ipynb`
3. *(Προαιρετικά)* Τα notebooks του `OPTUNA_VERSION/`. Παράγουν `*_best_params.json` και `*_tuned.pt`.
4. **Σύγκριση:** `Updateed_final_comparison_notebook.ipynb` (Restart → Run All). Παράγει:
   - `full_comparison_results.csv`, `pernode_results.csv`, `baselines_results.csv`
   - `fig_A_main_*.png`: δημοσιευμένα αποτελέσματα, επίσημα βάρη και μοντέλα της εργασίας
   - `fig_B_tuned_*.png`: αρχικά έναντι tuned μοντέλων
   - `fig_C_baselines_*.png`: κλασικές μέθοδοι έναντι μοντέλων αναφοράς

---

## Πρωτόκολλο αξιολόγησης

**Δεδομένα**

- 20 εργάσιμες ημέρες, 04:00–12:00, βήμα 30″. Η ημέρα 17 εξαιρείται.
- 49 milemarkers × 4 λωρίδες = 196 κόμβοι.
- Χαρακτηριστικά: speed, volume, occupancy.
- Είσοδος των μοντέλων: παράθυρο 8 χρονικών βημάτων (4 λεπτά).

**Διαχωρισμός ημερών**

| Σύνολο | Ημέρες | Χρήση |
|---|---|---|
| Train | 1, 2, 3, 4, 5, 8, 9, 12, 18, 19, 22 | Εκπαίδευση, μόνο σε κανονικά δεδομένα |
| Calibration | 23, 24, 26 | Επιλογή κατωφλίου και στόχος του Optuna |
| Test | 10, 11, 15, 16, 25 | Αξιολόγηση, **12 αναφερθέντα ατυχήματα** |

**Μετρικές**

- **Miss %:** ποσοστό ατυχημάτων χωρίς συναγερμό σε παράθυρο ±15 λεπτών γύρω από την αναφορά.
- **Delay:** λεπτά από την αναφορά μέχρι τον πρώτο συναγερμό. Αρνητική τιμή σημαίνει ανίχνευση πριν από την αναφορά.
- **Πραγματικό FPR** στις κανονικές χρονικές στιγμές του test set.
- **AUC.**

**Επιλογή κατωφλίου**, για στόχο FPR 1% και 5%:

| Συνθήκη | Πώς βγαίνει το κατώφλι | Τι απαντά |
|---|---|---|
| **Oracle** | Εκατοστημόριο των κανονικών σκορ του **test** set | Ποια μέθοδος διαχωρίζει καλύτερα, στο **ίδιο πραγματικό FPR** για όλες. Δίκαιη σύγκριση, όχι ρεαλιστική επίδοση. |
| **Calibration** | Εκατοστημόριο στις ημέρες **calibration** | Τι θα έδινε το σύστημα σε **πραγματική λειτουργία**. |

Τα papers αναφέρουν μόνο αποτελέσματα αντίστοιχα της συνθήκης oracle και τα παρουσιάζουν ως ρεαλιστική επίδοση.

---

## Αποτελέσματα

Μέσοι όροι 3 seeds, με global κατώφλι. Τα papers αξιολογούνται με τα επίσημα βάρη τους, στο ίδιο πρωτόκολλο. Miss και FPR σε %, delay σε λεπτά.

| Μοντέλο | Oracle 1%<br>miss / delay | Oracle 5%<br>miss / delay | Calibration 1%<br>FPR / miss | Calibration 5%<br>FPR / miss | AUC |
|---|---|---|---|---|---|
| CCB-GraphGAN (βάρη) | **33,33** / −0,19 | 25,00 / **−12,00** | 0,54 / 50,00 | 6,45 / 25,00 | **0,751** |
| FT-AED GCN AE (βάρη) | 41,67 / −2,64 | 25,00 / −11,33 | 0,25 / 66,67 | 6,03 / 25,00 | 0,742 |
| MResTNet V4 | 50,00 / −0,14 | 27,78 / −8,41 | 3,91 / 33,33 | 12,78 / 25,00 | 0,716 |
| CNN-GT AE | 44,44 / −0,40 | 30,56 / −8,47 | 3,55 / 30,56 | 12,93 / 25,00 | 0,715 |
| GT-GT AE | 44,44 / −0,85 | 27,78 / −7,89 | 2,96 / 30,56 | 12,01 / 25,00 | 0,731 |
| MResTNetViT | 52,78 / −1,33 | 25,00 / −7,30 | 4,50 / 27,78 | 14,08 / 25,00 | 0,719 |
| GDN | 50,00 / −5,48 | 25,00 / −8,35 | 2,42 / 33,33 | 12,55 / 25,00 | 0,694 |

**Κλασικές μέθοδοι** (global κατώφλι):

| Μέθοδος | Oracle 1% miss | Oracle 5% miss | Calibration 1%<br>FPR / miss | AUC |
|---|---|---|---|---|
| Isolation Forest | 100,00 | 100,00 | — | 0,598 |
| PCA (95% διακύμανσης) | 83,33 | 25,00 | 3,22 / 25,00 | 0,703 |
| Προφίλ ώρας ημέρας | 66,67 | 50,00 | 0,54 / 66,67 | 0,713 |

> Με 12 ατυχήματα, κάθε ατύχημα αντιστοιχεί σε 8,33 μονάδες miss. Το 95% διάστημα εμπιστοσύνης ενός ποσοστού είναι περίπου ±28 μονάδες, οπότε διαφορές 1–2 ατυχημάτων **δεν** είναι στατιστικά σημαντικές.

---

## Περιορισμοί

- **Μικρό δείγμα:** μόνο 12 ατυχήματα στο test set.
- **Calibration για τα papers:** οι ημέρες calibration (23, 24, 26) ανήκουν στα δεδομένα εκπαίδευσης των papers. Για τα επίσημα βάρη δεν είναι άγνωστα δεδομένα.
- **Ένα μοντέλο ανά paper:** τα επίσημα βάρη είναι μία μόνο εκπαίδευση, οπότε για αυτά δεν υπάρχει διασπορά μεταξύ seeds.
- **Ένα dataset:** ένας αυτοκινητόδρομος, ένα τμήμα του (I-24), 20 ημέρες.
- **Χρόνος αναφοράς:** η ώρα αναφοράς ενός ατυχήματος δεν είναι η πραγματική ώρα του συμβάντος.

---

## Αναφορές

- Coursey, A., Ji, J., Quinones-Grueiro, M., Barbour, W., Zhang, Y., Derr, T., Biswas, G., & Work, D. B. (2024). *FT-AED: Benchmark Dataset for Early Freeway Traffic Anomalous Event Detection.* NeurIPS 2024, Datasets and Benchmarks Track. [doi:10.52202/079017-0496](https://doi.org/10.52202/079017-0496) · [code](https://github.com/acoursey3/freeway-anomaly-detection) · [data](https://github.com/acoursey3/freeway-anomaly-data)
- Nouri, M., & Ilbeigi, M. (2026). *Early Detection of Freeway Traffic Anomalies With a Cycle-Consistent Bidirectional Generative Adversarial Network.* IEEE Access. [doi:10.1109/ACCESS.2026.3660765](https://doi.org/10.1109/ACCESS.2026.3660765) · [code](https://github.com/minanouri/CCB-GraphGAN)
- Detsikas, N., Mitianoudis, N., & Pratikakis, I. (2024). *MResTNet: A Multi-Resolution Transformer Framework with CNN Extensions for Semantic Segmentation.* Journal of Imaging, 10(6), 125. [doi:10.3390/jimaging10060125](https://doi.org/10.3390/jimaging10060125)
- Deng, A., & Hooi, B. (2021). *Graph Neural Network-Based Anomaly Detection in Multivariate Time Series.* AAAI 2021. [doi:10.1609/aaai.v35i5.16523](https://doi.org/10.1609/aaai.v35i5.16523)
- Shi, Y., et al. (2021). *Masked Label Prediction: Unified Message Passing Model for Semi-Supervised Classification.* IJCAI 2021. [doi:10.24963/ijcai.2021/214](https://doi.org/10.24963/ijcai.2021/214)
- Akiba, T., et al. (2019). *Optuna: A Next-generation Hyperparameter Optimization Framework.* KDD 2019. [doi:10.1145/3292500.3330701](https://doi.org/10.1145/3292500.3330701)
- Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). *Isolation Forest.* ICDM 2008. [doi:10.1109/ICDM.2008.17](https://doi.org/10.1109/ICDM.2008.17)
