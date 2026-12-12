# Forest Plant Identification with Safety Categories and Uncertainty Rejection

A safety-critical deep learning system built for **CSE310 — Neural Networks and Deep Learning (NNDL)** using **TensorFlow / Keras** and **MobileNetV2**. It classifies wild plant leaf and flora photographs across **94 botanical species**, maps predictions to **Harmful / Toxic** or **Beneficial / Medicinal** categories, enforces uncertainty rejection (`max(P) < 0.60` when `P_harm < 0.25`) to output `"UNKNOWN"`, and applies a safety override (`P_harm >= 0.25` or harmful top-1 class) to reduce dangerous false-safe predictions.

> **Disclaimer:** This project is strictly an educational and research identification aid. It is not a substitute for professional botanical expertise and must never be used as the sole basis for foraging or consuming wild plants.

---

## Dataset & Data Engineering

Starting from the raw Kaggle *Medical Beneficial and Harmful Leaves* collection (13,324 images across 107 folders), exploratory data analysis identified six issues:
* 25:1 harmful-to-beneficial imbalance and 36:1 class-size imbalance
* 12 misspelled/duplicate species folder names and conflicting `Castor` / `castor_oil_plant` labels
* Exact MD5 duplicates and domain/source bias (lighting, resolution, and color mode differences)

To address these issues:
1. **iNaturalist Field Augmentation (`download_inat_harmful.py`):** Downloaded research-grade photos for 8 harmful species (`castor_oil_plant`, `dieffenbachia`, `foxglove`, `lilies`, `lily_of_the_valley`, `oleander`, `rhubarb`, `wisteria`), holding out 40 images per species (320 total) as an external field test set and merging 210 per species (1,680 total) into the training pool with attribution logged to `inat_attribution.csv`.
2. **Canonical Aliasing & Cleaning:** Unified spelling variants and `Castor` into `castor_oil_plant`, removed MD5 duplicates and unreadable headers, dropped classes with `< 30` images, and capped beneficial classes at `150` images and harmful classes at `280` images.
3. **Final Dataset:** **11,664 images** across **94 species** (8 harmful, 86 beneficial), split stratifying **80% train / 10% validation / 10% internal test** (`random_state=42`), plus the **320-image** external iNaturalist field test set.

---

## Model Architecture & Training

* **Baseline:** 4-block CNN trained from scratch (`Conv2D` 32/64/128/256 + `BatchNormalization` + `MaxPooling2D` + `GlobalAveragePooling2D` + `Dropout(0.4)` + `Dense(94, softmax)`).
* **Primary Model:** Pretrained **MobileNetV2** (`weights="imagenet"`, `include_top=False`, `224x224x3`) with `GlobalAveragePooling2D`, `BatchNormalization`, `Dropout(0.4)`, and `Dense(94, softmax, L2=1e-4)` trained across three phases:
  * **Phase 1 (10 epochs, `lr=1e-3`):** Frozen MobileNetV2 backbone warm-up with balanced class weights.
  * **Phase 2 (15 epochs, `lr=1e-4`):** Top 40 backbone layers unfrozen for fine-tuning.
  * **Phase 3 (12 epochs, `lr=5e-5`):** Top 60 backbone layers unfrozen with **sparse categorical focal loss** (`gamma=2.0`), `2.5x` safety weight on harmful classes, and heavier targeted augmentation on harmful samples.

### Dual-Gate Inference Rule
* **Uncertainty Rejection:** `max(P) < 0.60` and `sum(P_harmful) < 0.25` -> `"UNKNOWN"`
* **Safety Override:** `argmax(P)` is harmful or `sum(P_harmful) >= 0.25` -> `"HARMFUL / TOXIC PLANT"`
* **Safe Classification:** Otherwise -> `"BENEFICIAL / MEDICINAL"`

---

## Key Results & Explainability

* **Internal Test Set (`tau = 0.60`):** **92.77%** test accuracy, **0.9286** Macro-F1, **95.48%** harmful category recall, and **4.52%** Harmful-as-Safe error rate (down from **10.88%** accuracy for the scratch CNN baseline).
* **External Field Test (`320` iNaturalist images, `tau = 0.60`):** **95.36%** harmful recall and **4.64%** Harmful-as-Safe error rate.
* **Explainability & OOD:** **Grad-CAM** heatmaps on `out_relu` confirm focus on leaf blades, venation, and floral structures rather than background artifacts; synthetic OOD noise/scrambled tests reject **40.5%** at `tau = 0.60`.

---

## Repository Contents

* `nndl_forest_plant_safety.ipynb` — End-to-end dataset cleaning, `tf.data` pipeline, 3-phase MobileNetV2 training, dual-gate safety evaluation, Grad-CAM, baseline CNN comparison, and inference helper.
* `download_inat_harmful.py` — Script to fetch harmful species field/holdout images from iNaturalist and generate `inat_attribution.csv`.
