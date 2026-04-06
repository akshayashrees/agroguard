<div align="center">

# 🌾 AgroGuard
### Multimodal AI System for Precision Agriculture

[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.8+-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)](https://tensorflow.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.20+-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io)
[![XGBoost](https://img.shields.io/badge/XGBoost-1.5+-189AB4?style=flat-square)](https://xgboost.readthedocs.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e?style=flat-square)](LICENSE)

**A dual-module intelligent farming system combining CNN-based plant disease detection (MobileNetV2, 15 classes, Grad-CAM) with a soil-parameter crop recommendation engine (8 ML algorithms, 22 crops, 99%+ accuracy) — deployed as an interactive 6-page Streamlit dashboard.**

[Results](#-results) · [System Modules](#-system-modules) · [Quick Start](#-quick-start) · [App Pages](#-web-application-pages)

</div>

---

## 📌 Overview

AgroGuard bridges the gap between traditional agricultural practices and modern AI-driven decision support. It provides farmers and agronomists with two intelligent tools in a single application:

- **🔍 The Eye** — Upload a leaf image, get instant CNN-based disease diagnosis with Grad-CAM heatmaps explaining exactly *where* the model is looking.
- **🧠 The Brain** — Enter soil parameters (N, P, K, temperature, humidity, pH, rainfall) and receive a data-driven crop recommendation with SHAP-based feature importance showing *why* the model made that call.

> **Course Project:** BCSE206L — Foundations of Data Science | VIT Vellore, Winter 2025–26
> **Authors:** Apoorvan A (23BCE0755), Akshaya Shree S (23BCE0884)

---

## 🏆 Results

### Crop Recommendation Engine — 8-Model Benchmark (5-Fold Stratified CV)

| Model | Accuracy | F1 Score | Notes |
|-------|----------|----------|-------|
| **Random Forest ★** | **99.5%+** | **0.99+** | Best overall — top pick |
| XGBoost | 99%+ | 0.99+ | Near-identical to RF |
| Gradient Boosting | 98%+ | 0.98+ | — |
| SVM | 97%+ | 0.97+ | — |
| KNN | 96%+ | 0.96+ | — |
| Decision Tree | 95%+ | 0.95+ | Higher variance |
| Logistic Regression | 90%+ | 0.90+ | — |
| Naive Bayes | 88%+ | 0.88+ | — |

> ★ All models benchmarked on 2,200 samples across **22 crop types** with **7 soil/climate features** using 5-fold stratified cross-validation.

### Disease Detection — MobileNetV2

| Metric | Value |
|--------|-------|
| Architecture | MobileNetV2 (ImageNet transfer learning) |
| Dataset | PlantVillage (50,000+ labeled leaf images) |
| Classes | 15 disease categories (Tomato, Potato, Pepper) |
| Explainability | Grad-CAM heatmaps |

### Key SHAP Findings
Top predictive soil features for crop recommendation:
1. **Potassium (K)** — highest impact
2. **Phosphorus (P)** — second highest
3. **Rainfall** — significant seasonal predictor
4. Nitrogen (N), pH, Temperature, Humidity

---

## 🧩 System Modules

```
                    ┌─────────────────────────────────────────┐
                    │           AgroGuard Platform             │
                    └──────────────┬──────────────────────────┘
                                   │
              ┌────────────────────┴───────────────────┐
              │                                         │
   ┌──────────▼──────────┐               ┌─────────────▼──────────┐
   │    🔍  THE EYE       │               │    🧠  THE BRAIN        │
   │  Plant Disease       │               │  Crop Recommendation    │
   │  Detection           │               │  Engine                 │
   │                      │               │                         │
   │  Input: Leaf image   │               │  Input: Soil params     │
   │  Model: MobileNetV2  │               │  Models: 8 ML algos     │
   │  Classes: 15         │               │  Crops: 22 types        │
   │  XAI: Grad-CAM       │               │  XAI: SHAP values       │
   └──────────────────────┘               └─────────────────────────┘
              │                                         │
              └────────────────────┬───────────────────┘
                                   │
              ┌────────────────────▼───────────────────┐
              │       6-Page Streamlit Dashboard         │
              │  Real-time inference · 3D visualisations │
              │  Model comparison · SHAP plots           │
              └────────────────────────────────────────  ┘
```

---

## ⚡ Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/apoorvan10/AgroGuard.git
cd AgroGuard

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate the crop dataset
python src/generate_crop_data.py

# 4. Launch the Streamlit app
streamlit run app.py
```

> The app auto-trains all models on first launch. Subsequent runs load from cache.
> For the disease detection module, a GPU is recommended but not required.

---

## 📁 Repository Structure

```
AgroGuard/
├── app.py                          # Streamlit web app — 6-page dashboard
├── requirements.txt                # Python dependencies
├── src/
│   ├── __init__.py
│   ├── crop_recommendation.py      # 8-model benchmark engine + SHAP
│   ├── disease_detection.py        # MobileNetV2 CNN + Grad-CAM
│   └── generate_crop_data.py       # Synthetic crop dataset generator
├── notebooks/
│   └── AgroGuard_Analysis.ipynb   # Full EDA, model training, SHAP analysis
└── data/
    └── crop_recommendation.csv     # 2,200-sample crop dataset (22 crops, 7 features)
```

> **Note:** Trained model `.pkl` files are not committed (too large). The app trains and caches models automatically on first run.

---

## 🖥️ Web Application Pages

| # | Page | What it does |
|---|------|-------------|
| 1 | **Home** | Project overview, architecture diagram, key metrics |
| 2 | **Data Explorer** | Interactive EDA — feature distributions, correlation heatmap, radar charts |
| 3 | **Model Arena** | Side-by-side: accuracy, F1, CV scores, confusion matrices for all 8 models |
| 4 | **Crop Predictor** | Live crop recommendation with SHAP waterfall plot and confidence scores |
| 5 | **Disease Detector** | Upload leaf image → CNN diagnosis + Grad-CAM heatmap overlay |
| 6 | **Insights Dashboard** | 3D macro-nutrient space (N-P-K), climate analysis, feature importance deep-dive |

---

## 🛠️ Tech Stack

| Layer | Tools |
|-------|-------|
| **Deep Learning** | TensorFlow/Keras, MobileNetV2, Grad-CAM |
| **Classical ML** | scikit-learn, XGBoost |
| **Explainability** | SHAP, Grad-CAM |
| **Computer Vision** | OpenCV, Pillow |
| **Visualisation** | Plotly, Matplotlib, Seaborn |
| **Web App** | Streamlit |
| **Data** | pandas, NumPy |

---

## 📚 Datasets

| Module | Dataset | Size |
|--------|---------|------|
| Crop Recommendation | Generated (statistically realistic) + UCI Crop Recommendation | 2,200 samples × 7 features |
| Disease Detection | [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) | 50,000+ labeled leaf images |

---

## 👤 Authors

**Apoorvan A** (23BCE0755) · **Akshaya Shree S** (23BCE0884)
B.Tech CSE — Vellore Institute of Technology, Vellore

[LinkedIn (Apoorvan)](https://linkedin.com/in/apoorvan-a-947436258) · [GitHub](https://github.com/apoorvan10)
[LinkedIn (Akshaya Shree S)](https://www.linkedin.com/in/akshaya-shree/) . [GitHub](https://github.com/akshayashrees)

---

<div align="center">
<sub>Built with TensorFlow · scikit-learn · SHAP · Streamlit · Deployed locally & on Streamlit Cloud</sub>
</div>
