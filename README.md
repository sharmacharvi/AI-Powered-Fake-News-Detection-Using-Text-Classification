# AI-Powered Fake News Detection Using Text Classification

[![Python](https://img.shields.io/badge/Python-3.x-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/Library-scikit--learn-orange.svg)](https://scikit-learn.org/)
[![NLTK](https://img.shields.io/badge/NLP-NLTK-green.svg)](https://www.nltk.org/)
[![Best Accuracy](https://img.shields.io/badge/Best%20Accuracy-98.56%25-brightgreen.svg)](#results)

An end-to-end Natural Language Processing (NLP) and supervised machine learning pipeline that automatically classifies news articles as **Fake (`0`)** or **Real (`1`)** across 38,647 unique articles using TF-IDF feature extraction and four classification algorithms, achieving **98.56% test accuracy** and a **0.9870 F1-score**.

- **Live Repository:** [github.com/sharmacharvi/AI-Powered-Fake-News-Detection-Using-Text-Classification](https://github.com/sharmacharvi/AI-Powered-Fake-News-Detection-Using-Text-Classification)
- **Colab Notebook:** [Open in Google Colab](https://colab.research.google.com/drive/1R4ifgV7X9gth8Sot1lgWfec1MrU_Iigp)
- **Author:** Charvi Sharma | B.Tech CSE, Amity University Haryana | [LinkedIn](https://www.linkedin.com/in/sharmacharvi-cs) | [GitHub](https://github.com/sharmacharvi)

---

## Overview

Developed during my Summer AI/ML Internship (June–July 2026) at the **Indian Institute of Computing and Technology (IICT)**, this project addresses large-scale misinformation detection by transforming raw article text into TF-IDF representations and benchmarking four classical and neural classifiers on identical train-test splits.

### Pipeline Highlights
- **Data Cleaning & Deduplication:** Merged Kaggle's `Fake.csv` (23,481 rows) and `True.csv` (21,417 rows) into 44,898 articles, removed missing entries and 6,251 exact duplicates, and retained **38,647 unique records** (`21,192` Real, `17,455` Fake).
- **NLP Preprocessing:** Lowercasing, URL/HTML tag stripping, digit removal, punctuation translation, NLTK tokenization, English stopword removal, and `PorterStemmer` stemming.
- **Feature Extraction:** Extracted numerical representations using `TfidfVectorizer` (fitted on training data to prevent leakage) alongside `CountVectorizer` Bag of Words exploration.
- **Models & Inference:** Trained and compared **K-Nearest Neighbors (`k=5`)**, **Logistic Regression**, **Random Forest**, and **Multi-Layer Perceptron (MLP)**, complete with confusion matrices, classification reports, and a `manual_testing()` module for unseen articles.

---
## Results

All four classifiers were trained on identical preprocessed TF-IDF features and evaluated on the held-out test set (`9,662` articles, where `0` = Fake News and `1` = Real News):

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Neural Network (MLP)** | **0.985614** | **0.980272** | **0.993774** | **0.986976** |
| **Random Forest** | 0.984889 | 0.979353 | 0.993396 | 0.986324 |
| **Logistic Regression** | 0.981577 | 0.975669 | 0.991132 | 0.983340 |
| **K-Nearest Neighbors (k=5)** | 0.645312 | 0.936190 | 0.379245 | 0.539815 |

### Key Findings
- **Top Classifier:** **Neural Network (MLP)** achieved the highest overall test accuracy (**98.56%**) and F1-score (**0.9870**), closely followed by **Random Forest** (**98.49%** accuracy, **0.9863** F1-score).
- **Strong Linear Baseline:** **Logistic Regression** achieved **98.16%** accuracy and a **0.9833** F1-score while offering fast training and strong generalization on sparse TF-IDF vectors.
- **KNN Performance:** **K-Nearest Neighbors (`k=5`)** recorded **64.53%** accuracy and **0.5398** F1-score (with `0.3792` recall), reflecting the limitations of distance-based similarity in high-dimensional sparse text representations.
- **Saved Metrics:** Full evaluation figures are stored in [`results/model_results.csv`](results/model_results.csv).

## Repository Structure

```text
AI-Powered-Fake-News-Detection-Using-Text-Classification/
├── notebooks/
│   └── Ai_powered_Fake_news_detection.ipynb      # Full EDA, preprocessing, training & evaluation
├── docs/
│   └── AI_Fake_News_Detection_Internship.pdf     # Summary presentation slides
├── results/
│   └── model_results.csv                         # Recorded evaluation metrics
├── .gitignore
├── requirements.txt
└── README.md
