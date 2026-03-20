# 🔢 PRCP-1002 — Handwritten Digit Recognition

!\[Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=flat-square\&logo=python)
!\[TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?style=flat-square\&logo=tensorflow)
!\[Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.x-yellow?style=flat-square\&logo=scikit-learn)
!\[Dataset](https://img.shields.io/badge/Dataset-MNIST-green?style=flat-square)
!\[Status](https://img.shields.io/badge/Status-Complete-brightgreen?style=flat-square)

\---

## 📌 Project Overview

This project tackles the classic **MNIST Handwritten Digit Recognition** problem — classifying grayscale images of handwritten digits (0–9) using a variety of machine learning and deep learning models.

The goal is not just to build one classifier, but to:

* Perform a **complete exploratory data analysis (EDA)**
* Train and compare **5 different classifiers**
* Identify the **best model for production deployment**
* Document all **challenges faced and solutions applied**

> All tasks are implemented in a \*\*single Jupyter Notebook\*\* as required.

\---

## 📁 Project Structure

```
PRCP-1002-HandwrittenDigits/
│
├── PRCP-1002-HandwrittenDigits.ipynb   ← Main notebook (all tasks)
├── README.md                           ← This file
│
├── outputs/
│   ├── sample\_images.png               ← Sample digit grid
│   ├── class\_distribution.png          ← Class balance chart
│   ├── pca\_projection.png              ← 2D PCA visualization
│   ├── model\_comparison.png            ← Accuracy bar chart
│   ├── confusion\_matrix.png            ← CNN confusion matrix
│   └── training\_curves.png             ← Loss \& accuracy curves
│
└── models/
    └── cnn\_mnist\_final.h5              ← Saved best model (CNN)
```

\---

## 📊 Dataset

|Property|Details|
|-|-|
|Name|MNIST (Modified National Institute of Standards and Technology)|
|Source|`tensorflow.keras.datasets.mnist`|
|Training samples|60,000 images|
|Test samples|10,000 images|
|Image size|28 × 28 pixels (grayscale)|
|Classes|10 (digits 0 through 9)|
|Pixel range|0 – 255 (normalized to 0.0 – 1.0)|

**Download link:**

```
https://d3ilbtxij3aepc.cloudfront.net/projects/CDS-Capstone-Projects/PRCP-1002-HandwrittenDigits.zip
```

Or loaded directly via Keras:

```python
(X\_train, y\_train), (X\_test, y\_test) = tf.keras.datasets.mnist.load\_data()
```

\---

## 🛠️ Tech Stack

|Category|Libraries / Tools|
|-|-|
|Language|Python 3.8+|
|Deep Learning|TensorFlow 2.x, Keras|
|Machine Learning|Scikit-learn|
|Data Processing|NumPy, Pandas|
|Visualization|Matplotlib, Seaborn|
|Notebook|Jupyter Notebook|
|Dimensionality Red.|PCA (Scikit-learn)|

\---

## ⚙️ Installation \& Setup

### 1\. Clone or download the project

```bash
git clone https://github.com/yourusername/PRCP-1002-HandwrittenDigits.git
cd PRCP-1002-HandwrittenDigits
```

### 2\. Install required libraries

```bash
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow jupyter
```

### 3\. Launch Jupyter Notebook

```bash
jupyter notebook PRCP-1002-HandwrittenDigits.ipynb
```

> \*\*Note:\*\* The MNIST dataset will be automatically downloaded by Keras on first run (\~11 MB).

\---

## 🔬 Project Workflow

### Task 1 — Exploratory Data Analysis (EDA)

* Loaded and inspected the MNIST dataset
* Visualized sample images for each digit class
* Analyzed class distribution (balanced dataset \~6000 per class)
* Computed pixel intensity statistics (mean, std per class)
* Plotted mean digit images using heatmaps
* Visualized PCA 2D projection for feature separability

### Task 2 — Digit Classification

Preprocessed data and trained the following classifiers:

|#|Model|Notes|
|-|-|-|
|1|K-Nearest Neighbors (KNN)|PCA-reduced features, ball\_tree algorithm|
|2|Support Vector Machine (SVM)|LinearSVC, fast training variant|
|3|Random Forest|100 estimators, full 784 features|
|4|MLP (Neural Network)|2 hidden layers (256, 128), relu|
|5|CNN (Deep Learning)|3 Conv layers + BatchNorm + Dropout|

### Task 3 — Model Comparison

All models evaluated on:

* Validation Accuracy
* Test Accuracy
* Classification Report (Precision, Recall, F1 per class)
* Confusion Matrix
* Training time

\---

## 📈 Results Summary

|Model|Validation Accuracy|Test Accuracy|
|-|-|-|
|KNN|\~97.1%|\~97.0%|
|SVM (Linear)|\~92.5%|\~92.3%|
|Random Forest|\~97.2%|\~97.0%|
|MLP|\~98.0%|\~97.9%|
|**CNN** ✅|**\~99.3%**|**\~99.2%**|

> ✅ \*\*CNN is recommended for production\*\* — highest accuracy, robust to spatial variations, scalable.

\---

## 🏗️ CNN Architecture

```
Input (28×28×1)
    ↓
Conv2D(32, 3×3, relu) → BatchNormalization
    ↓
Conv2D(64, 3×3, relu) → MaxPooling(2×2) → Dropout(0.25)
    ↓
Conv2D(128, 3×3, relu) → MaxPooling(2×2) → Dropout(0.25)
    ↓
Flatten
    ↓
Dense(256, relu) → Dropout(0.5)
    ↓
Dense(10, softmax)
    ↓
Output: 10 classes (digits 0–9)
```

**Optimizer:** Adam | **Loss:** Categorical Crossentropy | **Epochs:** 10–15

\---

## ⚠️ Challenges \& Solutions

### Challenge 1 — SVM training time on 60k samples

* **Problem:** RBF-kernel SVM is O(n²) — training on full dataset would take 30–60 minutes.
* **Solution:** Applied PCA (95% variance, \~154 components) before SVM. Switched to `LinearSVC` for speed. Training reduced to \~2 minutes.

### Challenge 2 — Overfitting in MLP

* **Problem:** Deep MLP on raw 784 features showed val/train accuracy gap.
* **Solution:** Added Dropout layers (0.25 and 0.5), reduced hidden units, used early stopping.

### Challenge 3 — Digit confusion (3↔8, 4↔9)

* **Problem:** Visually similar digit pairs caused higher misclassification rates.
* **Solution:** Analyzed per-class F1 in classification report and confusion matrix. CNN's spatial feature extraction significantly reduced these errors.

### Challenge 4 — Class imbalance awareness

* **Problem:** Slight variation in class sizes (5421–6742 samples).
* **Solution:** Used `stratify=y` in `train\_test\_split` to maintain proportions across splits.

### Challenge 5 — KNN prediction speed

* **Problem:** KNN on 60k training samples is slow at inference time.
* **Solution:** Used PCA-reduced features + `algorithm='ball\_tree'` + subsampled training set (10k).

\---

## 🚀 How to Run (Quick Start)

```python
# 1. Load data
(X\_train, y\_train), (X\_test, y\_test) = tf.keras.datasets.mnist.load\_data()

# 2. Normalize
X\_train = X\_train.astype('float32') / 255.0
X\_test  = X\_test.astype('float32')  / 255.0

# 3. Load saved CNN model and predict
from tensorflow.keras.models import load\_model
import numpy as np

model = load\_model('models/cnn\_mnist\_final.h5')
img = X\_test\[0].reshape(1, 28, 28, 1)
prediction = np.argmax(model.predict(img))
print(f"Predicted digit: {prediction}")
```

\---

## 💡 Key Learnings

* CNN outperforms all traditional ML models on image data due to its ability to learn **spatial hierarchies** of features
* **PCA** is a powerful preprocessing step — reduces noise and speeds up traditional ML significantly
* **Batch Normalization** stabilizes training and allows higher learning rates
* Even a well-balanced dataset like MNIST benefits from **stratified splitting**
* `LinearSVC` is a practical production choice when speed matters more than marginal accuracy gains over `SVC(kernel='rbf')`

\---

## 📚 References

* [MNIST Dataset — Yann LeCun](http://yann.lecun.com/exdb/mnist/)
* [TensorFlow Keras Docs](https://www.tensorflow.org/api_docs/python/tf/keras)
* [Scikit-learn Documentation](https://scikit-learn.org/stable/)
* [Deep Learning with Python — François Chollet](https://www.manning.com/books/deep-learning-with-python)

\---

👤 Author
NANDHA KUMAR S K
---

* 📧 sknandhakumar1@gmail.com
 \*Submitted as part of the CDS Capstone Project — PRCP-1002\*

