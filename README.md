# ML Models from Scratch (NumPy + PyTorch)

Implementation of core Machine Learning and Deep Learning algorithms from scratch using:

- NumPy
- PyTorch

This project includes:

- CNN
- Transformer
- SVM
- PCA
- K-Means Clustering
- Hierarchical Clustering

along with evaluation and benchmarking pipelines.

---

# Project Structure

```bash
ml-models-from-scratch/
│
├── README.md
├── requirements.txt
│
├── data/
│   ├── classification/
│   ├── clustering/
│   └── vision/
│
├── models/
│   ├── cnn/
│   │   ├── cnn.py
│   │   ├── layers.py
│   │   └── train_cnn.py
│   │
│   ├── transformer/
│   │   ├── transformer.py
│   │   ├── attention.py
│   │   └── train_transformer.py
│   │
│   ├── svm/
│   │   └── svm.py
│   │
│   ├── pca/
│   │   └── pca.py
│   │
│   └── clustering/
│       ├── kmeans.py
│       └── hierarchical.py
│
├── evaluation/
│   ├── metrics.py
│   ├── confusion_matrix.py
│   └── benchmark.py
│
├── notebooks/
│   └── experiments.ipynb
│
└── outputs/
    ├── plots/
    └── checkpoints/
```

---

# Features

## CNN

- Convolution layers
- Pooling layers
- Fully connected layers
- Image classification using PyTorch

---

## Transformer

- Multi-head attention
- Token embeddings
- Self-attention mechanism
- Transformer encoder architecture

---

## SVM

- Linear Support Vector Machine
- Hinge loss optimization
- Gradient descent training

---

## PCA

- Eigen decomposition
- Dimensionality reduction
- Principal component extraction

---

## Clustering

### K-Means

- Random centroid initialization
- Iterative cluster optimization
- Euclidean distance metric

### Hierarchical Clustering

- Agglomerative clustering
- Dendrogram-based grouping

---

# Setup

## Create Virtual Environment

```bash
python -m venv .venv
```

---

## Activate Environment

### Windows

```bash
.venv\Scripts\activate
```

### Linux / Mac

```bash
source .venv/bin/activate
```

---

# Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Training

## CNN Training

```bash
python models/cnn/train_cnn.py
```

---

## Transformer Training

```bash
python models/transformer/train_transformer.py
```

---

# Evaluation

```bash
python evaluation/benchmark.py
```

---

# Metrics

Implemented metrics:

- Accuracy
- F1 Score
- Confusion Matrix
- Clustering Inertia

---

# Outputs

## Checkpoints

Stores trained model weights.

```bash
outputs/checkpoints/
```

---

## Plots

Stores evaluation plots and visualizations.

```bash
outputs/plots/
```

---

# Technologies Used

| Component | Technology |
|---|---|
| Deep Learning | PyTorch |
| Numerical Computing | NumPy |
| ML Utilities | Scikit-learn |
| Visualization | Matplotlib |
| Experimentation | Jupyter Notebook |

---
