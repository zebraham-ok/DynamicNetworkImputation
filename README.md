# Dynamic Network Link Imputation for Supply Chain Reconstruction

A PyTorch-based framework for imputing missing edges in dynamic supply chain networks, featuring multiple graph neural network architectures with temporal encoding capabilities.

## Overview

This repository contains the implementation of deep learning models for link prediction and edge imputation in dynamic networks, specifically designed for supply chain network reconstruction. The framework integrates Graph Convolutional Networks (GCN/GAT) with various temporal encoders (GRU, LSTM, TNA) to capture both structural and temporal patterns in evolving networks.

## Key Features

- **Multiple Model Architectures**: Seven deep learning models combining GCN/GAT with temporal encoders
- **Temporal Modeling**: Explicit handling of time-varying network structures
- **Bootstrap Evaluation**: Resampling-based evaluation framework for robust metric estimation
- **Fleiss' Kappa Consistency**: Agreement measurement for imputation results
- **Supply Chain Application**: Specialized dataset loader for company supply chain data (Neo4j-compatible)

## Supported Models

This framework implements seven deep learning models for dynamic network link imputation. The models primarily differ in their approach to temporal information encoding.

| Model | Abbr. | Temporal Encoding Method | Description |
|-------|-------|------------------------|-------------|
| **Node-GRU** | nodegru | Bidirectional GRU | GCN + Bi-GRU on node embedding sequences (Proposed) |
| **Node-LSTM** | nodelstm | Bidirectional LSTM | GCN + Bi-LSTM on node embedding sequences (Proposed) |
| **Window-GCN** | wgcn | Dual Embedding | Static + Temporal GCN with time-window aggregation |
| **EvolveGCN-H** | ecgn | Weight Evolution | RNN-evolving GCN weights over time |
| **Temp-SEAL** | tempseal | Temporal Decay | Subgraph extraction with time-decayed edge weights |
| **GAT-GRU** | gatgru | Attention + GRU | Graph Attention Network + Bidirectional GRU |
| **TNA** | grutna | Layer-wise Fusion | Temporal Neighbourhood Aggregation with stacked GCN+GRU |

**Note:** Node-GRU and Node-LSTM are proposed in this study. All models combine spatial graph encoding (GCN/GAT) with temporal encoding mechanisms.

## Requirements

- **Python**: 3.12.12
- **PyTorch**: 2.8.0+ (with CUDA 12.6 support)
- **PyTorch Geometric**: 2.7.0
- **PyG Extensions**: torch-scatter, torch-sparse, torch-cluster, torch-spline-conv, pyg-lib
- **neo4j**: 6.0.2 Neo4j Python driver

## Project Structure

```
opensoruce/
├── Models/
│   ├── wgcn.py              # Window-GCN: Dual static/temporal embeddings
│   ├── egcn.py              # EvolveGCN-H: Weight-evolving GCN
│   ├── nodegru.py           # Node-GRU: GCN + Bi-GRU (Proposed)
│   ├── nodelstm.py          # Node-LSTM: GCN + Bi-LSTM (Proposed)
│   ├── gatgru.py            # GAT-GRU: Graph Attention + Bi-GRU
│   ├── grutna.py            # TNA: Temporal Neighbourhood Aggregation
│   └── tempseal.py          # Temp-SEAL: Subgraph extraction with temporal decay
│
├── Data/
│   ├── __init__.py              # Package init
│   ├── company_dataset.py       # Neo4j-based supply chain dataset
│   ├── company_dataset_wgcn.py  # Window-GCN compatible dataset
│   ├── neo4j_SPLC.py            # Neo4j client for supply chain data
│   ├── secret_manager.py        # Credential management
│   └── stopped_neg_sample.csv   # Pre-defined negative samples
│
├── Training/
│   ├── train_wgcn.py            # Window-GCN training script
│   ├── train_bilstm.py          # Node-GRU/Node-LSTM training script
│   ├── train_egcn.py            # EvolveGCN-H training script
│   ├── train_tna.py             # TNA training script
│   └── train_dualseal.py        # Temp-SEAL training script
│
├── Bootstraps/
│   ├── bootstrap_wgcn.py        # Bootstrap evaluation for Window-GCN
│   ├── bootstrap_lstm.py        # Bootstrap evaluation for Node-GRU/LSTM
│   ├── bootstrap_egcn.py        # Bootstrap evaluation for EvolveGCN-H
│   ├── bootstrap_tna.py         # Bootstrap evaluation for TNA
│   └── bootstrap_seal.py        # Bootstrap evaluation for Temp-SEAL
│
├── Prediction/
│   ├── gru_predict.py           # Node-GRU model prediction script
│   └── wgcn_predict.py          # Window-GCN model prediction script
│
├── Evaluation/
│   ├── PrROC2.py                # ROC curve plotting with Fleiss' Kappa & EdgeBank baseline
│   ├── kappa.py                 # Fleiss' Kappa calculation and visualization
│   ├── RecallAgreeLstm.py       # Recall and agreement analysis for LSTM models
│   └── RecallAgreeSeal.py       # Recall and agreement analysis for SEAL models
│
├── .env                         # Environment variables
└── README.md                    # This file
```

Since most of the bootstrap_xx.py and xx_predict.py are similar and can be used through changing a import name, we just list some of them. Note that the company_dataset of wgcn is a bit different from others.

## Quick Start

### 1. Data Preparation

The framework expects data in Neo4j format with the following structure:
- **Nodes**: Company entities with pre-computed embeddings
- **Relationships**: Supply relationships with temporal information (year)

```python
from Data.company_dataset import create_dataloaders

# Create train/test dataloaders
static_data, train_loader, test_loader = create_dataloaders(
    negative_ratio=1,
    embedding_name="company_embedding",
    batch_size=32,
    train_ratio=0.8
)
```

### 2. Model Training

```python
from Models.nodegru import BiGRUImputation
from Training.train_bilstm import DynamicGraphTrainer

# Initialize model
model = BiGRUImputation(
    dynamic_data=static_data,
    static_hidden_dim=128,
    dynamic_hidden_dim=64,
    time_steps=list(range(2013, 2026))
)

# Train
trainer = DynamicGraphTrainer(
    model=model,
    train_loader=train_loader,
    test_loader=test_loader
)
trainer.train(epochs=50)
```

### 3. Bootstrap Evaluation

```python
from Bootstraps.bootstrap_wgcn import *

# Run bootstrap evaluation for consistency assessment
# This provides Fleiss' Kappa scores and confidence intervals
```

### 4. Post-Training Analysis

After training models with bootstrap sampling, analyze performance:

```bash
# ROC curve and model comparison
cd Evaluation
python PrROC2.py

# Fleiss' Kappa consistency analysis
python kappa.py

# Recall and agreement analysis
python RecallAgreeLstm.py
python RecallAgreeSeal.py
```

### 5. Specific Model Predictions

Predict supply chain relationships for specific company pairs:

```python
# Node-GRU predictions
python gru_predict.py

# Window-GCN model predictions
python wgcn_predict.py
```

## Evaluation Scripts

After training models, use these scripts for evaluation:

| Script | Purpose |
|--------|---------|
| `PrROC2.py` | ROC curve analysis for all models |
| `kappa.py` | Fleiss' Kappa consistency analysis |
| `RecallAgreeLstm.py` | Recall analysis for LSTM models |
| `RecallAgreeSeal.py` | Recall analysis for SEAL models |

Run evaluation:
```bash
cd Evaluation
python PrROC2.py
python kappa.py
python RecallAgreeLstm.py
python RecallAgreeSeal.py
```

## Prediction Scripts

| Script | Purpose |
|--------|---------|
| `gru_predict.py` | Predict supply chain relationships using Node-GRU model |
| `wgcn_predict.py` | Predict supply chain relationships using Window-GCN model |

```bash
cd Prediction
python gru_predict.py
python wgcn_predict.py
```

## Citation

If you use this code in your research, please cite:

```bibtex
@article{jin2024dynamic,
  title={Dynamic Network Link Imputation for Supply Chain Reconstruction: 
         A Comparative Evaluation and Empirical Validation},
  author={Jin, Bohan and Wang, Cong and Lin, Zezheng and Chen, Lihua and Hu, Huaqing},
  year={2026}
}
```

## License

This project is available for academic use. Please contact the authors for commercial licensing.
