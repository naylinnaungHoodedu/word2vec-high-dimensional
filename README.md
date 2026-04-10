# 📐 High-Dimensional Word2Vec — Scaling Skip-Gram to 4096 Dimensions

<div align="center">

**Custom PyTorch Skip-Gram Word2Vec: From 300 to 4096 Dimensions**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

---

## Overview

This repository presents a from-scratch implementation of **Skip-Gram Word2Vec** in PyTorch, scaling embedding dimensionality from 300 to **4,096 dimensions** and measuring the impact on semantic quality. The 4096-dim model achieves a **186% improvement** in cosine similarity on technical vocabulary and successfully solves the classic word analogy `king − man + woman = queen`.

### Headline Results

| Metric | 300-dim | 4096-dim | Improvement |
|:-------|:--------|:---------|:------------|
| Word Analogy (king−man+woman) | ❌ Failed | ✅ `queen` at rank 2 | — |
| 5-Fold CV Pearson (SimLex-999) | 0.1144 | **0.6673** | +483% |
| Cosine: king–prince | 0.3027 | **0.4616** | +52% |
| Cosine: queen–princess | 0.3536 | **0.6198** | +75% |
| Cosine: france–paris | 0.2751 | **0.6080** | +121% |
| Cosine: computer–mainframe | 0.2400 | **0.6856** | +186% |

---

## Architecture

```
SkipGramModel(
    target_embeddings:  Embedding(vocab_size, dim)    # Xavier initialized
    context_embeddings: Embedding(vocab_size, dim)    # Xavier initialized
    loss: Negative Sampling (log-sigmoid)
)
```

### Training Configurations

| Parameter | 300-dim | 4096-dim |
|:----------|:--------|:---------|
| **GPU** | RTX 4080 Laptop (12GB) | NVIDIA A100-SXM4 (80GB) |
| Corpus | WikiText-103 | WikiText-103 |
| Vocabulary | 50,000 tokens | 63,301 tokens |
| Parameters | ~30M | **518.6M** |
| Batch Size | 512 | 8,192 |
| Negative Samples | 10 | 30 |
| Epochs | 10 | 5 |
| Learning Rate | 0.001 (Adam) | 0.0003 (AdamW) |
| Mixed Precision | No | **Yes (AMP)** |
| Gradient Clipping | No | **0.5** |
| Gradient Accumulation | 1 | **4 steps** |
| Peak VRAM | ~6 GB | **19.1 GB** |

### Stability Engineering (4096-dim)

Training at 518M parameters required significant stability work:
- **Xavier uniform initialization** to prevent vanishing/exploding gradients
- **Automatic Mixed Precision (AMP)** with GradScaler for memory efficiency
- **Gradient clipping** at max_norm=0.5 to prevent loss divergence
- **Gradient accumulation** (4 steps) to achieve effective batch size of 32,768
- **AdamW optimizer** with decoupled weight decay

---

## Evaluation Suite

### Word Analogy: `king − man + woman = ?`

| Model | Top-5 Results |
|:------|:-------------|
| 300-dim | `1490, prot, archeology, kamehameha, bavaria` |
| 4096-dim | `consort, **queen**, duchess, isabella, empress` |

### Distance Measurements (14 Word Pairs × 8 Categories)

| Category | Word Pair | 300-dim | 4096-dim |
|:---------|:----------|:--------|:---------|
| Royalty | king–prince | 0.303 | **0.462** |
| Royalty | queen–princess | 0.354 | **0.620** |
| Geography | france–paris | 0.275 | **0.608** |
| Technology | computer–mainframe | 0.240 | **0.686** |
| Animals | cat–dog | 0.291 | **0.497** |
| Professions | doctor–hospital | 0.207 | **0.459** |
| Emotions | happy–sad | 0.235 | **0.377** |
| Science | physics–chemistry | 0.280 | **0.491** |

### 5-Fold Cross-Validation

| Model | Mean Pearson ρ | Std |
|:------|:--------------|:----|
| 300-dim | 0.1144 | ±0.1867 |
| 4096-dim | **0.6673** | ±0.2196 |

---

## Notebooks

| # | Notebook | Description |
|:--|:---------|:------------|
| 01 | [`01_word2vec_300dim.ipynb`](notebooks/01_word2vec_300dim.ipynb) | 300-dim baseline: training, t-SNE/UMAP visualization, evaluation |
| 02 | [`02_word2vec_4096dim.ipynb`](notebooks/02_word2vec_4096dim.ipynb) | 4096-dim stable training on A100, comprehensive evaluation |
| 03 | [`03_comparative_analysis.ipynb`](notebooks/03_comparative_analysis.ipynb) | Head-to-head comparison: distance metrics, analogies, 5-fold CV |

---

## Quickstart

```bash
pip install -r requirements.txt
jupyter notebook notebooks/03_comparative_analysis.ipynb
```

> **Note:** The 300-dim model trains in ~30 minutes on RTX 4080. The 4096-dim model requires an A100 or equivalent GPU with 20+ GB VRAM and takes ~4 hours.

---

## Key Findings

1. **Dimensionality matters:** The 300→4096 scaling produces dramatically better semantic representations, not just marginal gains.

2. **Stability is non-trivial:** Naive scaling to 518M parameters causes immediate loss divergence (`Loss=inf`). The combination of Xavier init + AMP + gradient clipping + AdamW is necessary for convergence.

3. **Corpus coverage is critical:** The 300-dim model trained on a subsampled corpus (200K of 1M+ sentences) shows near-random analogy performance, confirming that both dimensionality *and* data volume drive quality.

4. **4096-dim captures nuance:** The high-dimensional model correctly clusters semantic families (royalty, geography, professions) with strong inter-cluster separation.

---

## Citation

```bibtex
@misc{aung2026word2vec-highdim,
  author = {Nay Linn Aung and Naga Venkata Kolli},
  title  = {High-Dimensional Word2Vec: Scaling Skip-Gram Embeddings to 4096 Dimensions},
  year   = {2026},
  url    = {https://github.com/naylinnaungHoodedu/word2vec-high-dimensional}
}
```

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
