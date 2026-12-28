# LiSA (A Transformer Architecture via Lightweight Sigmoid Attention for Graph Collaborative Filtering)

[![Framework: PyTorch](https://img.shields.io/badge/Framework-PyTorch-red.svg)](https://pytorch.org/)

This repository hosts the official implementation of our CIKM 2026 paper.

[Hyungjin Kim](https://scholar.google.com/citations?user=HrMSrN0AAAAJ), [Seokho Ahn](https://scholar.google.com/citations?user=EputdKkAAAAJ), Minhye Jeon, Sungbok Shin, and [Young-Duk Seo](https://mysid88.github.io/homepage/home), **A Transformer Architecture via Lightweight Sigmoid Attention for Graph Collaborative Filtering**, CIKM 2026 [[acm](https://dl.acm.org/doi/10.1145/3799682.3840887)]

## Introduction

**LiSA** uses **lightweight sigmoid attention** to score each observed user–item interaction independently. A gated residual connection combines attention-weighted messages with the original neighbor embeddings. LiSA learns only the user and item embeddings.

## Performance

Results reported in the paper and the corresponding dataset presets.

| Dataset | Recall@20 | NDCG@20 | α | β |
| --- | ---: | ---: | ---: | ---: |
| Ali-Display | 0.1270 | 0.0687 | 0.4 | 0.9 |
| Epinions | 0.0961 | 0.0598 | 0.1 | 0.8 |
| Amazon-Music | 0.3006 | 0.1780 | 0.2 | 0.8 |
| Amazon-CPA | 0.1402 | 0.0750 | 0.1 | 0.9 |
| Yelp2018 | 0.0837 | 0.0447 | 2.0 | 0.5 |

## Quick Start

### Setup

```bash
pip install -r requirements.txt
```

### Data

The five benchmark datasets are included in [data/](data/). For a new dataset, place `train.txt`, `valid.txt`, and `test.txt` in `data/<dataset>/`. Each line contains `user_id item_id` or `user_id item_id rating`. For rated data, LiSA keeps interactions with ratings of 4 or higher.

### Usage

Train and evaluate LiSA on Amazon-Music from the repository root.

```bash
python -u code/main.py --data=Amazon-Music
```

Use `--data` to select a dataset. You can override `--alpha` and `--beta` independently.

```bash
python -u code/main.py --data=Amazon-Music --alpha=0.5 --beta=0.9
```

### Key Parameters

| Parameter | Description | Default |
| --- | --- | --- |
| `--alpha` | Sigmoid sensitivity | Preset or 0.2 |
| `--beta` | Residual strength | Preset or 0.8 |
| `--layers` | Number of LiSA layers | 2 |
| `--hidden_dim` | Embedding dimension | 64 |
| `--learning_rate` | Adam learning rate | 0.1 |
| `--reg_lambda` | L2 regularization coefficient | 0.0001 |

## Acknowledgments

The research code was developed from [Rankformer](https://github.com/StupidThree/Rankformer)
by Chen et al. (WWW 2025).

## Citation

```bibtex
@InProceedings{kim2026lisa,
    author    = {Kim, Hyungjin and Ahn, Seokho and Jeon, Minhye and Shin, Sungbok and Seo, Young-Duk},
    title     = {A Transformer Architecture via Lightweight Sigmoid Attention for Graph Collaborative Filtering},
    booktitle = {Proceedings of the 35th ACM International Conference on Information and Knowledge Management},
    pages     = {2105--2115},
    month     = {November},
    year      = {2026},
    doi       = {10.1145/3799682.3840887}
}
```
