# Multimodal Gold Futures Price Forecasting

**Final Capstone Project — Deep Learning Course, IASBS**

This project explores one-step-ahead gold futures closing-price regression by combining historical market data with daily financial-news headlines. It was developed as the final capstone project for the Deep Learning course at the Institute for Advanced Studies in Basic Sciences (IASBS).

The repository contains two experimental multimodal architectures. Both use a BERT-based text encoder and bidirectional cross-modal attention, but differ in how they represent and fuse temporal information and whether they use an auxiliary contrastive objective.

## Data and Task

- **Market data:** Daily OHLCV (Open, High, Low, Close, Volume) observations for COMEX gold futures (`GC=F`), retrieved through `yfinance`.
- **News data:** The [*Top-25 World News 2018–2023* dataset](https://www.kaggle.com/datasets/suruchiarora/top-25-world-news-2018-2023) (`WorldNewsData.csv`), providing up to 25 headlines per date.
- **Alignment:** Market and news records are joined by date using an inner join, retaining dates available in both sources.
- **Prediction target:** The closing price of the next aligned observation.

The first notebook constructs 10-step sliding windows from the five OHLCV features and the corresponding daily headline sets. It holds out the final nine months as test data and fits the feature scalers on the pre-test portion.

## Model Variants

### Variant 1 — Sequence-Level Dual-Stream Fusion

*Notebook: `First Approach.ipynb`*

This variant preserves the temporal dimension in both modalities and performs cross-modal fusion at each time step.

1. **News stream:** `bert-base-uncased` encodes each headline using its `[CLS]` representation. An 8-head self-attention layer models interactions among the headlines for each day; masked mean pooling and a linear projection produce a 256-dimensional daily representation.
2. **Numerical stream:** A residual MLP maps each five-feature OHLCV observation to 256 dimensions using a two-layer projection, ReLU, dropout, residual connection, and LayerNorm.
3. **Cross-modal fusion:** Two attention directions allow the numerical stream to attend to news and the news stream to attend to numerical features. Learned temporal embeddings are added, and the attended streams are concatenated and projected back to the shared dimension.
4. **Temporal prediction:** A two-layer unidirectional LSTM models the fused sequence. Its final time-step representation passes through a regression head to estimate the next closing price.

![Variant 1 architecture: sequence-level dual-stream fusion](assets/variant_1_framework.svg)

### Variant 2 — Dynamic Synergistic Attention with Contrastive Learning

*Notebook: `Second Approach.ipynb`*

This variant replaces sequence-level fusion with vector-level multimodal fusion and adds a contrastive learning branch during training.

1. **News stream:** BERT produces headline embeddings, which are combined through attention-based masked aggregation and projected to a 256-dimensional representation.
2. **Numerical stream:** A one-layer unidirectional LSTM encodes the OHLCV history. Its final hidden state is normalized, regularized with dropout, and projected to 256 dimensions.
3. **Cross-modal fusion:** Bidirectional multi-head attention is applied between the two modality vectors. Residual connections and LayerNorm are followed by concatenation and a fusion MLP. In this implementation, each modality is expanded to a sequence of length one before cross-attention; this is vector-level rather than time-step-level fusion.
4. **Prediction and contrastive branches:** The fused representation feeds an MLP regression head and a separate contrastive projection head. The latter projects and L2-normalizes the fused features for a custom NT-Xent-style temporal contrastive loss.
5. **Joint training objective:** MSE regression loss and contrastive loss are combined with cosine-scheduled weights. The default schedule shifts the contrastive weight from 0.9 toward 0.1 and the regression weight from 0.1 toward 0.9 over the first half of training. Validation uses the supervised regression loss only; the contrastive branch is not needed for inference.

![Variant 2 architecture: contrastive-learning-enhanced multimodal fusion](assets/variant_2_framework.svg)

**Implementation note:** The contrastive loss defines neighboring positions within a batch as symmetric positive pairs and other non-self pairs as negatives. Its temporal interpretation therefore depends on preserving chronological adjacency when batches are formed.

> **Naming note:** Both notebooks use the class name `DSA`, but expand it differently: **Dual Stream Attention** in Variant 1 and **Dynamic Synergistic Attention** in Variant 2. They are separate experimental implementations.

## Repository Structure

```text
.
├── First Approach.ipynb
├── Second Approach.ipynb
├── assets/
│   ├── variant_1_framework.svg
│   └── variant_2_framework.svg
├── LICENSE
└── README.md
```

## Setup and Usage

Install the main dependencies:

```bash
pip install torch transformers yfinance pandas numpy scikit-learn matplotlib seaborn tqdm joblib
```

1. Download `WorldNewsData.csv` from the *Top-25 World News 2018–2023* dataset.
2. In Kaggle, add the dataset to the notebook environment. The notebooks expect it at:
   `/kaggle/input/top-25-world-news-2018-2023/WorldNewsData.csv`.
   For local execution, update the corresponding path in the data-loading cell.
3. Open either notebook in Jupyter or Kaggle and execute its cells in order. Internet access is needed for `yfinance` data retrieval and for downloading `bert-base-uncased` on first use (unless the model is cached).

A CUDA-enabled GPU is recommended for BERT-based training, but the notebooks automatically fall back to CPU when CUDA is unavailable.

## Scope

These notebooks are course-project experiments rather than a packaged forecasting service or a trading system. The downloaded market-data range, model initialization, and runtime environment can affect results; reported notebook metrics should therefore be interpreted as experimental runs, not as evidence of a guaranteed trading advantage.

## License

This project is distributed under the MIT License. See [LICENSE](LICENSE).
