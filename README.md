# Multimodal Gold Futures Price Forecasting

**Final Capstone Project — Deep Learning Course, IASBS**

This project explores next-observation gold futures closing-price prediction by combining historical market data with daily financial-news headlines. Developed as the final capstone project for the Deep Learning course at the Institute for Advanced Studies in Basic Sciences (IASBS), it includes two experimental multimodal architectures.

## Data and Task

- **Market data:** Daily OHLCV (Open, High, Low, Close, Volume) observations for COMEX gold futures (`GC=F`), retrieved using `yfinance`.
- **News data:** [Top-25 World News 2018–2023](https://www.kaggle.com/datasets/suruchiarora/top-25-world-news-2018-2023), containing up to 25 headlines per date.
- **Alignment:** Market and news records are joined by date, retaining dates available in both sources.
- **Prediction target:** The closing price of the next aligned observation.

Each sample combines a lookback window of OHLCV observations with the corresponding daily headlines. The forecasting task can be summarized as:

$$
\hat{c}_{t+1}=f_{\theta}\!\left(X_{t-L+1:t},\,H_{t-L+1:t}\right),
\qquad
\mathcal{L}_{\mathrm{MSE}}=\frac{1}{B}\sum_{i=1}^{B}(c_i-\hat{c}_i)^2,
$$

where $X$ and $H$ denote the numerical and news inputs, $L$ is the lookback length, and $B$ is the batch size.

## Model Variants

### Variant 1 — Sequence-Level Dual-Stream Fusion

*Notebook: `First Approach.ipynb` · DSA: Dual Stream Attention*

The first variant keeps the temporal dimension in both modalities and fuses them at each time step.

- **News stream:** `bert-base-uncased` encodes individual headlines. An 8-head self-attention layer models interactions among each day's headlines; masked mean pooling produces a daily representation.
- **Numerical stream:** A residual MLP projects the five OHLCV features at each time step into the shared representation space.
- **Fusion and prediction:** Learned temporal embeddings are added to both streams. Bidirectional cross-attention lets the numerical stream attend to news and the news stream attend to numerical features. The fused sequence is processed by a two-layer LSTM and a regression head.

![Variant 1 architecture: sequence-level dual-stream fusion](assets/variant_1_framework.png)

This variant is trained with the supervised MSE objective, $\mathcal{L}=\mathcal{L}_{\mathrm{MSE}}$.

### Variant 2 — Vector-Level Fusion with Contrastive Learning

*Notebook: `Second Approach.ipynb` · DSA: Dynamic Synergistic Attention*

The second variant first summarizes each modality into a vector, then applies cross-modal fusion. It also introduces an auxiliary contrastive objective during training.

- **News stream:** BERT headline embeddings are aggregated with an attention-based, masked mechanism and projected into a shared representation.
- **Numerical stream:** An LSTM encodes the OHLCV history into a numerical representation.
- **Fusion and prediction:** Bidirectional cross-attention operates between the two modality vectors. Residual connections, normalization, and a fusion MLP produce the joint representation, which feeds the closing-price regression head.
- **Contrastive branch:** A separate projection head maps the fused representation to normalized embeddings. Neighboring samples in a chronologically ordered batch form positive pairs; other non-self pairs act as negatives.

![Variant 2 architecture: vector-level multimodal fusion with contrastive learning](assets/variant_2_framework.png)

The training objective combines price prediction and contrastive learning:

$$
\mathcal{L}_{\mathrm{total}}=\beta_e\mathcal{L}_{\mathrm{MSE}}+\alpha_e\mathcal{L}_{\mathrm{con}}.
$$

The weights follow a cosine schedule during the first half of training: the contrastive weight decreases from 0.9 to 0.1, while the regression weight increases from 0.1 to 0.9. Validation and inference use the regression head only. Since positive pairs are defined by neighboring batch positions, chronological ordering must be preserved when forming batches.

## Repository Structure

```text
.
├── First Approach.ipynb
├── Second Approach.ipynb
├── assets/
│   ├── variant_1_framework.png
│   ├── variant_2_framework.png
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

1. Download `WorldNewsData.csv` from the [Top-25 World News 2018–2023 dataset](https://www.kaggle.com/datasets/suruchiarora/top-25-world-news-2018-2023).
2. In Kaggle, add the dataset to the notebook environment. The notebooks expect it at `/kaggle/input/top-25-world-news-2018-2023/WorldNewsData.csv`. For local execution, update the corresponding data path in the notebook.
3. Run either notebook sequentially in Jupyter or Kaggle. Internet access is required for retrieving market data and downloading `bert-base-uncased` on first use, unless the model is already cached.

A CUDA-enabled GPU is recommended for BERT-based training.

## Scope

These notebooks document course-project experiments, not a packaged forecasting service or trading system. Results may vary with the retrieved data, model initialization, and execution environment.

## License

This project is distributed under the MIT License. See [LICENSE](LICENSE).
