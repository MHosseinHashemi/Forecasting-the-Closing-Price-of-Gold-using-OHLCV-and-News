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

### Forecasting Formulation

Let $X_{t-L+1:t}$ denote the OHLCV sequence and $\mathcal{H}_{t-L+1:t}$ the corresponding headline inputs over a lookback window of length $L$. Both model variants estimate the next aligned closing price and use MSE for supervised regression:

$$
\begin{aligned}
\hat{y}_{t+1} &= f_{\theta}\!\left(X_{t-L+1:t},\,\mathcal{H}_{t-L+1:t}\right),\\
\mathcal{L}_{\mathrm{MSE}} &= \frac{1}{N}\sum_{i=1}^{N}\left(y_i-\hat{y}_i\right)^2,
\end{aligned}
$$

where $y_i$ and $\hat y_i$ are the target and predicted closing prices, respectively, and $N$ is the batch size.

## Model Variants

### Variant 1 — Sequence-Level Dual-Stream Fusion

*Notebook: `First Approach.ipynb`*

This variant preserves the temporal dimension in both modalities and performs cross-modal fusion over the aligned sequences.

1. **News stream:** `bert-base-uncased` encodes each headline using its `[CLS]` representation. An 8-head self-attention layer models interactions among the headlines for each day; masked mean pooling and a linear projection produce a 256-dimensional daily representation.
2. **Numerical stream:** A residual MLP maps each five-feature OHLCV observation to 256 dimensions using a two-layer projection, ReLU, dropout, a projected residual connection, and LayerNorm.
3. **Cross-modal fusion:** Learned positional embeddings are added to both streams. Two multi-head attention operations allow numerical features to attend to news and news to attend to numerical features. Their outputs are concatenated, projected, and combined with a residual connection and LayerNorm.
4. **Temporal prediction:** A two-layer unidirectional LSTM models the fused sequence. Its final time-step representation passes through a regression head to estimate the next closing price.

![Variant 1 architecture: sequence-level dual-stream fusion](assets/variant_1_framework.svg)

The cross-modal operations use multi-head scaled dot-product attention. Let $N^p$ and $H^p$ be the numerical and headline sequences after adding learned positional embeddings. The attention and fusion steps are summarized as:

$$
\begin{aligned}
\operatorname{Attn}(Q,K,V) &= \operatorname{softmax}\!\left(\frac{QK^{\mathsf T}}{\sqrt{d_k}}\right)V,\\
C_{N\leftarrow H} &= \operatorname{MHA}(N^p,H^p,H^p),\quad
C_{H\leftarrow N}=\operatorname{MHA}(H^p,N^p,N^p),\\
Z &= \operatorname{LayerNorm}\!\left(\operatorname{Dropout}\!\left(W_f[C_{N\leftarrow H};C_{H\leftarrow N}]+b_f\right)+N^p+H^p\right).
\end{aligned}
$$

The fused sequence $Z$ is passed to the LSTM; its final time-step state is mapped to the closing-price estimate by the regression head.

This variant is trained only with the supervised MSE objective, $\mathcal{L}=\mathcal{L}_{\mathrm{MSE}}$.

### Variant 2 — Dynamic Synergistic Attention with Contrastive Learning

*Notebook: `Second Approach.ipynb`*

This variant replaces sequence-level fusion with vector-level multimodal fusion and adds a contrastive learning branch during training.

1. **News stream:** BERT produces headline embeddings, which are combined through attention-based masked aggregation and projected to a 256-dimensional representation.
2. **Numerical stream:** A one-layer unidirectional LSTM encodes the OHLCV history. Its final hidden state is normalized, regularized with dropout, and projected to 256 dimensions.
3. **Cross-modal fusion:** Bidirectional multi-head attention is applied between the two modality vectors. Residual connections and LayerNorm are followed by concatenation and a fusion MLP. Each modality vector is temporarily expanded to a sequence of length one for the attention operation; this is vector-level rather than time-step-level fusion.
4. **Prediction and contrastive branches:** The fused representation feeds an MLP regression head and a separate contrastive projection head. The latter projects and L2-normalizes the fused features.
5. **Joint training objective:** MSE regression loss and a custom temporal NT-Xent-style contrastive loss are combined using cosine-scheduled weights. The contrastive branch is used during training only; validation and inference use the regression head.

![Variant 2 architecture: contrastive-learning-enhanced multimodal fusion](assets/variant_2_framework.svg)

Let $h$ and $n$ denote the headline and numerical vectors. The two attention directions, residual normalization, and fusion operation are:

$$
\begin{aligned}
h_a &= \operatorname{LayerNorm}\!\left(h+\operatorname{MHA}(h,n,n)\right),\\
n_a &= \operatorname{LayerNorm}\!\left(n+\operatorname{MHA}(n,h,h)\right),\\
z &= \operatorname{MLP}_{\mathrm{fusion}}([h_a;n_a]),\\
\hat y_{t+1} &= \operatorname{MLP}_{\mathrm{reg}}(z).
\end{aligned}
$$

**Temporal contrastive objective.** The projection head $g$ maps each fused vector $z_i$ to an L2-normalized representation $u_i$. With temperature $\tau=0.75$, similarity $s_{ij}$ is computed by cosine similarity scaled by $\tau$. For a batch of $B$ chronologically ordered samples, adjacent samples form symmetric positive pairs $\mathcal{P}$; all other off-diagonal pairs form the negative set $\mathcal{N}$. The implemented batchwise NT-Xent-style loss is:

$$
\begin{aligned}
u_i &= \frac{g(z_i)}{\lVert g(z_i)\rVert_2},\quad s_{ij}=\frac{u_i^{\mathsf T}u_j}{\tau},\\
\mathcal{P} &= \left\{(i,i+1),(i+1,i)\;\middle|\;i=1,\ldots,B-1\right\},\\
\mathcal{L}_{\mathrm{con}} &= -\frac{1}{|\mathcal{P}|}\sum_{(i,j)\in\mathcal{P}}
\log\frac{\exp(s_{ij})}
{\exp(s_{ij})+\displaystyle\sum_{(p,q)\in\mathcal{N}}\exp(s_{pq})}.
\end{aligned}
$$

In this implementation, the negative similarities are pooled across the batch and reused in each positive-pair denominator. This is the notebook's custom formulation rather than the standard per-anchor NT-Xent denominator.

**Dynamic loss weighting.** The training objective combines the contrastive and regression losses. With the notebook's defaults, the contrastive weight decays from $0.9$ to $0.1$ over the first half of training, while the regression weight increases correspondingly. Let $E_s=\lfloor 0.5E\rfloor$ be the transition duration and $r=e/E_s$; the cosine schedule is:

$$
\begin{aligned}
\mathcal{L}_{\mathrm{train}}(e) &= \alpha_e\mathcal{L}_{\mathrm{con}}+\beta_e\mathcal{L}_{\mathrm{MSE}},\\
\alpha_e &= 
\begin{cases}
0.1+0.8\,\dfrac{1+\cos(\pi r)}{2}, & e<E_s,\\[6pt]
0.1, & e\geq E_s,
\end{cases}
\qquad \beta_e=1-\alpha_e.
\end{aligned}
$$

Thus, the regression weight increases from $0.1$ to $0.9$. Validation uses MSE alone ($\alpha=0$, $\beta=1$), and the contrastive projection head is not required for inference.

**Implementation note:** The temporal interpretation of this contrastive objective depends on preserving chronological adjacency in each batch. The notebook's negative-pair assumption is an experimental design choice, not a general property of financial time series.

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
