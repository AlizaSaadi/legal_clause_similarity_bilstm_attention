# Legal Clause Similarity — BiLSTM & Attention Siamese Networks

[![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logoColor=white&logo=python)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat&logoColor=white&logo=tensorflow)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-D00000?style=flat&logoColor=white&logo=keras)](https://keras.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logoColor=white&logo=scikitlearn)](https://scikit-learn.org/)
[![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat&logoColor=white&logo=numpy)](https://numpy.org/)
[![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat&logoColor=white&logo=pandas)](https://pandas.pydata.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat&logoColor=white)](https://matplotlib.org/)

Deep learning project for detecting **semantic similarity between legal contract clauses**. Two Siamese encoder architectures — a plain **BiLSTM** and a **BiLSTM + Attention** variant — are trained and compared on the [Legal Clause Dataset](https://www.kaggle.com/datasets/bahushruth/legalclausedataset), a corpus of 150K+ clauses spanning 395 legal categories.

## How It Works

Each clause pair is tokenized and fed through a **shared encoder** (so both clauses in a pair use the same weights), and the resulting embeddings are compared to produce a similarity score.

```mermaid
flowchart LR
    A[Raw clause CSVs<br/>395 categories] --> B[Pair generation<br/>positive & negative pairs]
    B --> C[Tokenization &<br/>sequence padding]
    C --> D1[Clause A]
    C --> D2[Clause B]

    subgraph Shared Encoder
        D1 --> E1[Embedding]
        D2 --> E2[Embedding]
        E1 --> F1[Bidirectional LSTM]
        E2 --> F2[Bidirectional LSTM]
        F1 --> G1[Attention / GlobalMaxPool]
        F2 --> G2[Attention / GlobalMaxPool]
        G1 --> H1[Dropout]
        G2 --> H2[Dropout]
    end

    H1 --> I[Merge embeddings]
    H2 --> I
    I --> J[Dense layers]
    J --> K[Similarity score 0-1]
    K --> L[Evaluation:<br/>Accuracy / Precision / Recall / F1 / ROC-AUC]
```

Two encoder variants are trained with this same pipeline:

- **Model A — BiLSTM encoder:** `Embedding (mask_zero) → Bidirectional LSTM(128) → GlobalMaxPooling1D → Dropout`
- **Model B — BiLSTM + Attention encoder:** same as Model A, but replaces global max-pooling with a custom `AttentionLayer` so the model learns to weight the most informative tokens in each clause.

## Dataset

- Total clauses: **150,881**
- Legal categories (labels): **395**
- Generated pairs: **217,105** (197,105 positive / 20,000 negative)
- Source: [Kaggle — Legal Clause Dataset](https://www.kaggle.com/datasets/bahushruth/legalclausedataset)

## Experimental Setup

| Parameter | Value |
|---|---|
| Vocabulary size | 40,000 |
| Sequence length | 150 |
| Embedding dimension | 128 |
| Batch size | 128 |
| Epochs | 8 |
| Optimizer | Adam (lr = 1e-3) |
| Validation split | 0.1 |
| Loss function | Binary cross-entropy |

## Results

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| BiLSTM (Model A) | 0.9967 | 0.9964 | 1.0000 | 0.9982 | 0.9989 |
| BiLSTM + Attention (Model B) | 0.9965 | 0.9962 | 1.0000 | 0.9981 | 0.9977 |

Both encoders achieve near-perfect classification on held-out pairs. The attention variant adds interpretability (it highlights which tokens drove a similarity decision) at essentially no cost in accuracy.

**Example correctly-matched clause pairs:**
- *Representations and Warranties* — legal guarantees made at contract execution
- *Waiver of Past Defaults* — conditions for waiving previous defaults
- *Release* — conditions under which benefits are withheld until release
- *Notice of Termination* — similar communication requirements phrased differently

## Tech Stack

- Python, TensorFlow / Keras
- NumPy, Pandas
- scikit-learn (metrics)
- Matplotlib (plots)

## Installation

```bash
git clone https://github.com/AlizaSaadi/legal_clause_similarity_bilstm_attention.git
cd legal_clause_similarity_bilstm_attention
pip install tensorflow numpy pandas scikit-learn matplotlib
```

Download the [Legal Clause Dataset](https://www.kaggle.com/datasets/bahushruth/legalclausedataset) from Kaggle and place/unzip it as expected by the notebook's data-loading cells.

## Usage

Open and run either notebook top-to-bottom in Jupyter or Google Colab:

- `Legal_Clause_Similarity.ipynb` — initial implementation
- `Legal_Clause_Similarity_Updated.ipynb` — refined version with the custom attention layer and final evaluation

Each notebook builds the pair dataset, trains both encoder variants, and prints/plots the accuracy, precision, recall, F1, and ROC-AUC metrics shown above.

## Project Structure

```
.
├── Legal_Clause_Similarity.ipynb           # Initial BiLSTM / Siamese implementation
├── Legal_Clause_Similarity_Updated.ipynb   # Adds attention encoder + final results
├── Report.pdf                              # Write-up of methodology and findings
└── LICENSE
```

## License

MIT — see [LICENSE](LICENSE).
