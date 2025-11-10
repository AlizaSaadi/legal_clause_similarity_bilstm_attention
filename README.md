#  Legal Clause Similarity – BiLSTM and Attention Models

This repository implements **Deep Learning architectures for detecting semantic similarity between legal clauses**.  
The project compares a baseline **BiLSTM Siamese Network** and an **Attention-based BiLSTM encoder** on the [Legal Clause Dataset](https://www.kaggle.com/datasets/bahushruth/legalclausedataset).

---

##  Dataset

The dataset consists of multiple CSV files, each representing a **category of legal clauses** (e.g., `acceleration.csv`, `access-to-information.csv`, etc.).  
Each file contains several textual clauses from that legal category.

- Total clauses: **150,881**  
- Total categories (labels): **395**  
- Generated pairs: **217,105**  
  - Positive pairs: 197,105  
  - Negative pairs: 20,000  

Dataset link: [Kaggle - Legal Clause Dataset](https://www.kaggle.com/datasets/bahushruth/legalclausedataset)

---

##  Experimental Setup

| Parameter | Value |
|------------|--------|
| Vocabulary Size | 40,000 |
| Sequence Length | 150 |
| Embedding Dimension | 128 |
| Batch Size | 64 |
| Epochs | 8 |
| Optimizer | Adam (lr = 1e-3) |
| Validation Split | 0.1 |
| Loss Function | Binary Crossentropy |

---

##  Model Architectures

###  Model A – BiLSTM Siamese Encoder
- Embedding layer with `mask_zero=True`
- Bidirectional LSTM (`128` units)
- GlobalMaxPooling and Dropout
- Dense layers for similarity scoring  
**Total Parameters:** 5.45M  

###  Model B – BiLSTM + Attention Encoder
- Same as Model A but adds a **custom Attention layer** to focus on key tokens.
**Total Parameters:** 5.46M  

---

##  Results

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|--------|-----------|------------|---------|-----------|----------|
| BiLSTM | 0.9985 | 0.9983 | 1.0000 | 0.9991 | 0.9996 |
| BiLSTM + Attention | 0.9965 | 0.9962 | 1.0000 | 0.9981 | 0.9977 |

Both models achieved near-perfect classification performance.  
The **Attention-based encoder** provided more interpretability, while the **BiLSTM baseline** achieved slightly higher accuracy.

---

##  Example Predictions

Examples of correctly predicted *similar* legal clauses:

1. **Representations and Warranties** – clauses describing legal guarantees at contract execution.  
2. **Waiver of Past Defaults** – clauses defining conditions for waiving previous defaults.  
3. **Release** – conditions under which benefits are withheld until release.  
4. **Person Definition** – identical meaning, expressed differently.  
5. **Resignation** – same concept, different contexts (manager vs member).  
6. **Notice of Termination** – similar communication requirements.

---

##  Evaluation Metrics
- **Accuracy:** Overall correctness of predictions  
- **Precision:** Fraction of predicted similar clauses that are truly similar  
- **Recall:** Fraction of true similar clauses correctly identified  
- **F1-Score:** Harmonic mean of precision and recall  
- **ROC-AUC:** Model’s ability to rank positive and negative pairs  

---

##  How to Run

1. **Clone the repo**
   ```bash
   git clone https://github.com/<your-username>/legal-clause-similarity-bilstm-attention.git
   cd legal-clause-similarity-bilstm-attention
