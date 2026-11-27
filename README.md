# Short News Headline Classification Using TF-IDF and Pretrained Sentence Embeddings

Classifying short English news headlines into **World**, **Sports**, **Business**, or **Science and Technology**, and comparing a traditional lexical method with a pretrained sentence-embedding method.

> Course project for **Natural Language Processing** (Section A1, 2026–2027 first semester), College of Computer Science and Information Technology, Imam Abdulrahman Bin Faisal University.

---

## Research Question

**Which text representation method classifies short news headlines more effectively: TF-IDF features or pretrained sentence embeddings?**

Headlines carry very little context, so related topics can be hard to tell apart. This project tests whether pretrained semantic representations give an advantage over lexical features in that setting.

| | |
|---|---|
| **Input** | An unfamiliar short English news headline |
| **Output** | World, Sports, Business, or Science and Technology |
| **Example** | `"Team wins championship after dramatic final"` → **Sports** |

---

## Dataset

**AG News**, original CSV release ([download](https://s3.amazonaws.com/fast-ai-nlp/ag_news_csv.tgz)). Only the **title** field is used; descriptions are excluded.

**Preprocessing**
- Removed empty titles and normalized whitespace
- Removed duplicate titles (after case-folding) and titles with conflicting labels
- Removed any training title that also appears in the test set
- Split the cleaned training data 90/10 into train and development sets (stratified, `SEED = 42`)

| Category | Train | Dev | Test |
|---|---:|---:|---:|
| World | 25,699 | 2,856 | 1,895 |
| Sports | 26,028 | 2,892 | 1,887 |
| Business | 24,922 | 2,769 | 1,883 |
| Science and Technology | 24,394 | 2,710 | 1,891 |
| **Total** | **101,043** | **11,227** | **7,556** |

---

## Methods

| Method | Text representation | Classifier |
|---|---|---|
| **1. Traditional** | TF-IDF, unigrams + bigrams, 30k features, English stop words removed | Logistic Regression (C = 1.0) |
| **2. Pretrained** | [`all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) sentence embeddings (384-d, not fine-tuned) | Logistic Regression (C = 0.5) |

For both methods, `C` was chosen from {0.5, 1.0} by **development-set macro F1**. The test set was used only once, for the final comparison.

---

## Results

**Full held-out test set (7,556 headlines)**

| Method | Accuracy | Macro F1 |
|---|---:|---:|
| **TF-IDF + Logistic Regression** | **0.8695** | **0.8690** |
| MiniLM + Logistic Regression | 0.8347 | 0.8344 |

**Short headlines (8 words or fewer, n = 6,156)**

| Method | Accuracy | Macro F1 |
|---|---:|---:|
| **TF-IDF + Logistic Regression** | **0.8624** | **0.8619** |
| MiniLM + Logistic Regression | 0.8265 | 0.8265 |

**Finding:** in this setup, TF-IDF outperformed frozen MiniLM embeddings by about 3.5 points on both metrics, including on short headlines. Short headlines often contain distinctive topic words and word pairs that TF-IDF n-grams capture directly. The largest gap was in the **Business** class (F1 0.84 vs 0.78).

**Example errors**

| Headline | True | Predicted |
|---|---|---|
| Loosing the War on Terrorism | Sci/Tech | World (both models) |
| Card fraud unit nets 36,000 cards | Sci/Tech | Business (MiniLM) |
| IBM to hire even more new workers | Sci/Tech | Business (MiniLM) |

---

## How to Run

The notebook was developed and tested in **Google Colab**.

1. Open `Group2_NLP_News_ClassificationFWO_2.ipynb` in Google Colab.
2. Select **Runtime → Run all**. A GPU (T4) speeds up embedding but is not required.
3. The AG News data and the MiniLM model download automatically; no manual files are needed.

To run locally instead:

```bash
pip install -r requirements.txt
jupyter notebook Group2_NLP_News_ClassificationFWO_2.ipynb
```

### Try it

The **Try it** section classifies a new headline **without retraining**:

```python
predict_headline("Team wins championship after dramatic final", method=1)  # -> 'Sports'
predict_headline("   ", method=1)  # -> 'Please enter a news headline.'
```

Use `method=1` for TF-IDF or `method=2` for MiniLM.

---

## Repository Structure

```
├── Group2_NLP_News_ClassificationFWO_2.ipynb   # main notebook (Setup, Data, Methods, Results, Try it, Sources)
├── requirements.txt                           # package versions
└── README.md
```

---

## Limitations

- Results apply to this dataset, label set, preprocessing pipeline, and configuration; they do not show that TF-IDF is better in general.
- Some AG News labels appear noisy (for example, "Loosing the War on Terrorism" is labelled Science and Technology).
- MiniLM was used as a frozen encoder; fine-tuning was outside the project scope.
- Only titles were used, and only two `C` values were compared.

---

## Team

- Eman Alnajem
- Hadeel Alqahtani
- Wedad Alhussaini
- Amal Salman Almirsal

---

## References

1. X. Zhang, J. Zhao, and Y. LeCun, "Character-level Convolutional Networks for Text Classification," *NeurIPS*, 2015.
2. N. Reimers and I. Gurevych, "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks," *EMNLP-IJCNLP*, 2019.
3. A. Genkin, D. D. Lewis, and D. Madigan, "Large-Scale Bayesian Logistic Regression for Text Categorization," *Technometrics*, 49(3), 2007.
4. J. Wang, Z. Wang, D. Zhang, and J. Yan, "Combining Knowledge with Deep Convolutional Neural Networks for Short Text Classification," *IJCAI*, 2017.

**Tools and resources:** AG News dataset, scikit-learn, Sentence Transformers, pandas, NumPy, Matplotlib. ChatGPT was used to help with report wording and code troubleshooting.
