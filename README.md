# Multilingual Sentiment and Emotion Analysis

Emotion recognition with BiLSTM + GloVe, and multilingual sentiment analysis with mBERT.

| Task | Model | Classes | Languages | Accuracy |
|---|---|---|---|---|
| Emotion recognition | BiLSTM + GloVe (100d) | 6 | English | ~94% |
| Sentiment analysis | `bert-base-multilingual-cased` | 3 | English, Urdu, Hindi, Arabic, Spanish | ~54% |

> The two models solve different tasks on different datasets, so their scores are not a head-to-head comparison.

## Datasets

**Emotion:** [`dair-ai/emotion`](https://huggingface.co/datasets/dair-ai/emotion), labelled `sadness`, `joy`, `love`, `anger`, `fear`, `surprise`. The train, validation and test splits are merged into one dataset before preprocessing.

**Sentiment:** public multilingual tweet sentiment datasets and Roman Urdu sentiment datasets, mapped to `positive`, `negative`, `neutral`.

<!-- TODO: add the name and link of each multilingual dataset -->

## Pipeline

Preprocessing: lowercasing, removal of URLs, mentions, hashtags and extra whitespace, dropping empty samples, and text normalization.

**Emotion model**

```
text -> Keras tokenizer -> GloVe embedding -> SpatialDropout -> BiLSTM (128)
     -> GlobalMaxPooling -> Dense (ReLU) -> Softmax (6)
```

**Sentiment model**

```
text -> mBERT tokenizer -> bert-base-multilingual-cased -> classification head (3)
```

## Training configuration

| Parameter | BiLSTM + GloVe | mBERT |
|---|---|---|
| Max sequence length | 64 (pre-padding) | 128 |
| Vocabulary size | 20,000 | pretrained |
| Optimizer | Adam | HuggingFace `Trainer`, with weight decay |
| Learning rate | 1e-3 | 1e-5 |
| Batch size | 128 | 16 |
| Epochs | 12 | 3 |
| Loss | Sparse categorical cross-entropy | Cross-entropy |
| Callbacks | Early stopping, LR reduction | - |

GloVe vectors are fine-tuned during training. Out-of-vocabulary words are initialized to zero.

## Getting started

```bash
git clone https://github.com/<username>/<repo-name>.git
cd <repo-name>

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install tensorflow torch transformers accelerate datasets scikit-learn pandas numpy matplotlib seaborn
```

Download the 100-dimensional [GloVe vectors](https://nlp.stanford.edu/projects/glove/) and place the file in `data/`.

Then run the notebooks:

```bash
pip install notebook
jupyter notebook
```

## Project structure

```
.
├── data/                           # GloVe vectors and datasets (not tracked)
├── notebooks/
│   ├── emotion_bilstm_glove.ipynb
│   └── sentiment_mbert.ipynb
└── README.md
```

## Results

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| BiLSTM + GloVe | 94% | 93% | 94% | 94% |
| mBERT | 54% | 53% | 54% | 53% |

**Emotion model:** most errors are between `joy` and `love`. `surprise` has the lowest recall and is often predicted as `fear`.

**Sentiment model:** most errors involve the `neutral` class. Likely factors include language imbalance, differences between source datasets, and limited data for low-resource languages.

## Roadmap

- [ ] Larger and better balanced multilingual data
- [ ] Compare with XLM-RoBERTa, RoBERTa and DistilBERT
- [ ] Code-mixed text support
- [ ] Explainability
- [ ] Real-time inference
- [ ] Multimodal emotion recognition (text, speech, vision)

## Author

**Fatima Zahra**
Department of Computer Science, PIEAS, Islamabad
zarfatima27@gmail.com

## References

1. Bello et al., [A BERT Framework to Sentiment Analysis of Tweets](https://doi.org/10.3390/s23010506), *Sensors*, 2023.
2. Devlin et al., BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding, *NAACL-HLT*, 2019.
3. Pennington et al., GloVe: Global Vectors for Word Representation, *EMNLP*, 2014.
