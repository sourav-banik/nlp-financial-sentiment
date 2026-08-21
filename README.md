# NLP Financial Sentiment Analysis

A Natural Language Processing project for classifying financial text as **positive**, **negative**, or **neutral**.

The project compares a traditional statistical classifier using **Multinomial Naive Bayes** with a deep-learning classifier using an **LSTM neural network** implemented with TensorFlow/Keras.

## Project Overview

Financial markets generate large amounts of unstructured text through news articles, company announcements, economic reports, and regulatory disclosures. This project explores how NLP-based sentiment analysis can classify that financial language automatically.

The project:

- Processes the Financial PhraseBank dataset.
- Builds a Multinomial Naive Bayes classifier.
- Builds an LSTM-based TensorFlow/Keras classifier.
- Evaluates model performance with classification metrics.
- Compares statistical and deep-learning approaches.
- Includes a saved Keras model for reuse.

## Dataset

The project uses **Financial PhraseBank v1.0**, a financial sentiment dataset containing approximately 4,840 English-language financial-news sentences labeled as:

- Positive
- Negative
- Neutral

The repository includes four versions of the data based on annotator agreement:

```text
Sentences_50Agree.txt
Sentences_66Agree.txt
Sentences_75Agree.txt
Sentences_AllAgree.txt
```

The notebook combines these files and records the available annotator-agreement level as a confidence value.

## Models

### Multinomial Naive Bayes

The statistical model uses:

- `CountVectorizer`
- `train_test_split`
- `MultinomialNB`
- scikit-learn evaluation metrics

This provides a fast baseline for financial text classification.

### LSTM Neural Network

The deep-learning model uses:

- TensorFlow/Keras
- Tokenization
- Sequence padding
- Embedding layers
- LSTM layers
- Dense classification layers
- Model checkpoints

The LSTM model is designed to capture word order and contextual relationships within financial text.

## Repository Structure

```text
nlp-financial-sentiment/
└── CM3060/
    └── midterm/
        ├── FinancialPhraseBank-v1.0/
        │   ├── Sentences_50Agree.txt
        │   ├── Sentences_66Agree.txt
        │   ├── Sentences_75Agree.txt
        │   └── Sentences_AllAgree.txt
        ├── financial-sentiment-analysis.ipynb
        ├── financial-sentiment-analysis.html
        ├── financial-sentiment-analysis.pdf
        ├── sentiment_model.keras
        ├── algo-types.png
        ├── nlp-finance-market.jpg
        └── nlp-ven-diagram.png
```

## Technologies

- Python
- Jupyter Notebook
- NumPy
- pandas
- Matplotlib
- Seaborn
- NLTK
- scikit-learn
- TensorFlow
- Keras

## Installation

Clone the repository:

```bash
git clone https://github.com/sourav-banik/nlp-financial-sentiment.git
cd nlp-financial-sentiment/CM3060/midterm
```

Create a virtual environment.

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Windows

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

The notebook metadata indicates it was run with **Python 3.12.5**, so Python 3.12 is a good choice for reproducing the environment.

## Running the Project

Start Jupyter Notebook:

```bash
jupyter notebook
```

Then open:

```text
financial-sentiment-analysis.ipynb
```

Or use JupyterLab:

```bash
jupyter lab
```

Run the notebook cells in order to reproduce preprocessing, training, prediction, and evaluation.

## Data Preprocessing

The notebook performs the following main steps:

1. Reads the Financial PhraseBank text files.
2. Extracts each phrase and sentiment label.
3. Tracks annotator agreement as confidence.
4. Combines the data into a pandas DataFrame.
5. Checks for duplicates and missing values.
6. Cleans and tokenizes the text.
7. Encodes sentiment labels numerically.
8. Splits the data into training and testing sets.

## Model Evaluation

The notebook compares the models using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrices
- Prediction comparisons

## Saved Model

The repository contains a trained Keras model:

```text
sentiment_model.keras
```

It can be loaded with:

```python
from tensorflow.keras.models import load_model

model = load_model("sentiment_model.keras")
```

To classify new text correctly, the same tokenizer and preprocessing steps used during training should also be reproduced.

## Possible Improvements

Potential extensions include:

- Using TF-IDF instead of raw word counts.
- Hyperparameter tuning.
- Bidirectional LSTM or GRU architectures.
- Pretrained word embeddings.
- Transformer models such as BERT or FinBERT.
- Larger financial training datasets.
- Better handling of out-of-vocabulary financial terms.
- Saving the tokenizer alongside the Keras model.
- Exposing the classifier through an API or web application.

## Course Context

This project was developed for:

**CM3060 - Natural Language Processing**

Project title:

**A Financial Sentiment Classifier Using Statistical and Embedding-based Language Models**

## Dataset Attribution

The Financial PhraseBank dataset was created for research on sentiment analysis in economic and financial text. Review the dataset's included license and attribution information before redistribution or commercial use.

## Author

**Sourav Banik**

GitHub: [sourav-banik](https://github.com/sourav-banik)
