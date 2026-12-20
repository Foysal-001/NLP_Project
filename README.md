# HumAID – Disaster Tweet Classification System

A Natural Language Processing (NLP) application that classifies disaster-related tweets into 10 humanitarian information categories using Machine Learning and Deep Learning models.

## Live Application

**Try the application:** https://nlpproject-g4rp7mywqyg3xepuzftiqy.streamlit.app/

The application allows users to enter a disaster-related tweet, select a trained classification model, and view the predicted humanitarian category with its confidence score and probability distribution.

## Project Overview

During natural disasters, people use social media to share urgent needs, report damage, request help, and communicate rescue information.

HumAID aims to identify useful humanitarian information from these posts through automatic text classification.

This project uses the **HumAID dataset** from QCRI and implements five classification models to categorize disaster-related tweets.

**Dataset:** [QCRI/HumAID-all on Hugging Face](https://huggingface.co/datasets/QCRI/HumAID-all)

## Humanitarian Categories

The system classifies tweets into the following 10 categories:

| No. | Category |
|---|---|
| 1 | Caution and Advice |
| 2 | Displaced People and Evacuations |
| 3 | Infrastructure and Utility Damage |
| 4 | Injured or Dead People |
| 5 | Missing or Found People |
| 6 | Not Humanitarian |
| 7 | Other Relevant Information |
| 8 | Requests or Urgent Needs |
| 9 | Rescue, Volunteering or Donation Effort |
| 10 | Sympathy and Support |

## Models Implemented

The application provides five trained models:

| Model | Type |
|---|---|
| Logistic Regression | Traditional Machine Learning |
| SimpleRNN | Deep Learning |
| Bidirectional SimpleRNN | Deep Learning |
| LSTM | Deep Learning |
| BiLSTM | Deep Learning |

### Machine Learning

**Logistic Regression**

- Uses TF-IDF features.
- Supports unigrams and bigrams.
- Uses a maximum of 5,000 features.
- Predicts the humanitarian category from the processed tweet.

### Deep Learning

**SimpleRNN, Bidirectional SimpleRNN, LSTM and BiLSTM**

- Use tokenized tweet sequences.
- Use a vocabulary limit of 10,000 words.
- Use a maximum sequence length of 43.
- Use trainable embedding layers.
- Produce probability scores for the 10 categories.

## Text Preprocessing

The project applies different preprocessing approaches for traditional Machine Learning and Deep Learning models.

### Common Tweet Cleaning

- Converts text to lowercase.
- Removes URLs and user mentions.
- Removes the RT marker.
- Removes unnecessary whitespace.
- Removes the hashtag symbol while preserving hashtag words.

### Machine Learning Preprocessing

- Expands contractions.
- Removes selected stopwords.
- Preserves important negative words such as "no", "not", and "nor".
- Tokenizes the text.
- Applies lemmatization.
- Converts the processed text into TF-IDF features.

### Deep Learning Preprocessing

- Converts tweets into numerical sequences using a saved tokenizer.
- Applies padding to maintain a fixed sequence length of 43.
- Uses the same tokenizer and label encoder that were saved during model development.

## Application Features

The Streamlit application includes:

- **Tweet Input:** Enter a disaster-related tweet for classification.
- **Model Selection:** Choose one of the five available models.
- **Category Prediction:** View the predicted humanitarian category.
- **Confidence Score:** View the model's confidence in its prediction.
- **Probability Distribution:** Compare the predicted probabilities across all 10 categories.
- **Analysis Details:** Review the original tweet and selected model.

## How the Application Works

```text
             User Input
                 |
                 v
          Select a Model
                 |
                 v
             app.py
                 |
                 v
       prediction_utils.py
                 |
                 v
          Clean the Tweet
                 |
                 v
       Model-specific Processing
                 |
          +------+------+
          |             |
          v             v
     TF-IDF          Tokenization
          |             |
          v             v
  Logistic Regression  RNN / LSTM Models
          |             |
          +------+------+
                 |
                 v
       Generate Probabilities
                 |
                 v
        Predict Category
                 |
                 v
       Calculate Confidence
                 |
                 v
        Display in Streamlit
```

## Project Structure

```text
NLP_Project/
│
├── app.py
├── prediction_utils.py
├── requirements.txt
├── README.md
│
├── Preprocessing/
│   ├── tokenizer.pkl
│   ├── label_encoder.pkl
│   └── tfidf_vectorizer.pkl
│
└── models/
    ├── LogisticRegression/
    │   └── logistic_regression.pkl
    │
    ├── SimpleRNN/
    │   └── simple_rnn_config_6.keras
    │
    ├── BiSimpleRNN/
    │   └── bisimple_rnn_config_4.keras
    │
    ├── LSTM/
    │   └── lstm_model.keras
    │
    └── BiLSTM/
        └── bilstm_model.keras
```

## Main Python Files

### `app.py`

Contains the Streamlit user interface. It handles tweet input, model selection, prediction results, confidence scores, and probability visualizations.

### `prediction_utils.py`

Contains the preprocessing and prediction functions.

Its main responsibilities include:

- Cleaning tweet text.
- Applying Machine Learning preprocessing.
- Loading saved preprocessing objects.
- Loading trained classification models.
- Generating predictions through `predict_tweet()`.

### `requirements.txt`

Contains the Python dependencies required to run the application.

## Technologies Used

- Python
- TensorFlow / Keras
- Scikit-learn
- NLTK
- NumPy
- Pandas
- Joblib
- Streamlit
- Google Colab
- Git and GitHub

## Model Training

The model development and training experiments were performed using Google Colab.

The training workflow included:

1. Loading the HumAID dataset.
2. Cleaning and preprocessing the tweets.
3. Preparing the training, validation, and test datasets.
4. Extracting TF-IDF features for traditional Machine Learning.
5. Preparing tokenized sequences for Deep Learning.
6. Training and evaluating the classification models.
7. Saving trained models and preprocessing objects.
8. Integrating the saved models into the Streamlit application.

The saved models and preprocessing objects are reused by the application. Model training is not performed when a user opens the deployed application.

## Installation and Local Setup

### 1. Clone the repository

```bash
git clone https://github.com/Foysal-001/NLP_Project
```

### 2. Navigate to the project directory

```bash
cd NLP_Project
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

Use Python 3.12 for the deployment-compatible environment.

### 5. Run the application

```bash
streamlit run app.py
```

The application will open in your default browser.

## Deployment

The application is deployed using **Streamlit Community Cloud**.

- **Repository:** https://github.com/Foysal-001/NLP_Project
- **Branch:** `main`
- **Main file:** `app.py`
- **Live application:** https://nlpproject-g4rp7mywqyg3xepuzftiqy.streamlit.app/

## Limitations

- Predictions depend on the patterns learned from the training dataset.
- Tweets containing unfamiliar words, abbreviations, or ambiguous information may be difficult to classify correctly.
- Prediction confidence is a model output and should not be interpreted as a guarantee of correctness.
- The application is an academic NLP project and should not replace professional emergency-response systems.

## Future Improvements

- Optimize model loading and memory usage.
- Improve prediction speed.
- Evaluate additional architectures and configurations.
- Explore transformer-based models such as BERT and RoBERTa.
- Improve classification performance on difficult and underrepresented categories.

---

**HumAID – Disaster Tweet Classification System**

An academic NLP project focused on extracting useful humanitarian information from disaster-related social media posts.