# HumAID – Disaster Tweet Classification System

## 1. Project Overview

HumAID is an NLP-based disaster tweet classification system. It uses Machine Learning and Deep Learning models to classify disaster-related tweets into 10 humanitarian categories.

The project uses the **HumAID dataset** and aims to identify useful information from social media posts during disasters, such as urgent needs, rescue activities, infrastructure damage, and missing people.

## Getting the Training Code from Google Colab

The machine learning and deep learning models were developed and trained using **Google Colab**.

The training process was performed in a Colab notebook, where the following tasks were completed:

1. Loaded the HumAID dataset from Hugging Face.
2. Performed text preprocessing and prepared the training, validation, and test datasets.
3. Trained the Logistic Regression, SimpleRNN, and Bidirectional SimpleRNN models using different configurations.
4. Evaluated the models using validation and test performance.
5. Saved the trained models and preprocessing objects as files.

After training, the required files were downloaded from Google Colab to the local computer and organized into the project folders.

The downloaded files included:

- **Trained models:** Logistic Regression (`.pkl`) and SimpleRNN/Bidirectional SimpleRNN (`.keras`) files.
- **Preprocessing objects:** Tokenizer, Label Encoder, and TF-IDF Vectorizer (`.pkl`) files.

These files were then placed inside the appropriate folders in the `HumAID_UI` project. This allowed the Streamlit application to load the already-trained models and make predictions without training them again.


## 2. Project Structure

```text
HumAID_UI/
│
├── app.py
│
├── prediction_utils.py
│
├── test_prediction.py
│
├── check_model.py
│
├── models/
│   ├── LogisticRegression/
│   │   └── logistic_regression.pkl
│   │
│   ├── SimpleRNN/
│   │   ├── simple_rnn_config_1.keras
│   │   ├── simple_rnn_config_2.keras
│   │   ├── simple_rnn_config_3.keras
│   │   ├── simple_rnn_config_4.keras
│   │   ├── simple_rnn_config_5.keras
│   │   └── simple_rnn_config_6.keras
│   │
│   └── BiSimpleRNN/
│       ├── bisimple_rnn_config_1.keras
│       ├── bisimple_rnn_config_2.keras
│       ├── bisimple_rnn_config_3.keras
│       ├── bisimple_rnn_config_4.keras
│       ├── bisimple_rnn_config_5.keras
│       └── bisimple_rnn_config_6.keras
│
└── Preprocessing/
    ├── tokenizer.pkl
    ├── label_encoder.pkl
    └── tfidf_vectorizer.pkl
```

## 3. Explanation of Python Files

### A. app.py – Streamlit Application

This is the main application file.

It creates the user interface using Streamlit and contains three pages:

1. **Home:** Introduces the HumAID project, its objectives, and the models used.
2. **Tweet Classification:** Allows users to enter a disaster-related tweet, select a model, and view the predicted humanitarian category and confidence score.
3. **Model Performance:** Intended to display model performance comparisons, metrics, and charts.

The Tweet Classification page is connected to the prediction function in `prediction_utils.py`.

### B. prediction_utils.py – Preprocessing and Prediction

This file contains the functions and resources required to process tweets and generate predictions.

It has three main responsibilities:

**1. Tweet Cleaning**

The `clean_tweet()` function:
- Converts text to lowercase.
- Removes URLs and user mentions.
- Removes the RT marker.
- Removes unnecessary spaces.
- Removes the # symbol while keeping hashtag words.

**2. ML Text Preprocessing**

The `preprocess_ml()` function:
- Expands contractions such as can't and won't.
- Removes selected stopwords while preserving important negative words.
- Tokenizes words.
- Applies lemmatization.

**3. Model Loading and Prediction**

The file loads:
- Logistic Regression model.
- SimpleRNN model (Configuration 6).
- Bidirectional SimpleRNN model (Configuration 4).
- TF-IDF vectorizer.
- Tokenizer.
- Label Encoder.

It also contains:

`predict_tweet(tweet, model_name)`

This function accepts a tweet and a selected model name. It applies the appropriate preprocessing, generates a prediction, identifies the predicted category, and returns the confidence score.

### C. test_prediction.py – Prediction Testing

This file is used to test whether the saved models and preprocessing files work correctly in the local VS Code environment.

It tests:
- Loading the Logistic Regression model.
- Loading the SimpleRNN model.
- Loading the Bidirectional SimpleRNN model.
- Loading the tokenizer, TF-IDF vectorizer, and label encoder.
- Cleaning and preprocessing a sample tweet.
- Generating predictions using the individual models.
- Testing the common `predict_tweet()` function.

A sample tweet used for testing:

"Flood victims urgently need food and clean water"

All three models successfully predicted:

`requests_or_urgent_needs`

The common prediction function also successfully returned confidence scores.

### D. check_model.py – Model Loading Verification

This file was initially created to check whether the saved Logistic Regression model could be loaded successfully in VS Code.

It verifies:
- Whether the model file exists at the expected location.
- Whether Joblib can load the model.
- The model type.
- The number of output classes.

Successful output:

```text
Logistic Regression loaded successfully!
Model type: LogisticRegression
Number of classes: 10
```

This is a basic verification script, not part of the main Streamlit application.

## 4. Explanation of Saved Preprocessing Files

The `Preprocessing` folder contains three important files.

| File | Purpose |
|---|---|
| tokenizer.pkl | Converts cleaned tweets into numerical word sequences for RNN models. |
| label_encoder.pkl | Converts numerical class predictions back into humanitarian category names. |
| tfidf_vectorizer.pkl | Converts preprocessed text into TF-IDF features for Logistic Regression. |

These files were saved from the original model-training environment and reused locally to maintain consistency between training and prediction.

## 5. Explanation of Saved Models

The `models` folder contains the trained models.

### Logistic Regression
- Saved as a `.pkl` file.
- Loaded using Joblib.
- Uses the TF-IDF vectorizer to transform tweet text before prediction.

### SimpleRNN
- Six trained configurations are saved.
- Each model is saved in `.keras` format.
- Configuration 6 is currently used in the application.

### Bidirectional SimpleRNN
- Six trained configurations are saved.
- Each model is saved in `.keras` format.
- Configuration 4 is currently used in the application.

The selected configurations were chosen based on validation performance during model experiments.

## 6. How the Application Works

The overall prediction workflow:

```text
          User enters a tweet
                  |
                  v
          Selects a model
                  |
                  v
             app.py
                  |
                  v
       prediction_utils.py
                  |
          +-------+-------+
          |               |
          v               v
    Clean the tweet   Select preprocessing
                          |
               +----------+----------+
               |          |          |
               v          v          v
          Logistic     SimpleRNN   BiSimpleRNN
          Regression
               |          |          |
               +----------+----------+
                          |
                          v
                 Generate prediction
                          |
                          v
                 Identify category
                          |
                          v
                Calculate confidence
                          |
                          v
                 Display in Streamlit
```

## 7. How to Run the Application

### Requirements

Install the required libraries if they are not already installed:

```bash
python -m pip install streamlit tensorflow scikit-learn joblib nltk
```

The NLTK resources required by preprocessing must also be available locally.

### Run the application

Open the VS Code terminal inside the `HumAID_UI` folder and execute:

```bash
python -m streamlit run app.py
```

Streamlit will launch the application in a browser.

## 8. Current Project Progress

| Component | Status |
|---|---|
| Dataset preprocessing | Completed |
| Logistic Regression training | Completed |
| SimpleRNN training | Completed |
| Bidirectional SimpleRNN training | Completed |
| Saving trained models | Completed |
| Saving preprocessing objects | Completed |
| Local model loading verification | Completed |
| Common prediction function | Completed |
| Streamlit three-page layout | Created |
| Streamlit model integration | Implemented; testing in progress |
| Model Performance dashboard | Pending |
| UI/UX improvements | In progress |

## 9. Future Improvements

- Add actual test performance metrics for all trained models.
- Create comparison charts for Accuracy, Precision, Recall, and F1-score.
- Improve the Streamlit interface and user experience.
- Optimize model loading and prediction speed.
- Consider adding GRU and BERT if their training experiments and saved models become available.


---

**Note:** `app.py`, `prediction_utils.py`, `test_prediction.py`, and `check_model.py` serve different purposes. The first two are used by the application, while the last two are development and verification scripts.