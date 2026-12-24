# Multilingual Fake News Detection System

An AI-powered multilingual fake news detection system designed to classify news articles in **English and Bangla** using Machine Learning and Natural Language Processing (NLP).

## Project Overview

The rapid growth of digital media and online news platforms has made it easier for misleading and fabricated information to spread. Fake news can influence public opinion, create confusion, and affect society.

This project aims to develop a multilingual fake news detection system that uses machine learning techniques to analyse news headlines and article content and classify them as **REAL** or **FAKE**.

The current prototype supports English and Bangla text and provides an interactive web interface built using Streamlit.

## Problem Statement

The increasing circulation of fake and misleading news across digital platforms creates challenges for information reliability. Many existing detection systems focus primarily on English-language content, limiting their usefulness for multilingual communities.

There is a need for a system that can analyse news in multiple languages and assist users in identifying potentially misleading information.

## Proposed Solution

The proposed system uses Natural Language Processing and Machine Learning to classify news articles.

The system accepts a news headline and article, processes the text, and generates a predicted label using a trained classification model.

The project currently implements a TF-IDF and Linear Support Vector Machine (SVM) baseline model for English and Bangla news classification.

An advanced multilingual transformer-based model is planned for further development.

## Key Features

- Multilingual news classification for English and Bangla.
- News headline and article input.
- Text preprocessing and normalization.
- TF-IDF-based feature extraction.
- Linear SVM classification.
- Interactive Streamlit web application.
- Separate language-wise model evaluation.
- Expandable architecture for advanced multilingual models.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Dataset handling |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning |
| TF-IDF | Text feature extraction |
| Linear SVM | News classification |
| Streamlit | Web application |
| Matplotlib | Data visualization |
| Seaborn | Evaluation visualization |
| Joblib | Model saving and loading |
| VS Code | Development environment |
| Git and GitHub | Version control |

## Dataset Information

The project uses the following datasets:

### 1. English Dataset
- True.csv
- Fake.csv

### 2. Bengali-English Dataset
- BEN-FND: Bengali-English Fake News Dataset.
- Contains English and Bangla news records.
- Includes headline, article details, language, category, and label.

The multilingual dataset contains the following original distribution:

| Language | Fake | Real |
|---|---:|---:|
| Bangla | 2,684 | 4,781 |
| English | 4,223 | 4,660 |

Dataset preparation includes:
- Removing records with missing essential information.
- Combining headlines and article details.
- Text normalization.
- Duplicate removal.
- Label standardization.
- Language identification using the dataset's language field.

Dataset sources and licences should be checked before redistribution. The datasets themselves are not included in this repository.

## System Architecture

1. **User Input:** The user enters a news headline and article.
2. **Text Preprocessing:** The input is normalized and cleaned.
3. **Feature Extraction:** TF-IDF converts text into numerical features.
4. **Classification:** Linear SVM predicts the news label.
5. **Result Display:** Streamlit displays the model prediction.

## Machine Learning Model

The current baseline uses:

**TF-IDF + Linear Support Vector Machine (SVM)**

TF-IDF converts text into numerical representations based on character-level n-grams. Linear SVM uses these features to distinguish between the REAL and FAKE classes.

The model is trained using labelled English and Bangla news records.

## Project Structure

```text
MULTILINGUAL-FAKE-NEWS-DETECTION/
│
├── app.py
│
├── dataset/
│   ├── raw/
│   ├── multilingual/
│   └── processed/
│
├── models/
│
├── results/
│
├── src/
│   ├── __init__.py
│   ├── inspect_dataset.py
│   ├── prepare_multilingual.py
│   ├── verify_dataset.py
│   ├── train_model.py
│   ├── train_multilingual.py
│   └── predict_multilingual.py
│
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/ankita967/MULTILANGUAL-FAKE-NEWS-DETECTION.git
```

### 2. Open the project directory

```bash
cd MULTILANGUAL-FAKE-NEWS-DETECTION
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

For Windows CMD:

```cmd
.venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install pandas numpy scikit-learn streamlit joblib matplotlib seaborn
```

### 6. Add the required datasets

Place the original dataset files in the appropriate directories:

- `dataset/raw/True.csv`
- `dataset/raw/Fake.csv`
- `dataset/multilingual/ben_fnd_16k.csv`

Run the preparation and training scripts to generate the processed data and model files.

### 7. Run the application

```bash
streamlit run app.py
```

The application will open in your browser, usually at:

```text
http://localhost:8501
```

## Current Project Status

- [x] English dataset collection.
- [x] Bengali-English dataset collection.
- [x] Dataset inspection.
- [x] Dataset preprocessing.
- [x] TF-IDF and Linear SVM baseline training.
- [x] Model evaluation implementation.
- [x] English prediction testing.
- [x] Bangla prediction testing.
- [x] Streamlit web application.
- [ ] XLM-RoBERTa transformer implementation.
- [ ] Explainable AI integration.
- [ ] Advanced language-wise evaluation.
- [ ] Additional Indian language support.

## Future Scope

The project can be extended through the following improvements:

1. **Advanced Multilingual Models:** Fine-tune XLM-RoBERTa or IndicBERT for improved multilingual text understanding.
2. **Additional Indian Languages:** Extend the system to Hindi and other Indian languages using suitable labelled datasets.
3. **Explainable AI:** Integrate explainability techniques to help users understand which text features influenced a prediction.
4. **Language-wise Evaluation:** Compare accuracy, precision, recall, and F1-score separately for each supported language.
5. **Uncertainty Handling:** Introduce an unverified or needs-review outcome when the model cannot provide a sufficiently reliable classification.
6. **Improved User Interface:** Develop a more informative dashboard with evaluation graphs and prediction history.
7. **Fact-Checking Assistance:** Explore trusted external sources to help users investigate news claims independently.

## Limitations

- The current model supports only English and Bangla.
- Prediction quality depends on the quality and representativeness of the training dataset.
- Dataset labels may contain errors or biases.
- A REAL or FAKE prediction is not independent verification of a news claim.
- Performance on unseen sources and topics requires further evaluation.

## Disclaimer

This project is developed for academic and research purposes. Its predictions are generated by a machine learning model and should not be treated as definitive proof that a news article is true or false. Important claims should be verified using reliable sources.

## Author

**Ankita Chakraborty**

B.Tech – Artificial Intelligence and Machine Learning

GitHub: https://github.com/ankita967

## Acknowledgement

This project uses open-source machine learning libraries and publicly available research datasets. Credit belongs to the respective dataset creators, researchers, and open-source communities.
