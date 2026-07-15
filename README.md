## 🤖 AI Hallucination Risk Detector

An end-to-end Machine Learning project that predicts whether an AI-generated response has a **Low** or **High Hallucination Risk**. The project uses Natural Language Processing (NLP), TF-IDF feature extraction, and machine learning algorithms, and is deployed through an interactive Streamlit web application.

---

## 📌 Project Overview

Large Language Models (LLMs) can sometimes generate incorrect or fabricated information while sounding confident. This phenomenon is known as **AI Hallucination**.

This project aims to identify potentially hallucinated AI-generated responses by training a machine learning classification model on the HaluEval dataset. Users can enter a question and an AI-generated response, and the application predicts the hallucination risk along with a confidence score.

---

## 🎯 Objectives

- Detect hallucination risk in AI-generated responses.
- Perform text preprocessing and feature extraction.
- Train and compare multiple machine learning models.
- Select the best-performing model.
- Deploy the model using Streamlit.
- Provide confidence scores and mitigation recommendations.

---

## 📂 Project Structure

```text
AI-Hallucination-Risk-Detector/
│
├── app/
│   └── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── best_model.pkl
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   └── tfidf_vectorizer.pkl
│
├── notebook/
│   ├── EDA.ipynb
│   ├── Data_Preprocessing.ipynb
│   ├── Feature_Engineering.ipynb
│   ├── Model_Training.ipynb
│   └── Model_Evaluation.ipynb
│
├── reports/
│
├── presentation/
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 📊 Dataset

**Dataset:** HaluEval Test Set

The dataset contains:

- User Questions
- Correct AI Responses
- Hallucinated AI Responses
- Hallucination Labels

The dataset was used to train and evaluate machine learning models for hallucination risk prediction.

---

## ⚙️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- TF-IDF Vectorizer
- Logistic Regression
- Random Forest Classifier
- Streamlit
- Pickle
- Jupyter Notebook
- Git & GitHub

---

## 🔄 Project Workflow

```text
Dataset
    ↓
Data Preprocessing
    ↓
TF-IDF Feature Engineering
    ↓
Model Training
    ↓
Model Evaluation
    ↓
Best Model Selection
    ↓
Model Serialization
    ↓
Streamlit Dashboard
```

---

## 🌐 Streamlit Dashboard Features

- 📝 Question Input
- 💬 AI Response Input
- 🤖 Hallucination Risk Prediction
- 📊 Confidence Score
- 💡 Risk Explanation
- 🛡️ Mitigation Recommendations
- 📋 Model Information Sidebar

---

## 📈 Model Evaluation

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

The best-performing model was selected and deployed in the Streamlit application.

---

## 📸 Project Screenshots

### Home Page
![Home Page](images/home.png)


---

### Low Hallucination Risk Prediction

![Low Risk](images/low_risk.png)

---

### High Hallucination Risk Prediction

![High Risk](images/high_risk.png)

---

## 🚀 Installation

### Clone the repository

```bash
git clone https://github.com/your-username/AI-Hallucination-Risk-Detector.git
```

### Navigate to the project

```bash
cd AI-Hallucination-Risk-Detector
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the application

```bash
streamlit run app/app.py
```

---

## 💡 Future Enhancements

- Transformer-based models (BERT)
- Explainable AI (SHAP/LIME)
- Cloud Deployment
- Real-time API Integration
- Multilingual Hallucination Detection

---

## 👩‍💻 Author

**Shifa K**

B.E. Computer Science & Engineering

AI & Machine Learning Internship – 2026

---

## 📜 License

This project was developed for educational and internship purposes.
