# AI-Powered Talent Intelligence Suite (T-IQ)

An end-to-end AI-powered HR analytics platform built using Machine Learning, NLP, Transformers, and Streamlit.

This project helps HR teams with:
- Employee Attrition Prediction
- Resume-Job Matching
- Resume Parsing
- Employee Sentiment Analysis
- HR AI Chatbot

---

# Features

## 1. Employee Attrition Prediction
Predicts whether an employee is at high risk of leaving the company using Machine Learning.

### Technologies Used
- Random Forest Classifier
- Scikit-learn
- Streamlit

### Inputs
- Age
- Monthly Income
- Overtime
- Job Satisfaction
- Years at Company

### Output
- High Attrition Risk
- Low Attrition Risk

---

## 2. Resume-Job Matching System
Uses Transformer embeddings to calculate similarity between resumes and job descriptions.

### Technologies Used
- Sentence Transformers
- BERT
- Cosine Similarity

### Output
- Resume Match Percentage

---

## 3. Resume Parser
Automatically extracts important information from uploaded resumes.

### Extracted Information
- Name
- Email
- Phone Number
- Skills

### Technologies Used
- spaCy
- pdfplumber
- Regex

---

## 4. Employee Sentiment Analysis
Analyzes employee reviews and predicts sentiment.

### Output
- Positive
- Negative

### Technologies Used
- NLP
- TF-IDF
- Logistic Regression

---

## 5. HR AI Chatbot
Interactive chatbot for answering HR-related questions.

### Features
- HR guidance
- Career suggestions
- Attrition reduction suggestions

---

# Technologies Used

- Python
- Streamlit
- Scikit-learn
- NLP
- spaCy
- Sentence Transformers
- Transformers
- BERT
- Pandas
- NumPy
- Matplotlib
- Seaborn

---

# Project Structure

```text
T-IQ/
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   └── job_descriptions/
│          └──data.csv
│   └── raw/
│          └──WA_Fn-UseC_-HR-Employee-Attrition.csv
│   └── resumes/
│          └──resumes.csv
│
├── models/
│   ├── attrition_model.pkl
│   └── simple_attrition_model.pkl
│
├── notebooks/
│
├── requirements.txt
│
├── README.md
│
└── .gitignore
```

---

# Installation

## 1. Clone Repository

```bash
git clone <repo-link>
```

---

## 2. Navigate to Project

```bash
cd T-IQ
```

---

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 4. Download spaCy Model

```bash
python -m spacy download en_core_web_sm
```

---

## 5. Run Streamlit App

```bash
streamlit run app/streamlit_app.py
```

---

# Images

## Home Dashboard

![Home](images/home.png)

---

## Attrition Prediction

![Attrition Prediction](images/attrition_prediction.png)

---

## Resume Matching

![Resume Matcher](images/resume_matching.png)

---

## Resume Parser

![Resume Parser](images/resume_parser.png)

---

## Sentiment Analysis

![Sentiment](images/sentiment_analysis.png)

---

## HR Chatbot

![Chatbot](images/hr_chatbot.png)

---

# Machine Learning Models Used

| Module | Algorithm |
|---|---|
| Attrition Prediction | Random Forest |
| Sentiment Analysis | Logistic Regression |
| Resume Matching | Sentence Transformers |
| Resume Parser | spaCy NLP |

---

# Future Enhancements

- GPT-powered HR chatbot
- Resume ranking system
- Real-time database integration
- User authentication
- Cloud deployment
- Advanced analytics dashboard

---

# Applications

- HR Analytics
- Resume Screening
- Employee Monitoring
- Hiring Automation
- AI Recruitment Systems

---

# Conclusion

The AI-Powered Talent Intelligence Suite (T-IQ) is an integrated HR analytics platform that combines Machine Learning, NLP, and Transformer-based AI techniques to improve recruitment, employee management, and HR decision-making processes.

---

# Author

Dineshkumar
