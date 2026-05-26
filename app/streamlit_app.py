import streamlit as st
import joblib
from sentence_transformers import SentenceTransformer
import pdfplumber
import re
import spacy

from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

bert_model = SentenceTransformer(
    'all-MiniLM-L6-v2'
)
nlp = spacy.load("en_core_web_sm")

model = joblib.load("models/simple_attrition_model.pkl")


st.set_page_config(
    page_title="T-IQ Dashboard",
    layout="wide"
)

st.title("AI-Powered Talent Intelligence Suite")

menu = st.sidebar.selectbox(
    "Navigation",
    [
        "Home",
        "Attrition Prediction",
        "Resume Matching",
        "Resume Parser",
        "Sentiment Analysis",
        "HR Chatbot"
    ]
)

if menu == "Home":

    st.markdown("""
    ### Features

    - Employee Attrition Prediction
    - Resume-Job Matching using Transformers
    - Resume Parsing System
    - Employee Sentiment Analysis
    - HR AI Chatbot

    ### Technologies Used

    - Python
    - Streamlit
    - Scikit-learn
    - NLP
    - Transformers
    - spaCy
    - Sentence Transformers
    """)

elif menu == "Attrition Prediction":

    st.header("Employee Attrition Prediction")

    age = st.slider("Age", 18, 60, 30)

    monthly_income = st.number_input(
        "Monthly Income",
        min_value=1000,
        max_value=50000,
        value=10000
    )

    overtime = st.selectbox(
        "OverTime",
        ["Yes", "No"]
    )

    job_satisfaction = st.slider(
        "Job Satisfaction",
        1,
        4,
        2
    )

    years_at_company = st.slider(
        "Years At Company",
        0,
        40,
        5
    )

    if overtime == "Yes":
        overtime = 1
    else:
        overtime = 0

    input_data = [[
        age,
        monthly_income,
        overtime,
        job_satisfaction,
        years_at_company
    ]]

    if st.button("Predict Attrition"):

        prediction = model.predict(input_data)

        if prediction[0] == 1:
            st.error("High Attrition Risk")

        else:
            st.success("Low Attrition Risk")

elif menu == "Resume Matching":

    st.header("Resume-Job Matching System")

    resume_text = st.text_area(
        "Paste Resume Text"
    )

    job_description = st.text_area(
        "Paste Job Description"
    )

    if st.button("Calculate Match"):

        resume_embedding = bert_model.encode(
            [resume_text]
        )

        job_embedding = bert_model.encode(
            [job_description]
        )

        similarity = cosine_similarity(
            resume_embedding,
            job_embedding
        )

        match_score = similarity[0][0] * 100

        st.success(
            f"Resume Match Score: {match_score:.2f}%"
        )
elif menu == "Resume Parser":

    st.header("Resume Parser")

    uploaded_file = st.file_uploader(
        "Upload Resume PDF",
        type=["pdf"]
    )

    if uploaded_file is not None:

        text = ""

        with pdfplumber.open(uploaded_file) as pdf:

            for page in pdf.pages:

                extracted = page.extract_text()

                if extracted:
                    text += extracted

        st.subheader("Extracted Resume Text")

        st.text_area(
            "Resume Content",
            text,
            height=300
        )

        email = re.findall(r'\S+@\S+', text)

        phone = re.findall(r'\d{10}', text)

        doc = nlp(text)

        name = ""

        for ent in doc.ents:

            if ent.label_ == "PERSON":

                name = ent.text

                break

        skills_list = [
            "Python",
            "Machine Learning",
            "SQL",
            "Deep Learning",
            "Flask",
            "Data Analysis",
            "TensorFlow",
            "NLP"
        ]

        found_skills = []

        for skill in skills_list:

            if skill.lower() in text.lower():

                found_skills.append(skill)

        st.subheader("Parsed Information")

        st.write("Name:", name)

        st.write("Email:", email)

        st.write("Phone:", phone)

        st.write("Skills:", found_skills)
    
elif menu == "Sentiment Analysis":

    st.header("Employee Sentiment Analysis")

    reviews = [
        "good work culture",
        "excellent management",
        "very stressful environment",
        "poor communication",
        "supportive team",
        "bad workload"
    ]

    labels = [
        "Positive",
        "Positive",
        "Negative",
        "Negative",
        "Positive",
        "Negative"
    ]

    vectorizer = TfidfVectorizer()

    X = vectorizer.fit_transform(reviews)

    sentiment_model = LogisticRegression()

    sentiment_model.fit(X, labels)

    review_input = st.text_area(
        "Enter Employee Review"
    )

    if st.button("Analyze Sentiment"):

        review_vector = vectorizer.transform(
            [review_input]
        )

        prediction = sentiment_model.predict(
            review_vector
        )

        st.success(
            f"Predicted Sentiment: {prediction[0]}"
        )

elif menu == "HR Chatbot":

    st.header("HR AI Chatbot")

    user_input = st.text_input("Ask a Question")

    responses = {

        "hello":
        "Hello! How can I help you?",

        "skills for data scientist":
        "Python, SQL, Machine Learning, Deep Learning.",

        "how to reduce attrition":
        "Improve engagement, salary benefits, and work culture."
    }

    if st.button("Send"):

        response = responses.get(
            user_input.lower(),
            "Sorry, I don't understand."
        )

        st.write("Bot:", response)

