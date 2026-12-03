import streamlit as st
import joblib
import re

# Load model and vectorizer
model = joblib.load("../models/resume_classifier.pkl")
tfidf = joblib.load("../models/tfidf_vectorizer.pkl")
label_encoder = joblib.load("../models/label_encoder.pkl")

# Clean text function
def clean_resume(text):
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'[^A-Za-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)

    return text.lower()

# Clean text function
def clean_resume(text):
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'[^A-Za-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)

    return text.lower()


# Skill extraction function
def extract_skills(text):

    skills = [
        "python",
        "sql",
        "machine learning",
        "deep learning",
        "pandas",
        "numpy",
        "power bi",
        "excel",
        "tensorflow",
        "data analysis",
        "java",
        "c++"
    ]

    found_skills = []

    for skill in skills:
        if skill.lower() in text.lower():
            found_skills.append(skill)

    return found_skills


# App title
st.title("AI Resume Screener")

st.write(
    "Paste a resume below and the AI model will predict the most suitable job category."
)

resume_text = st.text_area("Paste Resume Text Here")

if st.button("Predict Category"):
    
    cleaned = clean_resume(resume_text)

    vectorized = tfidf.transform([cleaned])

    prediction = model.predict(vectorized)

    category = label_encoder.inverse_transform(prediction)

    st.success(f"Predicted Category: {category[0]}")

    if hasattr(model, "predict_proba"):
            confidence = model.predict_proba(vectorized).max() * 100
            st.info(f"Confidence: {confidence:.2f}%")
    

    skills = extract_skills(resume_text)

    if skills:
        st.subheader("Detected Skills")

        for skill in skills:
            st.write(f"✅ {skill}")

    
