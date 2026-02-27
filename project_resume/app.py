import re
import pickle
import os

# Try to load pickled files, with fallbacks
try:
    model = pickle.load(open("resume_model.pkl", "rb"))
except Exception as e:
    print(f"Warning: Could not load model: {e}")
    model = None

try:
    vectorizer = pickle.load(open("vectorizer.pkl", "rb"))
except Exception as e:
    print(f"Warning: Could not load vectorizer: {e}")
    vectorizer = None

try:
    label_encoder = pickle.load(open("label_encoder.pkl", "rb"))
except Exception as e:
    print(f"Warning: Could not load label_encoder: {e}")
    label_encoder = None


import platform
try:
    platform.win32_ver = lambda: ("", "", "", "")
except Exception:
    pass

SKILL_INFO = {
    "python": "Programming language used for backend and AI development",
    "sql": "Used for database querying and management",
    "machine learning": "Important for AI and data science roles",
    "power bi": "Used for business intelligence and data visualization",
    "aws": "Cloud platform for deployment and scaling applications",
    "flask": "Backend web framework in Python",
    "react": "Frontend JavaScript framework"
}

SKILLS_DB = [
    "python", "java", "c", "c++", "sql",
    "machine learning", "deep learning",
    "flask", "django", "html", "css",
    "javascript", "react",
    "power bi", "excel",
    "mongodb", "firebase",
    "aws", "docker"
]
from flask import Flask, render_template, request
import PyPDF2

# recommend skills later after we know which are missing; the template
# conditionally renders `recommendations` if it's passed in.

app = Flask(__name__)


import pdfplumber

def extract_text(file):
    text = ""
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            extracted = page.extract_text()
            if extracted:
                text += extracted
    return text
def extract_skills(text):
    text = text.lower()
    found_skills = []

    for skill in SKILLS_DB:
        if skill in text:
            found_skills.append(skill)

    return list(set(found_skills))


def calculate_similarity(resume_text, job_desc):
    # perform imports here to keep startup fast and allow the platform
    # monkey‑patch to run first.  If sklearn/numpy are broken they will
    # raise here when actually used.
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    documents = [resume_text, job_desc]
    vectorizer = TfidfVectorizer()
    tfidf = vectorizer.fit_transform(documents)
    similarity = cosine_similarity(tfidf[0:1], tfidf[1:2])
    return round(similarity[0][0] * 100, 2)



def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    return text

@app.route("/", methods=["GET", "POST"])
def index():
    score = None
    matched_skills = []
    missing_skills = []
    recommendations = []

    predicted_role = None
    if request.method == "POST":
        resume_file = request.files.get("resume")
        job_desc = request.form.get("job_desc", "")

        resume_text = extract_text(resume_file) if resume_file else ""
        resume_text = clean_text(resume_text)
        job_desc = clean_text(job_desc)

        if resume_text.strip() and job_desc.strip():
            score = calculate_similarity(resume_text, job_desc)

            resume_skills = extract_skills(resume_text)
            job_skills = extract_skills(job_desc)

            matched_skills = list(set(resume_skills) & set(job_skills))
            missing_skills = list(set(job_skills) - set(resume_skills))

            # build recommendations for any missing skill that we have info about
            for skill in missing_skills:
                if skill in SKILL_INFO:
                    recommendations.append(f"{skill} – {SKILL_INFO[skill]}")
                else:
                    recommendations.append(skill)

            # run classification for job role prediction
            predicted_role = None
            if model and vectorizer and label_encoder:
                try:
                    cleaned_resume = clean_text(resume_text)
                    resume_vector = vectorizer.transform([cleaned_resume])
                    prediction = model.predict(resume_vector)
                    predicted_role = label_encoder.inverse_transform(prediction)[0]
                except Exception as e:
                    print(f"Classification error: {e}")
                    predicted_role = "Unable to predict role"
            else:
                print("Warning: Model files not loaded properly")
                predicted_role = "Model not available"
        else:
            score = 0.0
            predicted_role = None

    return render_template(
        "index.html",
        score=score,
        predicted_role=predicted_role,
        matched_skills=matched_skills,
        missing_skills=missing_skills,
        recommendations=recommendations
    )

if __name__ == "__main__":
    app.run(debug=True)
