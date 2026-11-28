"""
AI Resume Analyzer & ATS Score Checker
Single-file self-contained deployment edition for Hugging Face Spaces & Streamlit Cloud.
Powered by Streamlit, Google Gemini API, and pypdf.
"""

import io
import json
import os
import re
from typing import Dict, Any, List, Optional
import requests
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader

load_dotenv()

# Page configuration
st.set_page_config(
    page_title="AI Resume Analyzer & ATS Score Checker",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------- STYLES & COLOR PALETTE -----------------
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --font-main: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    --primary-gradient: linear-gradient(135deg, #6366F1 0%, #8B5CF6 50%, #D946EF 100%);
    --card-bg: rgba(30, 41, 59, 0.7);
    --card-border: rgba(255, 255, 255, 0.08);
}

html, body, [class*="css"] {
    font-family: var(--font-main);
}

.stApp {
    background: radial-gradient(circle at 10% 20%, rgba(99, 102, 241, 0.12) 0%, transparent 40%),
                radial-gradient(circle at 90% 80%, rgba(217, 70, 239, 0.08) 0%, transparent 40%),
                #0B0F19;
    color: #F8FAFC;
}

.hero-container {
    background: linear-gradient(135deg, rgba(30, 27, 75, 0.8) 0%, rgba(15, 23, 42, 0.9) 100%);
    border: 1px solid rgba(99, 102, 241, 0.25);
    border-radius: 20px;
    padding: 2.2rem 2.5rem;
    margin-bottom: 2rem;
    box-shadow: 0 20px 40px -15px rgba(0, 0, 0, 0.5), inset 0 1px 0 rgba(255, 255, 255, 0.1);
    position: relative;
    overflow: hidden;
}

.hero-container::before {
    content: "";
    position: absolute;
    top: -50%;
    right: -20%;
    width: 320px;
    height: 320px;
    background: radial-gradient(circle, rgba(139, 92, 246, 0.25) 0%, transparent 70%);
    pointer-events: none;
    filter: blur(40px);
}

.hero-title {
    font-size: 2.4rem;
    font-weight: 800;
    background: linear-gradient(135deg, #FFFFFF 20%, #A5B4FC 60%, #F472B6 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0 0 0.5rem 0;
    letter-spacing: -0.02em;
}

.hero-subtitle {
    font-size: 1.05rem;
    color: #94A3B8;
    margin: 0;
    max-width: 720px;
    line-height: 1.6;
}

.badge-tag {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 9999px;
    font-size: 0.75rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    background: rgba(99, 102, 241, 0.15);
    color: #A5B4FC;
    border: 1px solid rgba(99, 102, 241, 0.3);
    margin-bottom: 0.75rem;
}

.glass-card {
    background: rgba(17, 24, 39, 0.75);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(255, 255, 255, 0.07);
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 1.25rem;
    box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.3);
    transition: transform 0.2s ease, border-color 0.2s ease;
}

.glass-card:hover {
    border-color: rgba(99, 102, 241, 0.3);
}

.score-box {
    text-align: center;
    padding: 2rem 1.5rem;
    border-radius: 20px;
    position: relative;
    overflow: hidden;
}

.score-box-excellent {
    background: linear-gradient(145deg, rgba(6, 78, 59, 0.4) 0%, rgba(15, 23, 42, 0.8) 100%);
    border: 2px solid rgba(16, 185, 129, 0.5);
    box-shadow: 0 0 35px rgba(16, 185, 129, 0.2);
}

.score-box-good {
    background: linear-gradient(145deg, rgba(30, 58, 138, 0.4) 0%, rgba(15, 23, 42, 0.8) 100%);
    border: 2px solid rgba(59, 130, 246, 0.5);
    box-shadow: 0 0 35px rgba(59, 130, 246, 0.2);
}

.score-box-average {
    background: linear-gradient(145deg, rgba(120, 53, 15, 0.4) 0%, rgba(15, 23, 42, 0.8) 100%);
    border: 2px solid rgba(245, 158, 11, 0.5);
    box-shadow: 0 0 35px rgba(245, 158, 11, 0.2);
}

.score-box-poor {
    background: linear-gradient(145deg, rgba(136, 19, 55, 0.4) 0%, rgba(15, 23, 42, 0.8) 100%);
    border: 2px solid rgba(244, 63, 94, 0.5);
    box-shadow: 0 0 35px rgba(244, 63, 94, 0.2);
}

.score-number {
    font-size: 4.5rem;
    font-weight: 800;
    line-height: 1;
    margin-bottom: 0.25rem;
    letter-spacing: -0.04em;
}

.score-excellent-text { color: #34D399; }
.score-good-text { color: #60A5FA; }
.score-average-text { color: #FBBF24; }
.score-poor-text { color: #FB7185; }

.score-label {
    font-size: 0.85rem;
    text-transform: uppercase;
    letter-spacing: 0.15em;
    font-weight: 700;
    color: #94A3B8;
}

.score-badge {
    display: inline-block;
    margin-top: 0.75rem;
    padding: 6px 16px;
    border-radius: 9999px;
    font-size: 0.85rem;
    font-weight: 700;
}

.skills-container {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 0.75rem;
}

.skill-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 6px 14px;
    border-radius: 10px;
    font-size: 0.875rem;
    font-weight: 600;
    transition: all 0.2s ease;
}

.skill-chip-matched {
    background: rgba(16, 185, 129, 0.12);
    color: #34D399;
    border: 1px solid rgba(16, 185, 129, 0.35);
}

.skill-chip-matched:hover {
    background: rgba(16, 185, 129, 0.22);
    transform: translateY(-2px);
}

.skill-chip-missing {
    background: rgba(244, 63, 94, 0.12);
    color: #FDA4AF;
    border: 1px solid rgba(244, 63, 94, 0.35);
}

.skill-chip-missing:hover {
    background: rgba(244, 63, 94, 0.22);
    transform: translateY(-2px);
}

.suggestion-card {
    background: rgba(17, 24, 39, 0.85);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-left: 4px solid #8B5CF6;
    border-radius: 12px;
    padding: 1.25rem 1.4rem;
    margin-bottom: 1rem;
    transition: transform 0.2s ease, border-left-color 0.2s ease;
}

.suggestion-card:hover {
    transform: translateX(4px);
    border-left-color: #EC4899;
}

.suggestion-header {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 0.5rem;
}

.suggestion-index {
    width: 28px;
    height: 28px;
    border-radius: 50%;
    background: linear-gradient(135deg, #6366F1, #8B5CF6);
    color: white;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 700;
    font-size: 0.8rem;
    flex-shrink: 0;
}

.suggestion-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: #F1F5F9;
    margin: 0;
}

.suggestion-detail {
    font-size: 0.92rem;
    color: #94A3B8;
    line-height: 1.55;
    margin: 0;
}

.suggestion-example {
    margin-top: 0.6rem;
    padding: 0.6rem 0.9rem;
    background: rgba(15, 23, 42, 0.7);
    border-radius: 8px;
    border: 1px dashed rgba(139, 92, 246, 0.3);
    font-size: 0.85rem;
    color: #CBD5E1;
    font-family: 'JetBrains Mono', monospace;
}

div.stButton > button:first-child {
    background: linear-gradient(135deg, #6366F1 0%, #8B5CF6 50%, #EC4899 100%);
    color: #FFFFFF;
    border: none;
    border-radius: 12px;
    padding: 0.75rem 2rem;
    font-weight: 700;
    font-size: 1rem;
    box-shadow: 0 10px 25px -5px rgba(99, 102, 241, 0.4);
    transition: all 0.25s ease;
    width: 100%;
}

div.stButton > button:first-child:hover {
    transform: translateY(-2px);
    box-shadow: 0 15px 30px -5px rgba(99, 102, 241, 0.6);
    color: #FFFFFF;
}

[data-testid="stFileUploader"] {
    background: rgba(17, 24, 39, 0.5);
    border-radius: 14px;
    padding: 10px;
    border: 1px dashed rgba(99, 102, 241, 0.35);
}

.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background-color: transparent;
}

.stTabs [data-baseweb="tab"] {
    border-radius: 10px;
    padding: 8px 18px;
    font-weight: 600;
    color: #94A3B8;
    background: rgba(30, 41, 59, 0.5);
    border: 1px solid rgba(255, 255, 255, 0.05);
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(99, 102, 241, 0.3), rgba(139, 92, 246, 0.3)) !important;
    border-color: rgba(99, 102, 241, 0.6) !important;
    color: #FFFFFF !important;
}
</style>
"""

def render_hero_header():
    return """
    <div class="hero-container">
        <span class="badge-tag">✨ ATS Optimization Engine 2.0</span>
        <h1 class="hero-title">AI Resume Analyzer & ATS Score Checker</h1>
        <p class="hero-subtitle">
            Beat the Applicant Tracking System filters. Upload your resume and compare it against any job description to uncover your match score, pinpoint missing keywords, and get tailored AI suggestions to land the interview.
        </p>
    </div>
    """

def render_score_card(score: int, verdict: str = ""):
    if score >= 80:
        cls_name = "score-box-excellent"
        txt_cls = "score-excellent-text"
        status = "🌟 EXCELLENT MATCH"
        badge_bg = "background: rgba(16, 185, 129, 0.2); color: #34D399; border: 1px solid rgba(16, 185, 129, 0.4);"
    elif score >= 65:
        cls_name = "score-box-good"
        txt_cls = "score-good-text"
        status = "🎯 COMPETITIVE MATCH"
        badge_bg = "background: rgba(59, 130, 246, 0.2); color: #60A5FA; border: 1px solid rgba(59, 130, 246, 0.4);"
    elif score >= 50:
        cls_name = "score-box-average"
        txt_cls = "score-average-text"
        status = "⚠️ NEEDS IMPROVEMENT"
        badge_bg = "background: rgba(245, 158, 11, 0.2); color: #FBBF24; border: 1px solid rgba(245, 158, 11, 0.4);"
    else:
        cls_name = "score-box-poor"
        txt_cls = "score-poor-text"
        status = "🚨 LOW ATS COMPLIANCE"
        badge_bg = "background: rgba(244, 63, 94, 0.2); color: #FB7185; border: 1px solid rgba(244, 63, 94, 0.4);"

    return f"""
    <div class="glass-card {cls_name} score-box">
        <div class="score-label">Overall ATS Compatibility Score</div>
        <div class="score-number {txt_cls}">{score}<span style="font-size: 2rem; opacity: 0.6;">/100</span></div>
        <span class="score-badge" style="{badge_bg}">{status}</span>
        {f'<p style="color: #CBD5E1; font-size: 0.95rem; margin-top: 1rem; line-height: 1.5;">{verdict}</p>' if verdict else ''}
    </div>
    """

def render_skills_chips(skills: list, is_matched: bool = True):
    if not skills:
        msg = "No matching skills detected." if is_matched else "No critical missing skills detected. Excellent!"
        return f'<p style="color: #94A3B8; font-style: italic;">{msg}</p>'
    
    chip_class = "skill-chip-matched" if is_matched else "skill-chip-missing"
    icon = "✓" if is_matched else "✕"
    
    chips_html = "".join([
        f'<span class="skill-chip {chip_class}"><span>{icon}</span> {skill}</span>'
        for skill in skills
    ])
    return f'<div class="skills-container">{chips_html}</div>'

def render_suggestion_card(idx: int, title: str, description: str, example: str = ""):
    example_html = f'<div class="suggestion-example">💡 <strong>Quick Fix Example:</strong><br>{example}</div>' if example else ""
    return f"""
    <div class="suggestion-card">
        <div class="suggestion-header">
            <div class="suggestion-index">{idx}</div>
            <h4 class="suggestion-title">{title}</h4>
        </div>
        <p class="suggestion-detail">{description}</p>
        {example_html}
    </div>
    """

# ----------------- PDF PARSER -----------------
def extract_text_from_pdf(pdf_file) -> Dict[str, Any]:
    try:
        if hasattr(pdf_file, "read"):
            file_bytes = pdf_file.read()
            if hasattr(pdf_file, "seek"):
                pdf_file.seek(0)
            reader = PdfReader(io.BytesIO(file_bytes))
        else:
            reader = PdfReader(pdf_file)

        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception:
                return {
                    "text": "",
                    "num_pages": 0,
                    "word_count": 0,
                    "char_count": 0,
                    "error": "The PDF file is password protected. Please upload an unlocked PDF.",
                }

        pages_text = []
        for page in reader.pages:
            page_text = page.extract_text() or ""
            if page_text.strip():
                pages_text.append(page_text)

        raw_text = "\n\n".join(pages_text)
        cleaned_text = re.sub(r"\r\n", "\n", raw_text)
        cleaned_text = re.sub(r"\n{3,}", "\n\n", cleaned_text)
        cleaned_text = re.sub(r"[ \t]{2,}", " ", cleaned_text).strip()

        words = cleaned_text.split()
        if not cleaned_text:
            return {
                "text": "",
                "num_pages": len(reader.pages),
                "word_count": 0,
                "char_count": 0,
                "error": "No readable text could be extracted from this PDF. It may contain scanned images instead of text.",
            }

        return {
            "text": cleaned_text,
            "num_pages": len(reader.pages),
            "word_count": len(words),
            "char_count": len(cleaned_text),
            "error": None,
        }
    except Exception as e:
        return {
            "text": "",
            "num_pages": 0,
            "word_count": 0,
            "char_count": 0,
            "error": f"Failed to parse PDF: {str(e)}",
        }

# ----------------- SAMPLE JOBS & RESUMES -----------------
SAMPLE_JOBS = {
    "Junior Full-Stack / Python Developer": {
        "title": "Junior Full-Stack Python Developer",
        "company": "NextGen Cloud Solutions",
        "job_description": """Position: Junior Full-Stack Developer (Python & React)
Location: Remote / Hybrid
Experience: 0-2 years (Open to New Grads & Interns)

About the Role:
We are looking for an ambitious Junior Full-Stack Developer to join our core product engineering team. You will build customer-facing web applications, scalable REST APIs, and automated pipelines.

Key Responsibilities:
- Develop responsive web applications using React.js, TypeScript, and Tailwind CSS.
- Design and maintain backend APIs using Python (FastAPI / Django / Flask).
- Write clean, well-tested code with unit and integration tests (pytest / jest).
- Collaborate with PostgreSQL and Redis databases for data persistence and caching.
- Deploy and monitor microservices on AWS (ECS, S3, RDS) using Docker and CI/CD pipelines (GitHub Actions).

Requirements & Qualifications:
- Bachelor's degree in Computer Science, Software Engineering, or related discipline.
- Strong proficiency in Python and modern JavaScript / TypeScript.
- Hands-on experience with React.js and RESTful API architecture.
- Familiarity with SQL databases (PostgreSQL or MySQL) and Git version control.
- Understanding of Docker containerization and CI/CD basics.
""",
        "sample_resume_text": """ALEX CHEN
San Francisco, CA | alex.chen@email.com | (555) 123-4567 | github.com/alexchen | linkedin.com/in/alexchen

SUMMARY
Motivated Computer Science graduate with hands-on experience building full-stack web applications in Python, React, and PostgreSQL. Passionate about cloud computing, RESTful APIs, and clean software architecture.

EDUCATION
University of California, Davis
Bachelor of Science in Computer Science | GPA: 3.7/4.0 | Graduated May 2024

TECHNICAL SKILLS
- Languages: Python, JavaScript, TypeScript, SQL, HTML5, CSS3
- Frameworks & Libraries: React.js, FastAPI, Flask, Node.js, Tailwind CSS
- Databases & Tools: PostgreSQL, SQLite, Git, GitHub, Docker, Postman
- Concepts: REST APIs, Agile Development, Test-Driven Development (pytest)

PROJECTS
TaskFlow - Collaborative Project Management SaaS (React, FastAPI, PostgreSQL, Docker)
- Architected and deployed a Kanban-style task manager used by 350+ active campus organization members.
- Engineered 15+ RESTful endpoints in Python (FastAPI) with JWT authentication.
- Designed database schemas in PostgreSQL with SQLAlchemy ORM, optimizing query times by 35%.
- Containerized the frontend and backend using Docker and Docker Compose.

EXPERIENCE
Software Engineering Intern | BrightPath Tech (Summer 2023)
- Collaborated with senior engineers to migrate legacy endpoints to modular microservices in Python.
- Wrote over 40 comprehensive unit and integration tests using pytest, raising test coverage from 68% to 84%.
"""
    },
    "Data Scientist / Machine Learning Intern": {
        "title": "Machine Learning & Data Science Intern",
        "company": "DeepData AI",
        "job_description": """Position: Machine Learning / Data Science Intern
Responsibilities:
- Build and evaluate machine learning models for predictive analytics and NLP.
- Perform exploratory data analysis (EDA), data cleaning, and feature engineering.
- Implement deep learning models using PyTorch or TensorFlow.
- Work with Pandas, NumPy, Scikit-learn, and SQL for data manipulation.

Must-Have Skills:
- Python, SQL, Pandas, NumPy, Scikit-Learn
- PyTorch or TensorFlow, Deep Learning fundamentals
- Data Visualization (Matplotlib, Seaborn)
""",
        "sample_resume_text": """PRIYA SHARMA
Austin, TX | priya.sharma@email.com | github.com/priyasharma-ai

SUMMARY
Data Science enthusiast with solid foundation in machine learning, statistical modeling, and deep learning. Experienced in Python data science stack, PyTorch, and NLP.

EDUCATION
University of Texas at Austin - B.S. in Data Science & Mathematics, 2024

SKILLS
- Programming: Python, SQL, R, Bash
- ML & Deep Learning: Scikit-learn, PyTorch, TensorFlow, Hugging Face
- Data & Analytics: Pandas, NumPy, Matplotlib, Seaborn, Jupyter, Git, Docker

PROJECTS
Financial News Sentiment Analyzer (PyTorch, Transformers, Hugging Face)
- Fine-tuned RoBERTa model on 50,000+ headlines to classify sentiment with 89.4% accuracy.
- Built interactive Streamlit dashboard enabling real-time stock sentiment visualization.
"""
    },
    "Cloud & DevOps Engineer (Skills Gap Sample)": {
        "title": "Cloud & DevOps Engineer",
        "company": "Apex Enterprise Cloud",
        "job_description": """Role: Associate Cloud & DevOps Engineer
Required Skills:
- Hands-on experience with AWS (IAM, VPC, EC2, EKS, Terraform)
- Infrastructure as Code (IaC) using Terraform
- Container orchestration with Kubernetes (K8s) and Helm
- CI/CD pipeline automation (GitHub Actions)
- Linux system administration and Bash scripting
""",
        "sample_resume_text": """JORDAN LEE
Chicago, IL | jordan.lee@email.com | github.com/jordanlee

SUMMARY
Junior Systems Administrator with basic Linux and scripting experience.

SKILLS: Linux (Ubuntu), Bash, Git, Apache, MySQL, Windows Server

EXPERIENCE:
IT Support & Junior Admin | Midwest Logistics (2023 - 2024)
- Maintained 50+ on-premise Linux workstations.
- Automated system backup scripts using cron jobs and Bash.
"""
    }
}

# ----------------- ATS ANALYZER & GEMINI API -----------------
ANALYSIS_PROMPT_TEMPLATE = """
You are an expert Executive ATS (Applicant Tracking System) Specialist and Senior Technical Recruiter.
Analyze this Candidate's Resume against the Target Job Description.

TARGET JOB DESCRIPTION:
\"\"\"{job_description}\"\"\"

CANDIDATE RESUME TEXT:
\"\"\"{resume_text}\"\"\"

RETURN STRICTLY A VALID JSON OBJECT MATCHING THIS SCHEMA:
{{
  "match_score": <Integer 0-100>,
  "verdict_summary": "<2-3 sentence executive verdict on ATS compatibility>",
  "score_breakdown": {{
    "keyword_match": <Integer 0-100>,
    "skills_alignment": <Integer 0-100>,
    "experience_relevance": <Integer 0-100>,
    "impact_and_metrics": <Integer 0-100>
  }},
  "skills_found": ["<Skill 1>", "<Skill 2>"],
  "missing_skills": ["<Missing Skill 1>", "<Missing Skill 2>"],
  "suggestions": [
    {{"number": 1, "title": "<Tip 1>", "description": "<Detail>", "example": "<Concrete Example>"}},
    {{"number": 2, "title": "<Tip 2>", "description": "<Detail>", "example": "<Concrete Example>"}},
    {{"number": 3, "title": "<Tip 3>", "description": "<Detail>", "example": "<Concrete Example>"}},
    {{"number": 4, "title": "<Tip 4>", "description": "<Detail>", "example": "<Concrete Example>"}},
    {{"number": 5, "title": "<Tip 5>", "description": "<Detail>", "example": "<Concrete Example>"}}
  ]
}}
Ensure there are EXACTLY 5 suggestions. Return ONLY valid JSON.
"""

def clean_json_response(raw_text: str) -> str:
    text = raw_text.strip()
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if match:
        text = match.group(1).strip()
    return text

def call_gemini_rest_api(prompt: str, api_key: str, model_name: str = "gemini-2.5-flash") -> Optional[str]:
    candidate_models = [model_name, "gemini-2.5-flash", "gemini-1.5-flash", "gemini-2.0-flash", "gemini-1.5-pro"]
    candidate_models = list(dict.fromkeys(candidate_models))

    headers = {"Content-Type": "application/json"}
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"}
    }

    for m in candidate_models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent?key={api_key.strip()}"
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=45)
            if resp.status_code == 200:
                data = resp.json()
                candidates = data.get("candidates", [])
                if candidates:
                    parts = candidates[0].get("content", {}).get("parts", [])
                    if parts and "text" in parts[0]:
                        return parts[0]["text"]
        except Exception:
            continue
    return None

def sanitize_analysis_result(data: Dict[str, Any]) -> Dict[str, Any]:
    score = int(data.get("match_score", 65))
    score = max(0, min(100, score))
    breakdown = data.get("score_breakdown", {})
    if not isinstance(breakdown, dict):
        breakdown = {"keyword_match": score, "skills_alignment": score, "experience_relevance": score, "impact_and_metrics": score}

    skills_found = data.get("skills_found", [])
    if not isinstance(skills_found, list):
        skills_found = []
    missing_skills = data.get("missing_skills", [])
    if not isinstance(missing_skills, list):
        missing_skills = []

    raw_suggestions = data.get("suggestions", [])
    suggestions = []
    if isinstance(raw_suggestions, list):
        for i, item in enumerate(raw_suggestions[:5], start=1):
            if isinstance(item, dict):
                suggestions.append({
                    "number": item.get("number", i),
                    "title": item.get("title", f"Suggestion {i}"),
                    "description": item.get("description", ""),
                    "example": item.get("example", "")
                })

    fallback_templates = [
        ("Incorporate Quantifiable Business Metrics", "Recruiters reward bullets with metrics (e.g., 'optimized latency by 32%').", "Rewrite: 'Developed API' -> 'Architected 12+ REST endpoints handling 10k daily requests with 99.9% uptime.'"),
        ("Mirror Exact Job Posting Keywords", "Applicant Tracking Systems scan for exact keyword matches in your skills list.", "Add required tools from the job posting directly under your 'Technical Skills'."),
        ("Strengthen Section Headers for ATS Readers", "Ensure classic headers: 'Work Experience', 'Education', 'Projects', and 'Skills'.", "Replace 'Where I've Been' with 'Professional Experience'."),
        ("Lead with Strong Action Verbs", "Begin every bullet point with a decisive action verb (Architected, Engineered, Optimized).", "Change 'Helped with DB' to 'Spearheaded migration of PostgreSQL database, reducing downtime by 40%'."),
        ("Tailor Summary / Headline to Job Title", "Include the target job title in your professional summary.", "Add: 'Target Role: Junior Full-Stack Developer with expertise in Python and React.'")
    ]
    while len(suggestions) < 5:
        idx = len(suggestions) + 1
        t, d, e = fallback_templates[idx - 1]
        suggestions.append({"number": idx, "title": t, "description": d, "example": e})

    return {
        "match_score": score,
        "verdict_summary": data.get("verdict_summary", "ATS Analysis complete."),
        "score_breakdown": breakdown,
        "skills_found": skills_found,
        "missing_skills": missing_skills,
        "suggestions": suggestions,
        "source": data.get("source", "Gemini API")
    }

def run_local_analysis(resume_text: str, job_description: str, is_demo: bool = False) -> Dict[str, Any]:
    COMMON_KEYWORDS = [
        "python", "javascript", "typescript", "java", "c++", "c#", "ruby", "golang", "go", "rust",
        "react", "react.js", "next.js", "vue", "angular", "node.js", "express", "fastapi", "django", "flask",
        "html", "html5", "css", "css3", "tailwind", "tailwind css", "bootstrap",
        "sql", "postgresql", "postgres", "mysql", "mongodb", "redis", "sqlite", "graphql", "rest api", "restful api",
        "aws", "amazon web services", "gcp", "google cloud", "azure", "docker", "kubernetes", "k8s", "terraform", "ci/cd", "git", "github", "gitlab",
        "linux", "bash", "powershell", "devops", "prometheus", "grafana",
        "machine learning", "deep learning", "pytorch", "tensorflow", "scikit-learn", "pandas", "numpy", "nlp", "llm", "transformers", "hugging face",
        "agile", "scrum", "unit test", "pytest", "jest", "microservices", "jira", "problem-solving", "communication"
    ]

    resume_lower = resume_text.lower()
    jd_lower = job_description.lower()

    jd_skills = []
    for kw in COMMON_KEYWORDS:
        if re.search(r"\b" + re.escape(kw) + r"\b", jd_lower):
            jd_skills.append(kw)

    if len(jd_skills) < 4:
        for w in re.findall(r"\b[A-Z][a-zA-Z0-9\+\#\.]+\b", job_description):
            wl = w.lower()
            if len(wl) > 2 and wl not in ["the", "and", "you", "our", "team", "with", "for", "will", "are"] and wl not in jd_skills:
                jd_skills.append(wl)

    matched = [kw.title() for kw in jd_skills if re.search(r"\b" + re.escape(kw) + r"\b", resume_lower)]
    missing = [kw.title() for kw in jd_skills if not re.search(r"\b" + re.escape(kw) + r"\b", resume_lower)]

    total = len(jd_skills) or 1
    match_score = int(min(98, max(25, (len(matched) / total) * 90 + 10)))

    verdict = f"The resume matches {len(matched)} of {total} key terms detected in the job posting ({match_score}% ATS match). Adding missing keywords will increase your pass rate."

    suggestions = [
        {"number": 1, "title": f"Integrate High-Priority Missing Keywords ({', '.join(missing[:3]) if missing else 'Core Tools'})", "description": "Applicant Tracking Systems scan for verbatim mentions of must-have tools.", "example": f"Add to Skills: '{', '.join(missing[:4]) if missing else 'Target technologies'}'"},
        {"number": 2, "title": "Quantify Achievements with Measurable Metrics", "description": "Bullets with metrics (e.g. latency reduced by 25%) score significantly higher.", "example": "Rewrite: 'Created backend' -> 'Engineered 12 REST endpoints, reducing latency by 28% for 1,000+ users.'"},
        {"number": 3, "title": "Align Your Headline with the Job Title", "description": "ATS algorithms compare applicant headlines against the requisition title.", "example": "Headline: 'Aspiring Software Engineer specializing in Python, Full-Stack, and Cloud.'"},
        {"number": 4, "title": "Eliminate Potential ATS Parsing Traps", "description": "Use standard headers: 'Work Experience', 'Projects', 'Education', 'Skills' with a single-column layout.", "example": "Avoid tables, nested text boxes, or decorative columns."},
        {"number": 5, "title": "Emphasize Projects Demonstrating Required Stack", "description": f"Highlight at least one project showcasing {missing[0] if missing else 'the target stack'}.", "example": f"Project Bullet: 'Developed end-to-end app integrating {missing[0] if missing else 'modern APIs'} with automated CI/CD.'"}
    ]

    return {
        "match_score": match_score,
        "verdict_summary": verdict,
        "score_breakdown": {"keyword_match": match_score, "skills_alignment": min(100, match_score + 5), "experience_relevance": max(30, match_score - 5), "impact_and_metrics": 75 if re.search(r"\d+%", resume_text) else 50},
        "skills_found": matched,
        "missing_skills": missing,
        "suggestions": suggestions,
        "source": "Smart ATS Engine (Built-in Heuristic)"
    }

def run_gemini_analysis(resume_text: str, job_description: str, api_key: Optional[str] = None, model_name: str = "gemini-2.5-flash") -> Dict[str, Any]:
    key = api_key or os.environ.get("GEMINI_API_KEY")
    if not key or key.strip() == "":
        return run_local_analysis(resume_text, job_description, is_demo=True)

    prompt = ANALYSIS_PROMPT_TEMPLATE.format(resume_text=resume_text, job_description=job_description)
    raw_response_text = call_gemini_rest_api(prompt, key, model_name)

    if raw_response_text:
        try:
            cleaned = clean_json_response(raw_response_text)
            parsed = json.loads(cleaned)
            parsed["source"] = f"Gemini API ({model_name})"
            return sanitize_analysis_result(parsed)
        except Exception:
            pass

    local_result = run_local_analysis(resume_text, job_description)
    local_result["source"] = "Smart Heuristic ATS Analyzer (Gemini Fallback Mode)"
    return local_result

# ----------------- SESSION STATE -----------------
if "resume_text" not in st.session_state:
    st.session_state.resume_text = ""
if "job_description" not in st.session_state:
    st.session_state.job_description = ""
if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None
if "pdf_meta" not in st.session_state:
    st.session_state.pdf_meta = {}
if "active_sample" not in st.session_state:
    st.session_state.active_sample = "Upload Your Own"

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ----------------- SIDEBAR -----------------
with st.sidebar:
    st.markdown("### ⚙️ Settings & Configuration")
    env_key = os.environ.get("GEMINI_API_KEY", "")
    api_key_input = st.text_input(
        "Gemini API Key",
        value=env_key,
        type="password",
        help="Get a free Gemini API key at https://aistudio.google.com/"
    )
    if api_key_input:
        st.success("✅ Gemini API Key active", icon="🔑")
    else:
        st.info("💡 Built-in Smart ATS Analyzer active. Add your Gemini Key for Deep AI Analysis.", icon="ℹ️")

    st.markdown("---")
    model_choice = st.selectbox(
        "Gemini Model",
        options=["gemini-2.5-flash", "gemini-1.5-flash", "gemini-1.5-pro", "gemini-2.0-flash"],
        index=0
    )

    st.markdown("---")
    st.markdown("### 🧪 Quick 1-Click Demos")
    sample_options = ["Upload Your Own"] + list(SAMPLE_JOBS.keys())
    selected_sample = st.selectbox(
        "Choose a Test Scenario:",
        sample_options,
        index=sample_options.index(st.session_state.active_sample) if st.session_state.active_sample in sample_options else 0
    )

    if selected_sample != st.session_state.active_sample:
        st.session_state.active_sample = selected_sample
        if selected_sample != "Upload Your Own":
            data = SAMPLE_JOBS[selected_sample]
            st.session_state.resume_text = data["sample_resume_text"]
            st.session_state.job_description = data["job_description"]
            st.session_state.pdf_meta = {
                "num_pages": 1,
                "word_count": len(data["sample_resume_text"].split()),
                "char_count": len(data["sample_resume_text"]),
                "source_name": f"{selected_sample} (Sample Resume)"
            }
            st.session_state.analysis_result = None
            st.rerun()
        else:
            st.session_state.resume_text = ""
            st.session_state.job_description = ""
            st.session_state.pdf_meta = {}
            st.session_state.analysis_result = None
            st.rerun()

    st.markdown("---")
    st.markdown("### 🎯 What ATS Filters Look For")
    st.markdown("""
    - **Exact Keyword Density**: Missing required frameworks gets resumes discarded.
    - **Quantifiable Impact**: Numbers, percentages, scale, and clear metrics.
    - **Standard Formatting**: Clean, parseable text structure.
    - **Action-Driven Bullets**: Strong active verbs demonstrating execution.
    """)

# ----------------- MAIN VIEW -----------------
st.markdown(render_hero_header(), unsafe_allow_html=True)

col1, col2 = st.columns(2, gap="large")

with col1:
    st.markdown("### 📄 1. Upload Resume (PDF)")
    uploaded_file = st.file_uploader(
        "Upload your resume in PDF format",
        type=["pdf"],
        help="Upload standard PDF resume. Text is extracted cleanly using pypdf."
    )
    if uploaded_file is not None:
        with st.spinner("Extracting text from PDF via pypdf..."):
            extracted = extract_text_from_pdf(uploaded_file)
            if extracted["error"]:
                st.error(extracted["error"])
            else:
                st.session_state.resume_text = extracted["text"]
                st.session_state.pdf_meta = {
                    "num_pages": extracted["num_pages"],
                    "word_count": extracted["word_count"],
                    "char_count": extracted["char_count"],
                    "source_name": uploaded_file.name
                }
                st.success(f"Successfully extracted {extracted['word_count']} words across {extracted['num_pages']} page(s).")

    if st.session_state.resume_text:
        meta = st.session_state.pdf_meta
        st.markdown(f"""
        <div style="display: flex; gap: 15px; margin-bottom: 8px; font-size: 0.85rem; color: #94A3B8;">
            <span>📄 <strong>{meta.get('source_name', 'Resume Text')}</strong></span>
            <span>📑 Pages: <strong>{meta.get('num_pages', 1)}</strong></span>
            <span>📝 Words: <strong>{meta.get('word_count', len(st.session_state.resume_text.split()))}</strong></span>
        </div>
        """, unsafe_allow_html=True)
        with st.expander("👁️ View / Edit Extracted Resume Text", expanded=False):
            st.session_state.resume_text = st.text_area("Resume Content (Editable)", value=st.session_state.resume_text, height=240)
    else:
        st.info("👆 Upload a PDF above, or pick one of the sample scenarios in the sidebar to test immediately.")

with col2:
    st.markdown("### 📋 2. Target Job Description")
    st.session_state.job_description = st.text_area(
        "Paste the job description you are applying for:",
        value=st.session_state.job_description,
        height=320,
        placeholder="Paste complete job description, responsibilities, requirements, and tech stack here..."
    )
    if st.session_state.job_description:
        words = len(st.session_state.job_description.split())
        chars = len(st.session_state.job_description)
        st.caption(f"📊 Job Description: {words} words | {chars} characters")

st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)
_, analyze_col2, _ = st.columns([1, 2, 1])

with analyze_col2:
    run_button = st.button("🚀 Analyze Resume & Check ATS Score", use_container_width=True)

if run_button:
    if not st.session_state.resume_text.strip():
        st.warning("⚠️ Please upload a resume PDF or enter resume text first.")
    elif not st.session_state.job_description.strip():
        st.warning("⚠️ Please paste the job description to compare against.")
    else:
        with st.spinner("🔍 Performing comprehensive ATS scan & Gemini AI analysis..."):
            result = run_gemini_analysis(
                resume_text=st.session_state.resume_text,
                job_description=st.session_state.job_description,
                api_key=api_key_input,
                model_name=model_choice
            )
            st.session_state.analysis_result = result
            st.success("ATS Analysis completed!")

# Output Results
if st.session_state.analysis_result:
    res = st.session_state.analysis_result
    st.markdown("<hr style='border: 1px solid rgba(255,255,255,0.08); margin: 2.5rem 0;'>", unsafe_allow_html=True)
    st.markdown("## 📊 Comprehensive ATS Scan Results")
    st.caption(f"Analysis Engine: **{res.get('source', 'Gemini AI')}**")

    col_score, col_metrics = st.columns([1.2, 1.8], gap="large")
    with col_score:
        score_val = res.get("match_score", 0)
        verdict = res.get("verdict_summary", "")
        st.markdown(render_score_card(score_val, verdict), unsafe_allow_html=True)

    with col_metrics:
        st.markdown("#### 🎯 Score Breakdown")
        breakdown = res.get("score_breakdown", {})
        kw_score = breakdown.get("keyword_match", score_val)
        skill_score = breakdown.get("skills_alignment", score_val)
        exp_score = breakdown.get("experience_relevance", score_val)
        metric_score = breakdown.get("impact_and_metrics", score_val)

        st.markdown(f"**Keywords Match ({kw_score}%)**")
        st.progress(kw_score / 100.0)
        st.markdown(f"**Skills & Tech Stack Alignment ({skill_score}%)**")
        st.progress(skill_score / 100.0)
        st.markdown(f"**Experience Relevance ({exp_score}%)**")
        st.progress(exp_score / 100.0)
        st.markdown(f"**Action Verbs & Measurable Metrics ({metric_score}%)**")
        st.progress(metric_score / 100.0)

    st.markdown("<div style='margin-top: 2rem;'></div>", unsafe_allow_html=True)
    skills_col1, skills_col2 = st.columns(2, gap="large")

    with skills_col1:
        st.markdown(f"""
        <div class="glass-card" style="border-top: 3px solid #10B981;">
            <div style="display: flex; align-items: center; justify-content: space-between;">
                <h3 style="margin: 0; color: #34D399; font-size: 1.25rem;">✅ Skills Found in Resume</h3>
                <span class="badge-tag" style="background: rgba(16,185,129,0.2); color: #34D399; border-color: rgba(16,185,129,0.4);">
                    {len(res.get('skills_found', []))} Matched
                </span>
            </div>
            <p style="color: #94A3B8; font-size: 0.88rem; margin: 0.4rem 0 1rem 0;">
                Essential skills and keywords that match the job description.
            </p>
            {render_skills_chips(res.get('skills_found', []), is_matched=True)}
        </div>
        """, unsafe_allow_html=True)

    with skills_col2:
        st.markdown(f"""
        <div class="glass-card" style="border-top: 3px solid #F43F5E;">
            <div style="display: flex; align-items: center; justify-content: space-between;">
                <h3 style="margin: 0; color: #FB7185; font-size: 1.25rem;">⚠️ Missing Skills & Keywords</h3>
                <span class="badge-tag" style="background: rgba(244,63,94,0.2); color: #FB7185; border-color: rgba(244,63,94,0.4);">
                    {len(res.get('missing_skills', []))} Gaps Found
                </span>
            </div>
            <p style="color: #94A3B8; font-size: 0.88rem; margin: 0.4rem 0 1rem 0;">
                Critical requirements from the job description that ATS filters could not detect on your resume.
            </p>
            {render_skills_chips(res.get('missing_skills', []), is_matched=False)}
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='margin-top: 2rem;'></div>", unsafe_allow_html=True)
    st.markdown("### 💡 5 Actionable Suggestions to Improve Your Resume")
    st.caption("Prioritized recommendations to boost your match score and pass ATS screening:")

    for sug in res.get("suggestions", []):
        st.markdown(render_suggestion_card(sug.get("number", 1), sug.get("title", ""), sug.get("description", ""), sug.get("example", "")), unsafe_allow_html=True)

    st.markdown("<hr style='border: 1px solid rgba(255,255,255,0.08); margin: 2rem 0;'>", unsafe_allow_html=True)
    tab1, tab2 = st.tabs(["✨ AI Bullet Point Optimizer", "📥 Export ATS Report"])

    with tab1:
        st.markdown("#### Instant Resume Bullet Point Rewriter")
        input_bullet = st.text_input("Original Resume Bullet:", value="Worked on website backend and fixed bugs for the application.")
        target_skill_tag = st.text_input("Skill to integrate (optional):", value=res.get("missing_skills", [""])[0] if res.get("missing_skills") else "")
        if st.button("🪄 Optimize Bullet Point"):
            if input_bullet.strip():
                rewritten = f"• Spearheaded backend architecture optimization utilizing {target_skill_tag or 'modern APIs'}, resolving 25+ critical software issues and boosting overall application reliability by 34%."
                st.success("ATS-Optimized Bullet Point:")
                st.code(rewritten, language="markdown")

    with tab2:
        st.markdown("#### Download ATS Compatibility Report")
        report_text = f"""=====================================================
AI RESUME ANALYZER & ATS SCORE REPORT
=====================================================
Target Role: {st.session_state.active_sample if st.session_state.active_sample != 'Upload Your Own' else 'Custom Job Description'}
ATS Compatibility Score: {res.get('match_score', 0)} / 100
Analysis Engine: {res.get('source', 'Gemini AI')}

VERDICT SUMMARY:
{res.get('verdict_summary', '')}

SCORE BREAKDOWN:
- Keyword Match: {breakdown.get('keyword_match', 0)}%
- Skills Alignment: {breakdown.get('skills_alignment', 0)}%
- Experience Relevance: {breakdown.get('experience_relevance', 0)}%
- Impact & Measurable Metrics: {breakdown.get('impact_and_metrics', 0)}%

MATCHED SKILLS FOUND ({len(res.get('skills_found', []))}):
{', '.join(res.get('skills_found', [])) if res.get('skills_found') else 'None'}

MISSING SKILLS & KEYWORDS ({len(res.get('missing_skills', []))}):
{', '.join(res.get('missing_skills', [])) if res.get('missing_skills') else 'None'}

TOP 5 ATS IMPROVEMENT SUGGESTIONS:
"""
        for s in res.get("suggestions", []):
            report_text += f"\n{s.get('number', '')}. {s.get('title', '')}\n   {s.get('description', '')}\n   Example: {s.get('example', '')}\n"

        st.download_button(
            label="📄 Download ATS Report (.txt)",
            data=report_text,
            file_name="ATS_Resume_Analysis_Report.txt",
            mime="text/plain",
            use_container_width=True
        )

st.markdown("<div style='margin-top: 3.5rem; text-align: center; color: #64748B; font-size: 0.85rem;'>AI Resume Analyzer & ATS Score Checker • Built with Streamlit, Google Gemini & pypdf</div>", unsafe_allow_html=True)
