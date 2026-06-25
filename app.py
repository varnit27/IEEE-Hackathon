from flask import Flask, render_template, request, redirect, url_for, session
import os
from dotenv import load_dotenv
import PyPDF2
from io import BytesIO
from serpapi import GoogleSearch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv('SECRET_KEY', 'your-secret-key-here')

SERPAPI_API_KEY = os.getenv('SERPAPI_API_KEY')



def calculate_education_score(user_education, job_description):
    """Match user education level with job requirements"""
    education_mapping = {
        'phd': 4,
        'masters': 3,
        'bachelors': 2,
        'high_school': 1
    }
    
    user_level = education_mapping.get(user_education, 2)
    
    # Check what education job requires
    desc_lower = job_description.lower()
    
    required_level = 0
    if 'phd' in desc_lower or 'doctorate' in desc_lower:
        required_level = 4
    elif 'master' in desc_lower or 'msc' in desc_lower or 'mba' in desc_lower:
        required_level = 3
    elif 'bachelor' in desc_lower or 'bsc' in desc_lower or 'btech' in desc_lower:
        required_level = 2
    else:
        required_level = 1  # No specific requirement
    
    # Score based on match
    if user_level >= required_level:
        return 1.0  # Perfect match or overqualified
    elif user_level == required_level - 1:
        return 0.7  # Close match
    else:
        return 0.3  # Under-qualified


def calculate_experience_score(user_exp_level, user_years, job_description, job_title):
    """Match experience level with job requirements"""
    exp_mapping = {
        'entry': (0, 2),
        'mid': (3, 5),
        'senior': (6, 10),
        'lead': (10, 20)
    }
    
    user_range = exp_mapping.get(user_exp_level, (0, 2))
    user_years = int(user_years) if user_years else 0
    
    # Check job level indicators
    combined_text = f"{job_title} {job_description}".lower()
    
    if any(term in combined_text for term in ['senior', 'sr.', 'lead', 'principal', 'staff']):
        required_min = 5
    elif any(term in combined_text for term in ['mid-level', 'intermediate', 'experienced']):
        required_min = 3
    elif any(term in combined_text for term in ['junior', 'entry', 'fresher', 'graduate']):
        required_min = 0
    else:
        required_min = 2  # Default mid-range
    
    # Score calculation
    if user_years >= required_min:
        if user_years <= required_min + 5:
            return 1.0  # Perfect range
        else:
            return 0.8  # Overqualified but acceptable
    elif user_years >= required_min - 2:
        return 0.6  # Slightly under but close
    else:
        return 0.3  # Significantly under-qualified


def calculate_title_relevance(desired_role, job_title):
    """Calculate how well the job title matches user's desired role"""
    if not desired_role:
        return 0.5  # Neutral if no preference
    
    desired_lower = desired_role.lower().split()
    title_lower = job_title.lower()
    
    # Exact match
    if desired_role.lower() in title_lower:
        return 1.0
    
    # Partial match - count word overlaps
    matches = sum(1 for word in desired_lower if word in title_lower and len(word) > 2)
    
    if matches >= len(desired_lower):
        return 0.9
    elif matches >= len(desired_lower) / 2:
        return 0.7
    elif matches > 0:
        return 0.5
    else:
        return 0.2


def rank_jobs_structured_advanced(jobs, user):
    """Advanced structured matching with multiple factors"""
    user_skills = set(user.get('skills', '').lower().split(','))
    
    for job in jobs:
        description = ' '.join(job.get('description', [])).lower()
        title = job.get('title', '').lower()
        
        # Factor 1: Skills matching
        skill_matches = sum(1 for skill in user_skills if skill.strip() and (skill.strip() in description or skill.strip() in title))
        skill_score = min(skill_matches / max(len(user_skills), 1), 1.0)
        
        # Factor 2: Education matching
        edu_score = calculate_education_score(user.get('education', 'bachelors'), description)
        
        # Factor 3: Experience matching
        exp_score = calculate_experience_score(
            user.get('experience_level', 'entry'),
            user.get('experience', 0),
            description,
            title
        )
        
        # Factor 4: Job title relevance
        title_score = calculate_title_relevance(user.get('desired_role', ''), job.get('title', ''))
        
        # Store individual scores for transparency
        job['skill_score'] = skill_score
        job['edu_score'] = edu_score
        job['exp_score'] = exp_score
        job['title_score'] = title_score
        
        # Weighted combined score
        job['structured_score'] = (
            skill_score * 0.40 +      # 40% weight on skills
            title_score * 0.30 +       # 30% weight on title match
            exp_score * 0.20 +         # 20% weight on experience
            edu_score * 0.10           # 10% weight on education
        )
    
    return jobs


def rank_jobs_resume(jobs, user):
    """Hybrid resume matching - unchanged from before"""
    resume_text = user.get('resume_text', '').strip().lower()
    
    if not resume_text or len(resume_text) < 50:
        print("No valid resume text.")
        for job in jobs:
            job['resume_score'] = 0.0
        return jobs
    
    print(f"\n=== Resume Matching ===")
    print(f"Resume: {len(resume_text)} chars")
    
    stopwords = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 
                 'of', 'with', 'by', 'from', 'as', 'is', 'was', 'are', 'were', 'been', 
                 'be', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would'}
    
    resume_words = set(word for word in resume_text.split() if word not in stopwords and len(word) > 2)
    
    tech_terms = ['python', 'java', 'javascript', 'typescript', 'c++', 'sql', 'react', 
                  'angular', 'vue', 'django', 'flask', 'node', 'aws', 'azure', 'docker', 
                  'kubernetes', 'machine learning', 'deep learning', 'ai', 'ml', 'nlp', 
                  'tensorflow', 'pytorch', 'pandas', 'numpy']
    
    for job in jobs:
        description = ' '.join(job.get('description', [])).lower()
        title = job.get('title', '').lower()
        full_job_text = f"{title} {description}"
        
        job_words = set(word for word in full_job_text.split() if word not in stopwords and len(word) > 2)
        overlap = resume_words.intersection(job_words)
        overlap_score = min(len(overlap) / max(len(resume_words) * 0.15, 1), 1.0)
        
        tech_matches = sum(1 for term in tech_terms if term in resume_text and term in full_job_text)
        tech_score = min(tech_matches / 5.0, 1.0)
        
        combined_score = (overlap_score * 0.4) + (tech_score * 0.6)
        job['resume_score'] = min(combined_score, 1.0)
    
    print("=== End Resume Matching ===\n")
    return jobs


@app.route('/recommendations')
def get_recommendations():
    user = session.get('user', {})
    if not user:
        return redirect(url_for('register'))
    
    search_query = user.get('desired_role', '') or user.get('skills', 'software engineer')
    location = user.get('location', 'India')
    
    print(f"\n{'='*60}")
    print(f"SEARCH: '{search_query}' in '{location}'")
    print(f"{'='*60}")
    
    jobs = fetch_jobs(search_query, location)
    
    if not jobs:
        return render_template('results_tfidf.html', jobs=[], user=user)

    print(f"Found {len(jobs)} jobs\n")
    
    # Apply both ranking algorithms
    jobs = rank_jobs_structured_advanced(jobs, user)
    jobs = rank_jobs_resume(jobs, user)
    
    # Calculate final blended score
    has_resume = len(user.get('resume_text', '').strip()) > 50
    
    print(f"=== FINAL SCORING ===")
    
    for job in jobs:
        struct_score = job.get('structured_score', 0.0)
        resume_score = job.get('resume_score', 0.0)
        
        if has_resume and resume_score > 0:
            # Blend: 50% structured, 50% resume
            final = (struct_score * 0.5) + (resume_score * 0.5)
        else:
            final = struct_score
        
        job['final_score'] = final
        
        # Create detailed match reason
        job['match_reason'] = (
            f"Overall: {final*100:.1f}% "
            f"(Skills: {job.get('skill_score', 0)*100:.0f}%, "
            f"Title: {job.get('title_score', 0)*100:.0f}%, "
            f"Resume: {resume_score*100:.0f}%)"
        )
    
    # Sort by final score
    jobs.sort(key=lambda x: x['final_score'], reverse=True)
    
    print(f"\n{'='*60}")
    print("TOP 5 RECOMMENDATIONS:")
    print(f"{'='*60}")
    for i, job in enumerate(jobs[:5], 1):
        print(f"{i}. {job['title'][:45]:45} | {job['final_score']*100:5.1f}%")
        print(f"   Skills: {job.get('skill_score', 0)*100:.0f}%, Title: {job.get('title_score', 0)*100:.0f}%, "
              f"Exp: {job.get('exp_score', 0)*100:.0f}%, Resume: {job.get('resume_score', 0)*100:.0f}%")
    print(f"{'='*60}\n")
    
    return render_template('results_tfidf.html', jobs=jobs, user=user)

# --- (The home(), register(), and fetch_jobs() functions remain the same) ---
@app.route('/')
def home():
    return render_template('index.html')

def fetch_jobs(skills, location):
    if not SERPAPI_API_KEY:
        print("SerpApi API key not found!")
        return []
    params = {
        "engine": "google_jobs", "q": skills, "location": location, "api_key": SERPAPI_API_KEY
    }
    try:
        search = GoogleSearch(params)
        results = search.get_dict()
        return results.get("jobs_results", [])
    except Exception as e:
        print(f"An error occurred with SerpApi: {e}")
        return []

# --- NEW rank_jobs function using TF-IDF ---
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        resume_file = request.files.get('resume')
        resume_text = ""
        if resume_file and resume_file.filename.endswith('.pdf'):
            try:
                pdf_reader = PyPDF2.PdfReader(resume_file.stream)
                text_parts = [page.extract_text() for page in pdf_reader.pages if page.extract_text()]
                resume_text = "\n".join(text_parts)
                # print(resume_text)
            except Exception as e:
                print(f"Error reading PDF: {e}")
                resume_text = ""
        
        manual_skills = request.form.get('skills', '').lower()
        
        # Store all the new fields
        session['user'] = {
            'name': request.form.get('name'),
            'email': request.form.get('email'),
            'skills': manual_skills,
            'education': request.form.get('education'),
            'experience_level': request.form.get('experience_level'),
            'desired_role': request.form.get('desired_role', ''),
            'location': request.form.get('location'),
            'experience': request.form.get('experience'),
            'resume_text': resume_text.lower()
        }
        return redirect(url_for('get_recommendations'))
    return render_template('register.html')


from mental_health import analyze_mental_state, generate_wellness_questions

# ... (your existing imports and code)

@app.route('/wellness')
def wellness_checkin():
    """Wellness check-in page"""
    questions = generate_wellness_questions()
    return render_template('wellness.html', questions=questions)


@app.route('/wellness/analyze', methods=['POST'])
def analyze_wellness():
    """Analyze user's wellness responses"""
    responses = []
    for i in range(4):  # 4 questions
        response = request.form.get(f'question_{i}', '')
        if response:
            responses.append(response)
    
    if not responses:
        return redirect(url_for('wellness_checkin'))
    
    # Analyze mental state
    analysis = analyze_mental_state(responses)
    
    # Store in session
    session['wellness_data'] = analysis
    
    return redirect(url_for('wellness_results'))


@app.route('/wellness/results')
def wellness_results():
    """Show wellness analysis results"""
    analysis = session.get('wellness_data', {})
    user = session.get('user', {})
    
    return render_template('wellness_results.html', analysis=analysis, user=user)



if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)

