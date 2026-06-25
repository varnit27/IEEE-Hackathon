import os
import google.generativeai as genai
from textblob import TextBlob
from dotenv import load_dotenv

load_dotenv()

# Configure Gemini
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

def analyze_mental_state(user_responses):
    """
    Analyze user's mental state from their text responses
    Returns: stress_level (0-100), indicators (list), suggestions (list)
    """
    
    # Combine all responses
    full_text = " ".join(user_responses)
    
    # 1. Sentiment Analysis using TextBlob
    sentiment = TextBlob(full_text).sentiment
    polarity = sentiment.polarity  # -1 to 1
    
    # 2. Detect stress indicators in text
    stress_keywords = [
        'stressed', 'anxious', 'worried', 'overwhelmed', 'tired', 'exhausted',
        'burnout', 'depressed', 'frustrated', 'hopeless', 'difficult', 'hard',
        'struggling', 'can\'t cope', 'too much', 'pressure', 'scared'
    ]
    
    stress_count = sum(1 for keyword in stress_keywords if keyword in full_text.lower())
    
    # 3. Use Gemini for deeper analysis
    model = genai.GenerativeModel('gemini-pro')
    
    prompt = f"""
    Analyze the following text from a job seeker and identify signs of stress, burnout, or declining mental health.
    
    Text: "{full_text}"
    
    Provide:
    1. A stress level score (0-100)
    2. Key indicators you noticed
    3. Brief, supportive suggestions
    
    Format your response as:
    SCORE: [number]
    INDICATORS: [comma-separated list]
    SUGGESTIONS: [comma-separated list]
    """
    
    try:
        response = model.generate_content(prompt)
        ai_analysis = response.text
        
        # Parse AI response
        lines = ai_analysis.split('\n')
        score = 50  # default
        indicators = []
        suggestions = []
        
        for line in lines:
            if line.startswith('SCORE:'):
                try:
                    score = int(line.split(':')[1].strip())
                except:
                    pass
            elif line.startswith('INDICATORS:'):
                indicators = [i.strip() for i in line.split(':')[1].split(',')]
            elif line.startswith('SUGGESTIONS:'):
                suggestions = [s.strip() for s in line.split(':')[1].split(',')]
        
    except Exception as e:
        print(f"Gemini API Error: {e}")
        # Fallback to rule-based analysis
        score = min(100, int((1 - polarity) * 50 + stress_count * 10))
        indicators = ["Detected stress keywords in responses"] if stress_count > 0 else ["No major concerns detected"]
        suggestions = ["Consider taking breaks during job search", "Practice mindfulness"]
    
    # Adjust score based on sentiment
    if polarity < -0.3:
        score += 20
    elif polarity > 0.3:
        score -= 10
    
    score = max(0, min(100, score))  # Clamp between 0-100
    
    return {
        'stress_level': score,
        'sentiment_score': polarity,
        'indicators': indicators[:3],  # Top 3
        'suggestions': suggestions[:3],  # Top 3
        'wellness_category': get_wellness_category(score)
    }


def get_wellness_category(score):
    """Categorize wellness based on stress score"""
    if score < 30:
        return "Excellent"
    elif score < 50:
        return "Good"
    elif score < 70:
        return "Moderate Concern"
    else:
        return "High Stress"


def generate_wellness_questions():
    """Generate questions to assess mental health"""
    return [
        "How are you feeling about your job search today?",
        "What has been the most challenging part of looking for a new role?",
        "How would you describe your energy levels lately?",
        "Are you taking time for self-care during this process?"
    ]
