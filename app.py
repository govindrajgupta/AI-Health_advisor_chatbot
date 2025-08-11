from flask import Flask, render_template, request, jsonify, session
import google.generativeai as genai
import os
from datetime import datetime, timedelta
import re
import logging
from functools import wraps
from collections import defaultdict
import time
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set up API key from environment variable
API_KEY = os.getenv('GEMINI_API_KEY')
if not API_KEY:
    logger.error("GEMINI_API_KEY not found in environment variables")
    raise ValueError("Please set GEMINI_API_KEY in your .env file")

genai.configure(api_key=API_KEY)

# Enhanced health keywords with comprehensive medical categories
HEALTH_KEYWORDS = {
    'symptoms': [
        'fever', 'cold', 'flu', 'cough', 'headache', 'nausea', 'fatigue', 'dizziness', 
        'sore throat', 'rash', 'inflammation', 'swelling', 'pain', 'vomiting', 'diarrhea',
        'constipation', 'bloating', 'shortness of breath', 'chest pain', 'back pain',
        'joint pain', 'muscle pain', 'insomnia', 'weight loss', 'weight gain', 'itching',
        'burning', 'tingling', 'numbness', 'weakness', 'blurred vision', 'ear pain',
        'discharge', 'bleeding', 'bruising', 'sweating', 'chills', 'cramps'
    ],
    'conditions': [
        'diabetes', 'hypertension', 'cancer', 'asthma', 'allergy', 'infection', 'migraine',
        'stroke', 'arthritis', 'depression', 'anxiety', 'ptsd', 'bipolar', 'schizophrenia',
        'osteoporosis', 'heart disease', 'kidney disease', 'liver disease', 'lung disease',
        'thyroid', 'autoimmune', 'chronic pain', 'fibromyalgia', 'lupus', 'epilepsy',
        'parkinsons', 'alzheimers', 'dementia', 'copd', 'bronchitis', 'pneumonia'
    ],
    'specialties': [
        'cardiology', 'dermatology', 'neurology', 'orthopedics', 'ophthalmology', 
        'psychiatry', 'endocrinology', 'gastroenterology', 'urology', 'oncology',
        'pediatrics', 'gynecology', 'obstetrics', 'radiology', 'pathology', 'immunology',
        'rheumatology', 'pulmonology', 'nephrology', 'hematology', 'infectious disease'
    ],
    'treatments': [
        'antibiotics', 'painkillers', 'therapy', 'surgery', 'vaccination', 'medication',
        'treatment', 'diagnosis', 'prescription', 'physical therapy', 'chemotherapy',
        'radiation', 'immunotherapy', 'rehabilitation', 'counseling', 'psychotherapy',
        'acupuncture', 'massage', 'chiropractic', 'homeopathy', 'naturopathy'
    ],
    'wellness': [
        'nutrition', 'diet', 'exercise', 'fitness', 'vitamins', 'supplements', 'meditation',
        'yoga', 'sleep', 'stress management', 'mental health', 'preventive care',
        'health screening', 'wellness', 'lifestyle', 'hydration', 'rest', 'relaxation',
        'mindfulness', 'breathing exercises', 'weight management', 'smoking cessation'
    ],
    'emergency': [
        'emergency', 'urgent', 'severe', 'acute', 'critical', 'life threatening',
        'unconscious', 'overdose', 'poisoning', 'allergic reaction', 'anaphylaxis',
        'heart attack', 'stroke', 'seizure', 'severe bleeding', 'trauma', 'accident'
    ],
    'medical_advice': [
        'advice', 'recommendation', 'guidance', 'consultation', 'opinion', 'help',
        'what should i do', 'is it normal', 'should i worry', 'when to see doctor',
        'home remedy', 'first aid', 'medical opinion', 'health tips', 'prevention'
    ],
    'greetings': ['hi', 'hello', 'hey', 'good morning', 'good evening', 'greetings', 'help me']
}

# Flatten all keywords for backward compatibility
ALL_HEALTH_KEYWORDS = []
for category in HEALTH_KEYWORDS.values():
    ALL_HEALTH_KEYWORDS.extend(category)

# Rate limiting storage
request_times = defaultdict(list)
RATE_LIMIT_PER_MINUTE = int(os.getenv('RATE_LIMIT_PER_MINUTE', 10))

def rate_limit(max_requests=RATE_LIMIT_PER_MINUTE):
    """Rate limiting decorator"""
    def decorator(f):
        @wraps(f)
        def wrapper(*args, **kwargs):
            client_ip = request.remote_addr
            now = time.time()
            
            # Clean old requests (older than 1 minute)
            request_times[client_ip] = [
                req_time for req_time in request_times[client_ip] 
                if now - req_time < 60
            ]
            
            # Check if rate limit exceeded
            if len(request_times[client_ip]) >= max_requests:
                return jsonify({
                    "error": "Rate limit exceeded. Please wait before making another request."
                }), 429
            
            # Add current request
            request_times[client_ip].append(now)
            
            return f(*args, **kwargs)
        return wrapper
    return decorator

def sanitize_input(text):
    """Sanitize user input to prevent injection attacks"""
    if not text or not isinstance(text, str):
        return ""
    
    # Remove potentially harmful characters
    text = re.sub(r'[<>"\']', '', text)
    # Limit length
    text = text[:500]
    # Strip whitespace
    text = text.strip()
    
    return text

def is_health_related(question):
    """Enhanced health-related question detection with better accuracy"""
    if not question or len(question.strip()) < 3:
        return False
    
    question_lower = question.lower().strip()
    
    # Common non-health questions to filter out (but be more lenient)
    non_health_patterns = [
        'thanks', 'thank you', 'ok', 'okay', 'yes', 'no'
    ]
    
    # If it's a very short common phrase, check if it's non-health related
    if len(question_lower) < 10:
        for pattern in non_health_patterns:
            if question_lower == pattern:
                return False
    
    # Health symptom keywords (expanded list)
    symptom_keywords = [
        'pain', 'ache', 'hurt', 'sore', 'fever', 'headache', 'nausea', 'dizzy',
        'tired', 'fatigue', 'weak', 'heaviness', 'chest', 'stomach', 'back',
        'neck', 'shoulder', 'leg', 'arm', 'throat', 'cough', 'sneeze',
        'runny nose', 'congestion', 'burning', 'itching', 'rash', 'swelling',
        'bleeding', 'bruise', 'cut', 'wound', 'infection', 'sick', 'ill',
        'uncomfortable', 'discomfort', 'trouble', 'difficulty', 'problem'
    ]
    
    # Body parts and medical terms
    body_parts = [
        'head', 'chest', 'heart', 'lung', 'stomach', 'abdomen', 'back',
        'neck', 'shoulder', 'arm', 'leg', 'foot', 'hand', 'eye', 'ear',
        'throat', 'nose', 'mouth', 'tooth', 'skin', 'joint', 'muscle'
    ]
    
    # Medical conditions and treatments (expanded)
    medical_terms = [
        'diabetes', 'pressure', 'blood', 'sugar', 'medication', 'medicine',
        'doctor', 'hospital', 'clinic', 'treatment', 'therapy', 'surgery',
        'vaccine', 'injection', 'prescription', 'dose', 'side effect',
        'medic', 'pill', 'tablet', 'drug', 'remedy', 'cure', 'heal',
        'antibiotic', 'painkiller', 'aspirin', 'ibuprofen', 'tylenol'
    ]
    
    # Health-related action words
    health_actions = [
        'feel', 'feeling', 'experiencing', 'having', 'getting', 'suffering',
        'bothering', 'worried', 'concerned', 'hurts', 'aches'
    ]
    
    # Check for health keywords
    health_score = 0
    
    # Check for symptoms
    for keyword in symptom_keywords:
        if keyword in question_lower:
            health_score += 3
    
    # Check for body parts
    for part in body_parts:
        if part in question_lower:
            health_score += 2
    
    # Check for medical terms
    for term in medical_terms:
        if term in question_lower:
            health_score += 2
    
    # Check for health actions
    for action in health_actions:
        if action in question_lower:
            health_score += 1
    
    # Check for health-related phrases with more context
    health_phrases = [
        'feel sick', 'not feeling well', 'health problem', 'medical advice',
        'see a doctor', 'health concern', 'symptoms of', 'treatment for',
        'how to cure', 'home remedy', 'side effects', 'what should i do about',
        'i have been experiencing', 'is it normal to', 'should i be worried',
        'im getting', 'i am getting', 'i feel', 'i am feeling', 'my chest',
        'my head', 'my stomach', 'i have', 'experiencing pain'
    ]
    
    for phrase in health_phrases:
        if phrase in question_lower:
            health_score += 4
    
    # Check for medical question indicators
    medical_indicators = [
        'what causes', 'how to treat', 'is this serious', 'should i see',
        'what medication', 'how long does', 'when should i', 'is it safe to'
    ]
    
    for indicator in medical_indicators:
        if indicator in question_lower:
            health_score += 3
    
    # Check for greetings (always allow)
    greetings = ['hi', 'hello', 'hey', 'good morning', 'good evening', 'greetings', 'help me']
    for greeting in greetings:
        if greeting in question_lower:
            return True
    
    # Return True if health score is above threshold
    return health_score >= 2

def detect_emergency_keywords(question):
    """Detect emergency/urgent medical situations with improved accuracy"""
    # Critical emergency phrases that require immediate attention
    critical_emergency_keywords = [
        'heart attack', 'stroke', 'can\'t breathe', 'difficulty breathing', 
        'severe chest pain', 'unconscious', 'bleeding heavily', 'severe allergic reaction',
        'overdose', 'suicidal thoughts', 'severe injury', 'poisoning',
        'severe burns', 'head injury', 'seizure', 'suddenly severe headache',
        'choking', 'severe abdominal pain', 'lost consciousness'
    ]
    
    # Chest-related symptoms that may indicate emergency
    chest_emergency_patterns = [
        'chest pain', 'chest tightness', 'chest pressure', 'crushing chest',
        'squeezing chest', 'sharp chest pain'
    ]
    
    # Breathing-related emergencies
    breathing_emergency_patterns = [
        'can\'t breathe', 'difficulty breathing', 'shortness of breath with chest pain',
        'gasping for air', 'choking'
    ]
    
    question_lower = question.lower().strip()
    
    # Ignore very short questions
    if len(question_lower) < 10:
        return False
    
    # Check for critical keywords first
    for keyword in critical_emergency_keywords:
        if keyword in question_lower:
            return True
    
    # Check for chest symptoms with severity indicators
    severity_indicators = ['severe', 'intense', 'crushing', 'sharp', 'sudden', 'worst']
    for pattern in chest_emergency_patterns:
        if pattern in question_lower:
            # If chest symptoms are mentioned with severity, it's an emergency
            if any(severity in question_lower for severity in severity_indicators):
                return True
    
    # Check for breathing emergencies
    for pattern in breathing_emergency_patterns:
        if pattern in question_lower:
            return True
    
    # Note: "heaviness in chest" alone is not necessarily an emergency
    # but should be treated as a serious symptom requiring medical evaluation
    return False

def categorize_health_question(question):
    """Categorize the type of health question"""
    question_lower = question.lower()
    
    # Check for urgent symptoms first
    urgent_symptoms = ['chest', 'heart', 'breathing', 'shortness of breath', 'chest pain', 'heaviness']
    if any(symptom in question_lower for symptom in urgent_symptoms):
        return 'urgent_symptom'
    
    categories = {
        'symptom_assessment': ['symptom', 'feel', 'pain', 'ache', 'hurt', 'sick', 'nausea', 'fever', 'experiencing', 'getting', 'having'],
        'medication': ['medicine', 'drug', 'pill', 'medication', 'dosage', 'side effect'],
        'nutrition': ['diet', 'nutrition', 'food', 'eating', 'vitamin', 'supplement'],
        'exercise': ['exercise', 'workout', 'fitness', 'physical activity', 'gym'],
        'mental_health': ['stress', 'anxiety', 'depression', 'mental', 'mood', 'sleep'],
        'prevention': ['prevent', 'avoid', 'screening', 'checkup', 'vaccination'],
        'general_advice': ['advice', 'recommend', 'should i', 'what to do', 'help']
    }
    
    for category, keywords in categories.items():
        if any(keyword in question_lower for keyword in keywords):
            return category
    
    return 'general_advice'

def get_health_response(question, conversation_history=None, user_profile=None):
    """Enhanced health response generation with context and specialized medical advice"""
    try:
        # Sanitize input
        question = sanitize_input(question)
        
        if not question:
            return "Please provide a valid health-related question."
        
        # Check for emergency situations first
        if detect_emergency_keywords(question):
            return """🚨 EMERGENCY ALERT: Based on your description, this might be a medical emergency.
            
            Please:
            1. Call emergency services immediately (911 in US, 999 in UK, 112 in EU)
            2. If possible, go to the nearest emergency room
            3. Do not delay seeking immediate medical attention
            
            This AI cannot replace emergency medical services. Your safety is the priority."""
        
        # Check if health-related
        if not is_health_related(question):
            # Handle common follow-up questions and medication queries
            follow_up_patterns = ['but why', 'why not', 'how so', 'explain', 'what do you mean', 
                                'yes', 'any medic', 'medicine', 'medication', 'pills', 'drugs', 
                                'treatment', 'remedy', 'what about', 'how about', 'anything else']
            medication_patterns = ['medic', 'pill', 'drug', 'treatment', 'remedy', 'tablet']
            
            is_follow_up = any(pattern in question.lower() for pattern in follow_up_patterns)
            is_medication_query = any(pattern in question.lower() for pattern in medication_patterns)
            
            if (is_follow_up or is_medication_query) and conversation_history:
                # If it's a follow-up question or medication query and we have conversation history, treat it as health-related
                pass
            else:
                return """👋 Hello! I'm your AI Medical Advisor, designed to provide professional health guidance and medical advice.
                
                I can help you with:
                🔹 Symptom assessment and medical guidance
                🔹 General health advice and wellness tips
                🔹 Medication information and side effects
                🔹 Nutrition and diet recommendations
                🔹 Exercise and fitness guidance
                🔹 Mental health support
                🔹 Preventive care suggestions
                
                Please ask me any health-related question, and I'll provide evidence-based advice!"""

        # Categorize the question
        question_category = categorize_health_question(question)
        
        # Initialize the model
        model = genai.GenerativeModel("gemini-1.5-flash")

        # Create specialized prompts based on category
        base_prompt = """You are a professional AI Health Advisor with extensive medical knowledge. 
        Provide accurate, evidence-based health advice while being empathetic and supportive.
        
        IMPORTANT GUIDELINES:
        - Always emphasize when to consult healthcare professionals
        - Provide structured, actionable advice
        - Include relevant warnings and precautions
        - Use medical terminology appropriately but explain it simply
        - Be supportive and reassuring while being medically responsible
        - Never provide specific diagnoses or replace professional medical examination"""
        
        category_prompts = {
            'urgent_symptom': """URGENT SYMPTOM ASSESSMENT - Focus on immediate evaluation:
            1. Assess the severity and potential causes of the symptom
            2. Provide immediate safety recommendations
            3. Clearly indicate the urgency of seeking medical attention
            4. Suggest monitoring strategies while seeking care
            5. Emphasize the importance of professional medical evaluation
            6. Provide comfort measures if appropriate""",
            
            'symptom_assessment': """Focus on symptom evaluation and guidance:
            1. Assess symptom severity and potential causes
            2. Provide immediate care recommendations
            3. Clearly indicate when medical attention is needed
            4. Suggest monitoring strategies
            5. Offer comfort measures""",
            
            'medication': """Provide medication guidance:
            1. General information about the medication/condition
            2. Common side effects and interactions
            3. Important safety considerations
            4. When to contact healthcare providers
            5. Emphasize proper medical supervision""",
            
            'nutrition': """Offer nutritional advice:
            1. Evidence-based dietary recommendations
            2. Nutritional benefits and considerations
            3. Meal planning suggestions
            4. Supplement guidance
            5. Special dietary needs""",
            
            'mental_health': """Provide mental health support:
            1. Validate feelings and concerns
            2. Offer coping strategies and techniques
            3. Lifestyle recommendations
            4. When to seek professional help
            5. Available resources and support""",
            
            'prevention': """Focus on preventive health:
            1. Risk factor assessment
            2. Screening recommendations
            3. Lifestyle modifications
            4. Vaccination guidance
            5. Health maintenance strategies"""
        }
        
        specialized_prompt = category_prompts.get(question_category, "Provide comprehensive health advice and guidance.")
        
        # Include user profile context if available
        profile_context = ""
        if user_profile:
            profile_context = f"User profile context: {user_profile}\n\n"
        
        # Include conversation history if available
        if conversation_history:
            # Get the most recent health concern for better context
            recent_symptom = ""
            recent_question = ""
            
            # Look for the most recent specific symptom mentioned
            for conv in reversed(conversation_history[-5:]):  # Look at last 5 conversations
                question_text = conv.get('question', '').lower()
                
                # Check for specific symptoms
                chest_symptoms = ['chest', 'heaviness', 'chest pain', 'chest pressure', 'chest tightness']
                head_symptoms = ['headache', 'head pain', 'migraine']
                stomach_symptoms = ['stomach', 'nausea', 'abdominal']
                
                if any(symptom in question_text for symptom in chest_symptoms):
                    recent_symptom = "chest-related symptoms (heaviness, pain, or discomfort)"
                    recent_question = conv.get('question', '')
                    break
                elif any(symptom in question_text for symptom in head_symptoms):
                    recent_symptom = "headache or head-related symptoms"
                    recent_question = conv.get('question', '')
                    break
                elif any(symptom in question_text for symptom in stomach_symptoms):
                    recent_symptom = "stomach or abdominal symptoms"
                    recent_question = conv.get('question', '')
                    break
            
            if recent_symptom:
                context = f"MOST RECENT SYMPTOM DISCUSSED: {recent_symptom}\nOriginal question: '{recent_question}'\n\nFull conversation context: {conversation_history[-2:]}\n\n"
            else:
                context = f"Previous conversation context: {conversation_history[-2:]}\n\n"
        else:
            context = ""
        
        full_prompt = f"""{base_prompt}
        
        {specialized_prompt}
        
        CRITICAL: Pay close attention to the CURRENT symptom being discussed. If the user asks about medication 
        for a specific symptom (like chest heaviness, headache, stomach pain, etc.), provide medication advice 
        specifically for THAT symptom, not previous symptoms mentioned in the conversation.
        
        If the user asks "is there any medicine for that?" or similar, refer to the MOST RECENT symptom 
        they mentioned, not older symptoms from the conversation history.
        
        {profile_context}{context}Current user question: {question}
        
        Provide a structured response with:
        1. Assessment/Understanding (focus on the current symptom being discussed)
        2. Recommendations/Advice (medications specific to the current symptom)
        3. When to seek medical care
        4. Additional resources if relevant"""

        # Generate response
        response = model.generate_content(full_prompt)
        
        if response.text:
            # Add appropriate medical disclaimer
            disclaimer = "\n\n" + "="*50 + "\n⚕️ MEDICAL DISCLAIMER: This advice is for informational purposes only and does not constitute medical diagnosis or treatment. Always consult qualified healthcare professionals for personalized medical advice, diagnosis, and treatment decisions."
            return response.text + disclaimer
        else:
            return "I'm sorry, I couldn't generate a response. Please try rephrasing your question or consult a healthcare professional directly."
    
    except Exception as e:
        logger.error(f"Error in get_health_response: {str(e)}")
        return "I'm experiencing technical difficulties. Please try again later or consult a healthcare professional for urgent matters."

app = Flask(__name__)
app.secret_key = os.getenv('FLASK_SECRET_KEY', 'dev-key-change-in-production')

@app.route("/")
def home():
    """Render the main chat interface"""
    return render_template("index.html")

@app.route("/ask", methods=["POST"])
@rate_limit()
def ask():
    """Handle chat requests with enhanced features"""
    try:
        # Validate request
        if not request.is_json:
            return jsonify({"error": "Request must be JSON"}), 400
        
        user_question = request.json.get("question", "").strip()
        
        if not user_question:
            return jsonify({"error": "No question provided"}), 400
        
        if len(user_question) > 500:
            return jsonify({"error": "Question too long. Please keep it under 500 characters."}), 400
        
        # Get conversation history from session
        if 'conversation_history' not in session:
            session['conversation_history'] = []
        
        conversation_history = session['conversation_history']
        
        # Categorize the question
        question_category = categorize_health_question(user_question)
        
        # Get user profile from session (if available)
        user_profile = session.get('user_profile', None)
        
        # Generate response with enhanced medical advisory
        answer = get_health_response(user_question, conversation_history, user_profile)
        
        # Update conversation history with better symptom tracking
        conversation_entry = {
            'question': user_question,
            'answer': answer,
            'timestamp': datetime.now().isoformat(),
            'category': question_category
        }
        
        conversation_history.append(conversation_entry)
        
        # Keep only last 10 conversations to manage memory
        if len(conversation_history) > 10:
            conversation_history = conversation_history[-10:]
        
        session['conversation_history'] = conversation_history
        
        return jsonify({
            "answer": answer,
            "timestamp": datetime.now().isoformat()
        })
    
    except Exception as e:
        logger.error(f"Error in ask endpoint: {str(e)}")
        return jsonify({"error": "Internal server error"}), 500

@app.route("/health", methods=["GET"])
def health_check():
    """Health check endpoint"""
    return jsonify({"status": "healthy", "timestamp": datetime.now().isoformat()})

@app.route("/set-profile", methods=["POST"])
@rate_limit()
def set_health_profile():
    """Set basic health profile for better personalized advice"""
    try:
        if not request.is_json:
            return jsonify({"error": "Request must be JSON"}), 400
        
        profile_data = request.json
        
        # Validate and sanitize profile data
        allowed_fields = ['age_range', 'gender', 'chronic_conditions', 'medications', 'allergies']
        profile = {}
        
        for field in allowed_fields:
            if field in profile_data:
                value = sanitize_input(str(profile_data[field]))
                if value:
                    profile[field] = value
        
        session['user_profile'] = profile
        return jsonify({"message": "Health profile updated successfully", "profile": profile})
    
    except Exception as e:
        logger.error(f"Error in set_health_profile: {str(e)}")
        return jsonify({"error": "Failed to update profile"}), 500

@app.route("/symptom-assessment", methods=["POST"])
@rate_limit()
def symptom_assessment():
    """Provide structured symptom assessment"""
    try:
        if not request.is_json:
            return jsonify({"error": "Request must be JSON"}), 400
        
        symptoms = request.json.get("symptoms", [])
        duration = request.json.get("duration", "")
        severity = request.json.get("severity", "")
        
        if not symptoms:
            return jsonify({"error": "No symptoms provided"}), 400
        
        # Create assessment prompt
        model = genai.GenerativeModel("gemini-1.5-flash")
        
        assessment_prompt = f"""You are a medical AI assistant conducting a symptom assessment.
        
        Patient presents with:
        - Symptoms: {', '.join(symptoms)}
        - Duration: {duration}
        - Severity: {severity}
        
        Provide a structured assessment:
        1. SYMPTOM ANALYSIS: Brief analysis of the symptom combination
        2. POSSIBLE CAUSES: List potential causes (most likely first)
        3. URGENCY LEVEL: Low/Medium/High/Emergency
        4. IMMEDIATE CARE: What to do right now
        5. WHEN TO SEEK CARE: Specific conditions requiring medical attention
        6. MONITORING: What to watch for
        
        Be thorough but clear. Always err on the side of caution."""
        
        response = model.generate_content(assessment_prompt)
        
        if response.text:
            disclaimer = "\n\n⚕️ This assessment is for guidance only. Seek immediate medical attention if symptoms worsen or if you're concerned."
            return jsonify({
                "assessment": response.text + disclaimer,
                "timestamp": datetime.now().isoformat()
            })
        else:
            return jsonify({"error": "Could not generate assessment"}), 500
    
    except Exception as e:
        logger.error(f"Error in symptom_assessment: {str(e)}")
        return jsonify({"error": "Assessment failed"}), 500

@app.route("/health-tips", methods=["GET"])
def daily_health_tips():
    """Get daily health tips and advice"""
    try:
        tip_category = request.args.get('category', 'general')
        
        model = genai.GenerativeModel("gemini-1.5-flash")
        
        tips_prompt = f"""Provide 3 practical, evidence-based health tips for the category: {tip_category}
        
        Categories include: nutrition, exercise, mental health, sleep, prevention, general wellness
        
        Format each tip as:
        - Brief title
        - Practical advice (2-3 sentences)
        - Why it matters (1 sentence)
        
        Make tips actionable and easy to implement."""
        
        response = model.generate_content(tips_prompt)
        
        if response.text:
            return jsonify({
                "tips": response.text,
                "category": tip_category,
                "timestamp": datetime.now().isoformat()
            })
        else:
            return jsonify({"error": "Could not generate tips"}), 500
    
    except Exception as e:
        logger.error(f"Error in daily_health_tips: {str(e)}")
        return jsonify({"error": "Failed to get health tips"}), 500

@app.route("/clear-history", methods=["POST"])
def clear_history():
    """Clear conversation history"""
    session.pop('conversation_history', None)
    return jsonify({"message": "Conversation history cleared"})

@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Endpoint not found"}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({"error": "Internal server error"}), 500

if __name__ == "__main__":
    # Check if API key is configured
    if not API_KEY:
        print("ERROR: GEMINI_API_KEY not configured. Please set it in your .env file.")
        exit(1)
    
    # Run the app
    debug_mode = os.getenv('FLASK_ENV') == 'development'
    app.run(debug=debug_mode, host='127.0.0.1', port=5000)