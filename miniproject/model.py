"""
Myers-Briggs Personality Type Prediction
─────────────────────────────────────────
ML pipeline using TF-IDF + Logistic Regression trained on the
MBTI 500 dataset (kaggle). Falls back to a pre-built synthetic
training corpus when no CSV is present, so the app always works.

Author: Edge AI Lab
"""

import os, re, pickle, logging
import numpy as np
from pathlib import Path

log = logging.getLogger("MBTI")

# ── 16 MBTI types ──────────────────────────────────────────────────────────────
MBTI_TYPES = [
    "INTJ","INTP","ENTJ","ENTP",
    "INFJ","INFP","ENFJ","ENFP",
    "ISTJ","ISFJ","ESTJ","ESFJ",
    "ISTP","ISFP","ESTP","ESFP",
]

TYPE_DESCRIPTIONS = {
    "INTJ": ("The Architect",    "Strategic, independent, decisive. Natural leaders who see the big picture."),
    "INTP": ("The Logician",     "Innovative, analytical, objective. Driven by logic and endless curiosity."),
    "ENTJ": ("The Commander",    "Bold, imaginative, strong-willed. Always finding a way — or making one."),
    "ENTP": ("The Debater",      "Smart, curious, energetic. Can't resist an intellectual challenge."),
    "INFJ": ("The Advocate",     "Quiet, mystical, inspiring. The rarest type — idealistic yet decisive."),
    "INFP": ("The Mediator",     "Poetic, kind, altruistic. Always eager to help a good cause."),
    "ENFJ": ("The Protagonist",  "Charismatic, inspiring, empathetic. Natural-born leaders."),
    "ENFP": ("The Campaigner",   "Enthusiastic, creative, sociable. Sees life full of possibilities."),
    "ISTJ": ("The Logistician",  "Practical, fact-minded, reliable. The backbone of any group."),
    "ISFJ": ("The Defender",     "Dedicated, warm-hearted, observant. Always ready to protect loved ones."),
    "ESTJ": ("The Executive",    "Organized, honest, dedicated. Excellent administrators."),
    "ESFJ": ("The Consul",       "Caring, social, popular. Always eager to help."),
    "ISTP": ("The Virtuoso",     "Bold, practical, observant. Masters of all kinds of tools."),
    "ISFP": ("The Adventurer",   "Flexible, charming, artistic. Always eager to explore something new."),
    "ESTP": ("The Entrepreneur", "Smart, energetic, perceptive. Lives in the moment."),
    "ESFP": ("The Entertainer",  "Spontaneous, energetic, enthusiastic. Life's never boring around them."),
}

TYPE_TRAITS = {
    "INTJ": ["Strategic", "Independent", "Decisive", "Ambitious", "Private"],
    "INTP": ["Analytical", "Objective", "Reserved", "Theoretical", "Precise"],
    "ENTJ": ["Assertive", "Bold", "Efficient", "Energetic", "Confident"],
    "ENTP": ["Witty", "Curious", "Flexible", "Strategic", "Outspoken"],
    "INFJ": ["Insightful", "Principled", "Compassionate", "Visionary", "Private"],
    "INFP": ["Idealistic", "Empathetic", "Creative", "Curious", "Passionate"],
    "ENFJ": ["Charismatic", "Warm", "Reliable", "Empathetic", "Persuasive"],
    "ENFP": ["Enthusiastic", "Creative", "Sociable", "Optimistic", "Expressive"],
    "ISTJ": ["Reliable", "Thorough", "Organized", "Honest", "Calm"],
    "ISFJ": ["Supportive", "Patient", "Loyal", "Observant", "Hardworking"],
    "ESTJ": ["Organized", "Assertive", "Direct", "Dedicated", "Traditional"],
    "ESFJ": ["Caring", "Loyal", "Sociable", "Warm", "Sensitive"],
    "ISTP": ["Rational", "Practical", "Observant", "Reserved", "Versatile"],
    "ISFP": ["Gentle", "Sensitive", "Creative", "Spontaneous", "Adaptable"],
    "ESTP": ["Bold", "Rational", "Perceptive", "Direct", "Sociable"],
    "ESFP": ["Spontaneous", "Energetic", "Fun-loving", "Friendly", "Observant"],
}

MODEL_PATH = Path(__file__).parent / "mbti_model.pkl"

# ── Synthetic training data (used when no CSV dataset is present) ──────────────
SYNTHETIC_DATA = {
    "INTJ": [
        "I prefer to plan everything in advance. I love strategic thinking and long-term goals. I find small talk exhausting and prefer deep meaningful conversations.",
        "My mind is always working on abstract theories. I value knowledge and competence above all. I rarely share my feelings with others.",
        "I set high standards for myself. Independent thinking is very important to me. I approach problems with logic and systematic analysis.",
        "I enjoy solitude and intellectual challenges. I am future-oriented and driven by vision. Emotions rarely cloud my judgment.",
        "I prefer efficiency over socialising. I am decisive and confident in my plans. I find most social gatherings pointless.",
    ],
    "INTP": [
        "I love exploring theoretical ideas and asking why things work the way they do. Logic and reason are my foundation. I hate rigid rules.",
        "I spend hours thinking about abstract concepts. I am very curious and enjoy debating ideas. I often forget about practical matters.",
        "I question everything, always seeking truth. My mind jumps between topics constantly. I am more interested in ideas than people.",
        "I love math physics and philosophy. I value accuracy and precision. I tend to overthink simple decisions.",
        "I enjoy puzzles and intellectual challenges. I am not good at expressing emotions. I prefer reading and thinking alone.",
    ],
    "ENTJ": [
        "I am a natural leader who takes charge immediately. I love developing strategies and executing plans. I push myself and others to achieve goals.",
        "I speak directly and expect the same from others. I am driven by ambition and results. I have no patience for inefficiency.",
        "I thrive in positions of authority. I am energized by challenges and competition. I set ambitious goals and pursue them relentlessly.",
        "I love organizing people and resources. I can be blunt but I get things done. I am always thinking about how to improve systems.",
        "I am bold and confident in my decisions. I hate wasting time. I enjoy leading teams toward a vision.",
    ],
    "ENTP": [
        "I love brainstorming and debating all sides of an argument. Rules feel like obstacles. I generate ideas constantly and love challenging assumptions.",
        "I am energized by intellectual debate. I enjoy playing devil's advocate. I can see multiple perspectives simultaneously.",
        "I love coming up with new theories. I am quick witted and enjoy wordplay. I get bored with routine tasks easily.",
        "I thrive on intellectual sparring. I love questioning conventional wisdom. I often start projects but struggle to finish them.",
        "I enjoy creative problem solving. I am adaptable and spontaneous. I love connecting unrelated ideas into something new.",
    ],
    "INFJ": [
        "I have a deep sense of purpose and feel called to help others. I am very private but deeply empathetic. I see patterns in people and the world.",
        "I care deeply about my values and principles. I have rich inner world and vivid imagination. I often know how people feel before they say anything.",
        "I am driven by a vision for a better world. I prefer meaningful one on one conversations. I find small talk draining and pointless.",
        "I am very intuitive about people and situations. I am quietly determined to pursue my ideals. I feel deeply but share selectively.",
        "I want to make a difference in the world. I have strong moral convictions. I am both creative and organised.",
    ],
    "INFP": [
        "I am a dreamer who deeply values authenticity. I love creative writing poetry and art. I feel emotions very intensely and care about everyone.",
        "I am guided by my values and feelings. I love exploring ideas about human nature. I often feel misunderstood by others.",
        "I care deeply about making the world a better place. I prefer imagination over reality sometimes. I am very empathetic and sensitive.",
        "I love writing stories and expressing myself. I am idealistic and romantic. I struggle with criticism and conflict.",
        "I have a rich inner life and vivid imagination. I believe in the goodness of people. I am passionate about causes I believe in.",
    ],
    "ENFJ": [
        "I am passionate about helping others grow. I naturally take on leadership roles in groups. I am very attuned to people's emotions and needs.",
        "I am energized by connecting with people. I love motivating and inspiring others. I am organized and reliable.",
        "I care deeply about my relationships and community. I am warm and expressive. I often put others' needs before my own.",
        "I am a natural teacher and mentor. I love seeing people reach their potential. I am driven by a sense of purpose and meaning.",
        "I enjoy organizing events and bringing people together. I am empathetic and idealistic. I dislike conflict but will stand up for values.",
    ],
    "ENFP": [
        "I am enthusiastic about new ideas and possibilities. I love meeting new people and hearing their stories. Life is full of excitement and potential.",
        "I am very creative and love brainstorming. I get excited about starting new projects. I care deeply about people and their feelings.",
        "I am spontaneous and fun loving. I see connections everywhere. I love inspiring others with my ideas.",
        "I am energized by social interactions. I love exploring new places and ideas. I sometimes struggle to focus on one thing.",
        "I am passionate and expressive. I love creative projects and artistic expression. I value authenticity and emotional connection.",
    ],
    "ISTJ": [
        "I am reliable dependable and thorough. I believe in tradition and following established procedures. I complete my tasks diligently.",
        "I am organized and systematic in my approach. I value honesty and integrity above everything. I prefer facts over speculation.",
        "I am a hard worker who meets all deadlines. I prefer stability over change. I take my responsibilities very seriously.",
        "I follow rules and expect others to as well. I am practical and grounded in reality. I keep detailed records and notes.",
        "I am calm and composed under pressure. I prefer familiar routines. I am loyal and committed to those I care about.",
    ],
    "ISFJ": [
        "I love taking care of others and making sure everyone is comfortable. I am very detail oriented and remember important facts about people.",
        "I am warm and nurturing with a strong sense of duty. I prefer to work behind the scenes. I am deeply loyal to family and friends.",
        "I notice small details that others miss. I am very patient and supportive. I find it hard to say no to people I care about.",
        "I value harmony and avoid conflict whenever possible. I am hardworking and conscientious. I love traditions and creating a warm home.",
        "I am very observant of others' needs. I feel fulfilled when helping others. I prefer quiet and calm environments.",
    ],
    "ESTJ": [
        "I believe in order structure and following the rules. I am a natural administrator who gets things done. I value tradition and stability.",
        "I am direct honest and decisive. I expect commitment and responsibility from others. I am very organized and efficient.",
        "I like clear expectations and measurable results. I am a strong and dependable leader. I believe hard work is the key to success.",
        "I value punctuality and professionalism. I am practical and realistic. I am good at organizing people and resources.",
        "I take pride in doing my job well. I respect authority and established institutions. I am straightforward in my communication.",
    ],
    "ESFJ": [
        "I love being surrounded by people and making everyone feel welcome. I am warm generous and caring. I work hard to maintain harmony.",
        "I care deeply about my relationships. I notice when people are upset. I love hosting gatherings and creating community.",
        "I am very attentive to others' needs and feelings. I am loyal and supportive. I find meaning in helping others.",
        "I enjoy traditions and celebrating milestones. I am sociable and popular in my community. I am sensitive to criticism.",
        "I value cooperation and teamwork. I am dependable and responsible. I go out of my way to help others.",
    ],
    "ISTP": [
        "I love working with my hands and figuring out how things work. I am calm in crisis situations. I prefer action over theory.",
        "I am logical and rational but also spontaneous. I enjoy physical activities and tools. I am very observant of my environment.",
        "I solve problems practically and efficiently. I dislike unnecessary rules and bureaucracy. I am private and independent.",
        "I am adaptable and resourceful. I enjoy troubleshooting mechanical problems. I prefer to work alone.",
        "I am direct and action oriented. I am skilled at understanding systems. I live in the present moment.",
    ],
    "ISFP": [
        "I am gentle and sensitive with a love for beauty and art. I live in the present and enjoy sensory experiences. I am very in tune with my feelings.",
        "I love nature animals and creative expression. I am easy going and accepting. I prefer small circles of close friends.",
        "I am artistic and appreciate aesthetics. I hate conflict and confrontation. I am spontaneous and enjoy new experiences.",
        "I am very empathetic and caring. I express myself through art music or crafts. I am flexible and open minded.",
        "I love experiencing the world through my senses. I am loyal and devoted. I prefer to show love through actions.",
    ],
    "ESTP": [
        "I love action excitement and living in the moment. I am bold and direct. I learn best by doing not reading.",
        "I am energetic and love being around people. I am quick thinking in emergencies. I enjoy risk taking and challenges.",
        "I am observant and pragmatic. I enjoy debating and competitive activities. I am charming and persuasive.",
        "I love trying new things and taking risks. I am very practical. I get bored with theory and abstraction.",
        "I am direct and straight to the point. I thrive in fast paced environments. I enjoy sports and outdoor activities.",
    ],
    "ESFP": [
        "I love being the center of attention and making others laugh. I am spontaneous and fun loving. Every day is an adventure.",
        "I am enthusiastic about life and people. I enjoy parties and social events. I am very generous and caring.",
        "I live in the present and follow my heart. I am very energetic. I love performing entertaining and making memories.",
        "I am playful warm and affectionate. I hate boredom. I get excited about new experiences and meeting new people.",
        "I am very sociable and enjoy being in large groups. I am optimistic and cheerful. I bring energy wherever I go.",
    ],
}


# ── Preprocessing ──────────────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"[^a-z\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ── Build / load model ─────────────────────────────────────────────────────────
def build_model(csv_path: str | None = None):
    from sklearn.pipeline import Pipeline
    from sklearn.linear_model import LogisticRegression
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.multiclass import OneVsRestClassifier

    texts, labels = [], []

    if csv_path and Path(csv_path).exists():
        import pandas as pd
        log.info(f"Loading dataset from {csv_path}")
        df = pd.read_csv(csv_path)
        df.columns = [c.lower() for c in df.columns]
        for _, row in df.iterrows():
            t = clean_text(str(row.get("posts", "")))
            l = str(row.get("type", "")).upper().strip()
            if l in MBTI_TYPES and len(t) > 50:
                texts.append(t)
                labels.append(l)
        log.info(f"Loaded {len(texts)} samples from CSV")
    else:
        log.info("No CSV found — using synthetic training corpus")
        for mbti_type, samples in SYNTHETIC_DATA.items():
            for sample in samples:
                texts.append(clean_text(sample))
                labels.append(mbti_type)

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=15000,
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
        )),
        ("clf", LogisticRegression(
            max_iter=1000,
            C=1.0,
            solver="lbfgs",
        )),
    ])

    pipeline.fit(texts, labels)
    log.info("Model trained successfully")

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(pipeline, f)
    log.info(f"Model saved → {MODEL_PATH}")
    return pipeline


def load_model(csv_path: str | None = None):
    if MODEL_PATH.exists():
        log.info(f"Loading cached model from {MODEL_PATH}")
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)
    return build_model(csv_path)


# ── Prediction ─────────────────────────────────────────────────────────────────
def predict(model, text: str) -> dict:
    cleaned = clean_text(text)
    if len(cleaned.split()) < 5:
        return {"error": "Please enter at least a few sentences for a meaningful prediction."}

    probs = model.predict_proba([cleaned])[0]
    classes = model.classes_

    # Top-5 with probabilities
    top_indices = np.argsort(probs)[::-1][:5]
    top5 = [
        {"type": classes[i], "prob": round(float(probs[i]) * 100, 1)}
        for i in top_indices
    ]

    predicted = top5[0]["type"]
    name, desc = TYPE_DESCRIPTIONS[predicted]
    traits = TYPE_TRAITS[predicted]

    # Dimension scores (E/I, N/S, T/F, J/P)
    dims = compute_dimensions(classes, probs)

    return {
        "type": predicted,
        "name": name,
        "description": desc,
        "traits": traits,
        "top5": top5,
        "dimensions": dims,
        "confidence": top5[0]["prob"],
    }


def compute_dimensions(classes, probs) -> dict:
    """Aggregate probabilities across the 4 MBTI dimension axes."""
    dim_map = {"E": 0, "I": 0, "N": 0, "S": 0, "T": 0, "F": 0, "J": 0, "P": 0}
    for cls, p in zip(classes, probs):
        for ch in cls:
            dim_map[ch] += p

    total_ei = dim_map["E"] + dim_map["I"] + 1e-9
    total_ns = dim_map["N"] + dim_map["S"] + 1e-9
    total_tf = dim_map["T"] + dim_map["F"] + 1e-9
    total_jp = dim_map["J"] + dim_map["P"] + 1e-9

    return {
        "EI": round(dim_map["E"] / total_ei * 100),
        "NS": round(dim_map["N"] / total_ns * 100),
        "TF": round(dim_map["T"] / total_tf * 100),
        "JP": round(dim_map["J"] / total_jp * 100),
    }
