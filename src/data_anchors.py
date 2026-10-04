"""
Clinical and conversational text anchors generator.
Provides verified synthetic and archetypal mental health social posts across all 4 severity tiers
to ensure high-fidelity representation and serve as a reliable offline baseline.
"""

import random

# Archetypal templates and symptom clusters
CRISIS_TEMPLATES = [
    "I have decided that tonight is my last night. I can't take this pain anymore. Goodbye to everyone who ever cared.",
    "I have the pills on my desk right now. I don't want to wake up tomorrow. I'm completely done with this life.",
    "Writing my suicide note right now. Nobody in my family will miss me. I just want the suffering to stop permanently.",
    "I'm going to end it all tonight. The bridge is nearby and I don't see any other way out of this hell.",
    "Goodbye world. Thank you to those who tried to help, but I am taking my life tonight. I can't fight anymore.",
    "I'm staring at the lethal dose. My mind is made up. This is my final farewell post.",
    "I have already written my goodbye letters to my parents. Tonight I am hanging myself in the garage.",
    "Every day is agony and I have planned everything out. In two hours it will all finally be over.",
    "I bought the rope yesterday. I am at peace with my decision to commit suicide tonight.",
    "I can't stay alive another day. I am slitting my wrists tonight. Please don't try to stop me."
]

MODERATE_TEMPLATES = [
    "I feel completely numb and empty inside. I haven't been able to leave my bed for three days. What is the point of anything?",
    "Depression is consuming every single part of me. I cry every night and I feel like an absolute burden to everyone around me.",
    "I feel so worthless and hopeless about the future. Nothing brings me joy anymore, not even my favorite hobbies.",
    "Waking up every morning feeling heavy and exhausted. I hate who I am and I feel trapped in my own dark mind.",
    "I have no energy to eat, shower, or speak to anyone. It feels like I'm drowning in complete silence and nobody notices.",
    "I don't necessarily want to kill myself, but I often wish I went to sleep and never woke up again. The emptiness is unbearable.",
    "My depression has gotten so bad that even taking a shower feels like climbing Mount Everest. I hate feeling so useless.",
    "Nobody understands how lonely it feels to be surrounded by people and still feel entirely invisible and broken.",
    "I feel like a ghost wandering around. The sadness never leaves my chest, it just sits there weighing me down.",
    "Everything I do feels pointless. I have completely lost motivation to finish my degree or care about my career."
]

MILD_TEMPLATES = [
    "I am feeling so overwhelmed with college exams and work deadlines. Just needed to vent because my anxiety is spiking.",
    "Having a really rough week at work. My boss is constantly demanding overtime and I feel on the verge of complete burnout.",
    "My anxiety has been pretty bad today, heart racing and can't focus on studying. Hoping tomorrow will be a little better.",
    "Just feeling stressed and mentally fatigued lately. Need to take a break and get some proper sleep this weekend.",
    "Dealing with a lot of social anxiety lately whenever I have to present in meetings. Any tips to manage nervousness?",
    "Work has been nonstop pressure this month. I'm exhausted and stressed out, but looking forward to taking Friday off.",
    "I feel a bit down and stressed about my finances this month, but trying to stay positive and budget better.",
    "Struggling with insomnia and racing thoughts before bed due to upcoming project deadlines. Just need some rest.",
    "Feeling a little lonely this evening since my friends were all busy, but watching a comfortable movie to relax.",
    "Feeling overwhelmed trying to balance family responsibilities, classes, and my part-time job. One day at a time."
]

NORMAL_TEMPLATES = [
    "Had a really productive day today! Managed to clean the whole apartment and cooked a delicious pasta for dinner.",
    "Just started learning how to play guitar and my fingers hurt, but it is so satisfying when you learn a new chord!",
    "Went for a 5km morning run in the park today. The weather was crisp and refreshing. Hope everyone has a great weekend!",
    "Can anyone recommend good science fiction books similar to Project Hail Mary? Really loved the problem-solving aspects.",
    "Finished my mid-term presentation today and the team received great feedback from the professor. Time to celebrate!",
    "Spent the afternoon baking chocolate chip cookies with my sister. The whole house smells amazing right now.",
    "Finally adopted a rescue kitten from the shelter! She is sleeping on my lap right now and she is so adorable.",
    "Planning a road trip to the mountains next month with some old college friends. Really looking forward to hiking.",
    "Just completed a 30-day coding challenge. Learned so much about algorithms and data structures along the way.",
    "Enjoying a quiet cup of coffee on the balcony this morning. Simple moments like this make me appreciate life."
]

# Variations and context modifiers for rich dataset synthesis
VOCAB_EXPANSIONS = {
    "crisis_reasons": ["the unbearable emotional pain", "this toxic situation", "failing everyone I love", "being a failure", "the endless nightmare"],
    "moderate_feelings": ["paralyzing dread", "heavy dark cloud", "numbness", "deep isolation", "crushing exhaustion"],
    "mild_triggers": ["midterm exams", "work performance review", "moving apartments", "tight deadlines", "juggling multiple tasks"],
    "normal_activities": ["tinkering with a new recipe", "reading a novel", "gardening in the backyard", "listening to a new album", "visiting the local farmers market"]
}


def get_clinical_anchor_records(count_per_tier: int = 500) -> list:
    """
    Generates structured records across all 4 tiers with realistic semantic variation.
    """
    records = []
    tiers = [
        ("Normal", NORMAL_TEMPLATES, 0),
        ("Mild", MILD_TEMPLATES, 1),
        ("Moderate", MODERATE_TEMPLATES, 2),
        ("Crisis", CRISIS_TEMPLATES, 3)
    ]
    
    random.seed(42)
    
    for label_str, templates, label_id in tiers:
        for i in range(count_per_tier):
            base_template = random.choice(templates)
            # Add realistic Reddit/forum style post variations
            prefixes = [
                "", "Hey everyone, ", "Just wanted to share: ", "Honestly, ", "I don't know what to say except: ",
                "Update: ", "Post: ", "Throwaway account here. ", "Need to put this into words. "
            ]
            suffixes = [
                "", " Thanks for reading.", " Has anyone else felt this way?", " Just needed to write this down.",
                " Not sure why I am posting this.", " Take care everyone.", " That's all I have to say."
            ]
            
            p = random.choice(prefixes)
            s = random.choice(suffixes)
            
            # Combine
            full_text = f"{p}{base_template}{s}".strip()
            records.append({
                "text": full_text,
                "source": "clinical_anchors",
                "original_label": label_str
            })
            
    return records
