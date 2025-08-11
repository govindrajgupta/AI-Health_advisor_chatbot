#!/usr/bin/env python3
"""
Test script for AI Medical Advisor emergency detection
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app import detect_emergency_keywords, is_health_related

def test_emergency_detection():
    """Test emergency detection accuracy"""
    print("Testing Emergency Detection:")
    print("=" * 40)
    
    # These should NOT trigger emergency alert
    non_emergency_questions = [
        "but why?",
        "how so?",
        "what do you mean?",
        "can you explain?",
        "I have a mild headache",
        "what causes common cold?",
        "tips for better sleep"
    ]
    
    # These SHOULD trigger emergency alert
    emergency_questions = [
        "I'm having a heart attack",
        "I can't breathe properly",
        "severe chest pain right now",
        "I think I'm having a stroke",
        "unconscious person needs help",
        "severe allergic reaction happening"
    ]
    
    print("Non-emergency questions (should be FALSE):")
    for question in non_emergency_questions:
        result = detect_emergency_keywords(question)
        status = "✓ PASS" if not result else "✗ FAIL"
        print(f"{status}: '{question}' -> {result}")
    
    print("\nEmergency questions (should be TRUE):")
    for question in emergency_questions:
        result = detect_emergency_keywords(question)
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status}: '{question}' -> {result}")

def test_health_detection():
    """Test health-related question detection"""
    print("\n\nTesting Health-Related Detection:")
    print("=" * 40)
    
    health_questions = [
        "I have a fever and headache",
        "what are diabetes symptoms?",
        "how to lower blood pressure?",
        "is this medication safe?",
        "im getting heaviness in my chest",
        "i feel tired all the time",
        "my stomach hurts",
        "experiencing back pain"
    ]
    
    non_health_questions = [
        "thanks",
        "what is the weather?",
        "how to cook pasta?",
        "efe",
        "dfs"
    ]
    
    print("Health questions (should be TRUE):")
    for question in health_questions:
        result = is_health_related(question)
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status}: '{question}' -> {result}")
    
    print("\nNon-health questions (should be FALSE):")
    for question in non_health_questions:
        result = is_health_related(question)
        status = "✓ PASS" if not result else "✗ FAIL"
        print(f"{status}: '{question}' -> {result}")
    
    print("\nFollow-up questions (context dependent):")
    follow_up_questions = ["but why?", "how so?", "what do you mean?"]
    for question in follow_up_questions:
        result = is_health_related(question)
        print(f"'{question}' -> {result} (should be FALSE without context)")

if __name__ == "__main__":
    test_emergency_detection()
    test_health_detection()
    print("\n" + "=" * 40)
    print("Testing completed!")
