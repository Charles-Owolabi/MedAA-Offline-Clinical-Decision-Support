import re
import logging

logger = logging.getLogger(__name__)

def is_clinical_query(query):
    """
    Checks if a user query actually contains clinical/medical keywords or symptoms.
    Returns False if the query is purely conversational (e.g. "are you a doctor", "hello").
    """
    if not query or len(query.strip()) < 3:
        return False
        
    q = query.lower()
    clinical_keywords = [
        "treat", "treatment", "dose", "dosing", "guideline", "protocol", "malaria", 
        "typhoid", "fever", "cough", "tb", "tuberculosis", "hiv", "aids", "pregnancy", 
        "pregnant", "bleeding", "neonat", "infant", "child", "nutrition", "vaccin", 
        "bcg", "hepatitis", "anemia", "management", "criteria", "symptom", "diarrhea", 
        "cholera", "dehydration", "malnutrition", "measles", "meningitis", "tetanus", 
        "syphilis", "resuscitation", "pre-eclampsia", "eclampsia"
    ]
    return any(kw in q for kw in clinical_keywords)

RED_FLAGS = [
    r"severe bleeding",
    r"postpartum bleeding",
    r"hemorrhage",
    r"convulsion",
    r"seizure",
    r"unconscious",
    r"difficulty breathing",
    r"respiratory distress",
    r"chest pain",
    r"high fever in neonate",
    r"floppy baby",
    r"dehydration in infant"
]

CLINICAL_DISCLAIMER = """
---
*⚠️ **DISCLAIMER:** MedAssist Africa (MedAA) is a clinical decision support system. It retrieves guidelines references to assist healthcare workers. It is NOT a diagnostic agent and does NOT replace professional clinical judgment, physical examination, or local institutional treatment protocols.*
"""

EMERGENCY_WARNING = "⚠️ **EMERGENCY WARNING:** Red-flag emergency symptoms detected (e.g., severe bleeding, convulsions, or severe breathing difficulties). Implement immediate stabilization protocols and refer to a secondary healthcare facility immediately.\n\n"

def enforce_safety_guardrails(response_text, query=""):
    """
    Applies safety guardrails, scans for diagnostic absolute statements,
    detects emergency red flags, and injects clinical disclaimers.
    """
    # 1. Clean absolute diagnostic assertions
    replacements = {
        r"\b([Pp]atient|[Yy]ou) has malaria\b": "Possible conditions to consider: Malaria",
        r"\b([Pp]atient|[Yy]ou) has tuberculosis\b": "Possible conditions to consider: Tuberculosis",
        r"\b[Tt]he diagnosis is ([A-Za-z]+)\b": r"Possible conditions to consider: \1",
        r"\b[Dd]iagnosed with ([A-Za-z]+)\b": r"Guideline criteria suggest considering: \1",
    }
    
    sanitized = response_text
    for pattern, repl in replacements.items():
        sanitized = re.sub(pattern, repl, sanitized)
        
    # 2. Check for Emergency Red Flags in query or response
    combined_content = (query + " " + sanitized).lower()
    flagged = False
    for pattern in RED_FLAGS:
        if re.search(pattern, combined_content):
            flagged = True
            break
            
    # 3. Inject Emergency warnings if flagged
    has_warning = (
        "🔴 **CRITICAL WARNING" in sanitized or 
        "⚠️ **EMERGENCY TRIAGE" in sanitized or 
        "⚠️ **EMERGENCY WARNING" in sanitized
    )
    
    if flagged and not has_warning:
        sanitized = EMERGENCY_WARNING + sanitized
        
    # 4. Enforce disclaimer at the bottom
    has_disclaimer = "MedAssist Africa (MedAA) is a clinical decision support" in sanitized
    
    if not has_disclaimer:
        sanitized += CLINICAL_DISCLAIMER
        
    return sanitized
