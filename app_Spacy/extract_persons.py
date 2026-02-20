import json
import logging
from fastapi import FastAPI
from pydantic import BaseModel
import spacy

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load spaCy models for English and Danish
models = {}

try:
    models['en'] = spacy.load("en_core_web_sm")
    logger.info("Loaded spaCy model: en_core_web_sm")
except OSError:
    logger.warning("Model 'en_core_web_sm' not found. Downloading...")
    import subprocess
    subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"])
    models['en'] = spacy.load("en_core_web_sm")
    logger.info("Downloaded and loaded spaCy model: en_core_web_sm")

try:
    models['da'] = spacy.load("da_core_news_sm")
    logger.info("Loaded spaCy model: da_core_news_sm")
except OSError:
    logger.warning("Model 'da_core_news_sm' not found. Downloading...")
    import subprocess
    subprocess.run(["python", "-m", "spacy", "download", "da_core_news_sm"])
    models['da'] = spacy.load("da_core_news_sm")
    logger.info("Downloaded and loaded spaCy model: da_core_news_sm")


def detect_language(text: str) -> str:
    """
    Detect if text is Danish or English using simple heuristics.
    
    Args:
        text: The input text
        
    Returns:
        'da' for Danish, 'en' for English (default)
    """
    # Common Danish words/patterns
    danish_words = ['og', 'er', 'det', 'som', 'på', 'med', 'til', 'af', 'for', 'de', 
                    'deltog', 'mødtes', 'besøgte', 'holdt', 'nævnes', 'kom', 'sagde']
    
    text_lower = text.lower()
    
    # Count Danish-specific characters
    danish_chars = text.count('æ') + text.count('ø') + text.count('å')
    
    # Count common Danish words
    danish_word_count = sum(1 for word in danish_words if f' {word} ' in f' {text_lower} ')
    
    # If we have Danish characters or multiple Danish words, classify as Danish
    if danish_chars > 0 or danish_word_count >= 2:
        return 'da'
    
    return 'en'


# Common titles to remove from person names
TITLES = [
    "Mr", "Mr.", "Mrs", "Mrs.", "Ms", "Ms.", "Miss",
    "Dr", "Dr.", "Prof", "Prof.", "Professor",
    "Sir", "Madam", "Lord", "Lady", "Rev", "Rev.",
    "Hon", "Hon.", "Honorable"
]


def remove_title(name: str) -> str:
    """Remove common titles from the beginning of a name."""
    parts = name.split()
    if len(parts) > 1 and parts[0] in TITLES:
        return " ".join(parts[1:])
    return name

app = FastAPI()

class TextInput(BaseModel):
    text: str
    language: str | None = None  # Optional: "en" or "da", or None for auto-detect


def extract_persons(text: str, language: str | None = None) -> list[str]:
    """
    Extract person names from the given text using spaCy NER.
    
    Args:
        text: The input text to extract person names from
        language: Optional language code ("en" or "da"). 
                 If None, language will be auto-detected.
        
    Returns:
        A list of person names found in the text (with titles removed)
    """
    logger.info(f"Starting person extraction for text: {text[:50]}...")
    
    # Detect or use specified language
    if language is None:
        language = detect_language(text)
        logger.info(f"Auto-detected language: {language}")
    else:
        logger.info(f"Using specified language: {language}")
    
    # Validate language
    if language not in models:
        logger.warning(f"Language '{language}' not supported. Falling back to English.")
        language = 'en'
    
    # Get appropriate model
    nlp = models[language]
    
    # Process the text with spaCy
    doc = nlp(text)
    
    # Collect person names with their positions
    person_positions = []
    for ent in doc.ents:
        if ent.label_ == "PERSON":
            person_positions.append((ent.start, remove_title(ent.text)))
    
    # Additional heuristic: Look for "PROPN and PROPN/entity" pattern
    # This catches cases like "Einstein and von Neumann"
    for i in range(len(doc) - 2):
        if doc[i + 1].text.lower() == "and":
            token_before = doc[i]
            token_after = doc[i + 2]
            
            # Check if token before is a proper noun
            if token_before.pos_ == "PROPN":
                # Check if token after is a proper noun OR part of a person entity
                is_person_context = (
                    token_after.pos_ == "PROPN" or
                    any(ent.start <= i + 2 < ent.end and ent.label_ == "PERSON" for ent in doc.ents)
                )
                
                if is_person_context:
                    name1 = token_before.text
                    
                    # Check if name1 is already recognized as non-person entity
                    name1_is_other = any(ent.text == name1 and ent.label_ not in ["PERSON", ""] 
                                        for ent in doc.ents)
                    
                    if not name1_is_other:
                        # Check if already in persons
                        names_found = [p[1] for p in person_positions]
                        
                        if name1 not in names_found:
                            person_positions.append((i, name1))
    
    # Sort by position and extract names
    person_positions.sort(key=lambda x: x[0])
    persons = [name for _, name in person_positions]
    
    logger.info(f"Extracted {len(persons)} person(s): {persons}")
    return persons


@app.post("/v1/extract-persons")
def extract_persons_endpoint(text: TextInput):
    """
    FastAPI endpoint to extract persons from text.
    Supports multiple languages through auto-detection or explicit specification.
    """
    logger.info(f"Endpoint called with text: {text.text[:50]}...")
    persons = extract_persons(text.text, text.language)
    
    # Save the result as a JSON file
    with open("persons.json", "w") as f:
        json.dump({"persons": persons}, f, indent=2)
    
    logger.info(f"Returning {len(persons)} persons")
    return {"persons": persons, "message": "Persons extracted and saved to persons.json"}
