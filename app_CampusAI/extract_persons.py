import json
import logging
from fastapi import FastAPI
from pydantic import BaseModel
import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

class TextInput(BaseModel):
    text: str


def extract_persons(text: str) -> list[str]:
    """
    Extract person names from the given text using OpenAI API.
    
    Args:
        text: The input text to extract person names from
        
    Returns:
        A list of person names found in the text
    """
    logger.info(f"Starting person extraction for text: {text[:50]}...")
    
    # Load environment variables - try shared .env first, then check if already set
    CAMPUSAI_API_KEY = os.getenv("CAMPUSAI_API_KEY")
    
    # If not set, try loading from .env file (for local development)
    if not CAMPUSAI_API_KEY:
        # Handle both Windows and Linux/WSL paths
        if sys.platform.startswith('win'):
            env_path = Path(r"C:\Users\xiama\Desktop\Hobby\LLM_course\campusAI\.env")
        else:
            env_path = Path("/mnt/c/Users/xiama/Desktop/Hobby/LLM_course/campusAI/.env")
        
        # If the shared .env doesn't exist, try local .env
        if not env_path.exists():
            env_path = Path(__file__).parent.parent / ".env"
        
        if env_path.exists():
            load_dotenv(dotenv_path=env_path)
            CAMPUSAI_API_KEY = os.getenv("CAMPUSAI_API_KEY")
    
    CAMPUSAI_MODEL = os.getenv("CAMPUSAI_MODEL")
    CAMPUSAI_API_URL = os.getenv("CAMPUSAI_API_URL")
    
    if not CAMPUSAI_API_KEY:
        raise ValueError("CAMPUSAI_API_KEY not found. Set it in environment or .env file")
    
    if not CAMPUSAI_API_URL:
        raise ValueError("CAMPUSAI_API_URL not found. Set it in environment or .env file")
    
    # Validate URL format
    if not (CAMPUSAI_API_URL.startswith("http://") or CAMPUSAI_API_URL.startswith("https://")):
        raise ValueError(f"CAMPUSAI_API_URL must start with http:// or https://. Got: '{CAMPUSAI_API_URL}'")

    client = OpenAI(
        api_key=CAMPUSAI_API_KEY,
        base_url=CAMPUSAI_API_URL,
        timeout=120.0  # 2 minute timeout for slow API
    )

    prompt = f"""Extract person names from this text. Return ONLY the names separated by commas, nothing else.

Text: {text}"""

    history = [
        {"role": "system", "content": "You extract person names from text. Return only names separated by commas, no explanations."},
        {"role": "user", "content": prompt}
    ]
    
    logger.info(f"Calling CampusAI API with model: {CAMPUSAI_MODEL}")
    try:
        response = client.chat.completions.create(
            model=CAMPUSAI_MODEL,
            messages=history,
            stream=False,
            temperature=0,  # More deterministic
            max_tokens=100  # Limit response length since we only need names
        )
        logger.info("Received response from API")
    except Exception as e:
        logger.error(f"API call failed: {str(e)}")
        raise
    
    reply = response.choices[0].message.content
    logger.info(f"API reply: {reply}")
    
    # Parse the reply and extract names
    if reply:
        names = [name.strip() for name in reply.split(",") if name.strip()]
        logger.info(f"Extracted names: {names}")
        return names
    logger.info("No names found")
    return []


@app.post("/v1/extract-persons")
def extract_persons_endpoint(text: TextInput):
    """
    FastAPI endpoint to extract persons from text.
    """
    logger.info(f"Endpoint called with text: {text.text[:50]}...")
    persons = extract_persons(text.text)
    
    # Save the result as a JSON file
    with open("persons.json", "w") as f:
        json.dump({"persons": persons}, f, indent=2)
    
    logger.info(f"Returning {len(persons)} persons")
    return {"persons": persons, "message": "Persons extracted and saved to persons.json"}
