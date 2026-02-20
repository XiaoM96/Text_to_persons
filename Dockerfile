FROM python:3.11-slim

WORKDIR /app

# Copy the entire app directory
COPY app/ /app/app/

# Install requirements
RUN pip install --no-cache-dir -r /app/app/requirements.txt

# Download spaCy language models (English and Danish only)
RUN python -m spacy download en_core_web_sm
RUN python -m spacy download da_core_news_sm

EXPOSE 8000

# Run the FastAPI app from the app.extract_persons module
CMD ["uvicorn", "app.extract_persons:app", "--host", "0.0.0.0", "--port", "8000"]