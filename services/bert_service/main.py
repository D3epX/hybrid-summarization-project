from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
import nltk
nltk.download('punkt')
nltk.download('punkt_tab')
from nltk.tokenize import sent_tokenize

app = FastAPI()

# Use multilingual summarization model (mT5 small)
MODEL_NAME = 'google/mt5-small'

# Load model & tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
print(f"Device set to use {device}")

class TextReq(BaseModel):
    text: str

def chunk_text_by_chars(text, max_chars=1000):
    """Simple chunking by character length, respecting sentence boundaries"""
    sentences = sent_tokenize(text)
    chunks = []
    current = ''
    for s in sentences:
        if len(current) + len(s) + 1 <= max_chars:
            current = current + ' ' + s if current else s
        else:
            if current:
                chunks.append(current)
            current = s
    if current:
        chunks.append(current)
    return chunks

def generate_summary(text, max_length=150, min_length=30):
    """Generate summary using mT5 with proper task prefix"""
    # Add task prefix for T5/mT5 models
    input_text = "summarize: " + text
    
    # Tokenize input
    inputs = tokenizer(
        input_text,
        return_tensors="pt",
        max_length=512,
        truncation=True,
        padding=True
    ).to(device)
    
    # Generate summary with proper parameters
    summary_ids = model.generate(
        inputs["input_ids"],
        max_length=max_length,
        min_length=min_length,
        num_beams=4,                # Beam search for better quality
        repetition_penalty=2.5,      # Prevent repetition
        length_penalty=1.0,
        early_stopping=True,
        no_repeat_ngram_size=3       # Avoid repeating 3-grams
    )
    
    # Decode summary
    summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    return summary

@app.post('/summarize')
async def summarize(req: TextReq):
    text = req.text or ''
    if not text.strip():
        return {'summary': ''}
    
    # Chunk large documents
    chunks = chunk_text_by_chars(text, max_chars=1000)
    summaries = []
    
    # Summarize each chunk
    for chunk in chunks:
        summary = generate_summary(chunk, max_length=150, min_length=30)
        summaries.append(summary)
    
    # If multiple chunks, create final summary from chunk summaries
    if len(summaries) > 1:
        joined = ' '.join(summaries)
        final_summary = generate_summary(joined, max_length=200, min_length=50)
    else:
        final_summary = summaries[0]
    
    return {'summary': final_summary, 'chunks': len(chunks)}

@app.get('/health')
async def health():
    return {'status': 'ok'}
