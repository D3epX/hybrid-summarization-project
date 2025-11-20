from fastapi import FastAPI
from pydantic import BaseModel
from keybert import KeyBERT

app = FastAPI()
# Use a multilingual sentence-transformers model so Arabic is supported
model = KeyBERT('paraphrase-multilingual-MiniLM-L12-v2')

class TextReq(BaseModel):
    text: str

@app.post('/extract')
async def extract(req: TextReq):
    text = req.text or ''
    # KeyBERT supports multilingual models; extract keywords (Arabic-safe)
    keywords = model.extract_keywords(text, keyphrase_ngram_range=(1,2), stop_words=None, top_n=30)
    return {'keywords': [k for k,score in keywords]}
