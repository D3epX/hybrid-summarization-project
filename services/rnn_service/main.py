from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

app = FastAPI()
# multilingual embedding model for Arabic support
model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

class TextReq(BaseModel):
    text: str

@app.post('/embed')
async def embed(req: TextReq):
    text = req.text or ''
    # For long documents, we compute a single embedding by encoding the whole text.
    embeddings = model.encode([text], show_progress_bar=False)
    vec = embeddings[0]
    # return a small sample for display (first 256 floats)
    small = vec[:256].tolist()
    return {'embedding_dim': len(vec), 'sample_vector': small}
