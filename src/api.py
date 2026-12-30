from fastapi import FastAPI
from pydantic import BaseModel, Field

from answer import answer
from pathlib import Path

from fastapi.responses import FileResponse

app = FastAPI(title="Drug Information Assistant")


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)

@app.get("/")
def home():
    return FileResponse(Path(__file__).parent / "index.html")

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(body: Question):
    text, chunks = answer(body.question)
    return {
        "answer": text,
        "sources": [
            {"n": n, "drug": c["drug"], "section": c["section"], "text": c["text"]}
            for n, c in enumerate(chunks, start=1)
        ],
        "disclaimer": "Not medical advice. For swelling of the face or lips, "
                      "or trouble breathing, get emergency care.",
    }