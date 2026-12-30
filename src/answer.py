import ollama

from search import chunks as all_chunks, prepare, search

# MODEL = "llama3.2:3b"
MODEL = "llama3.1:8b"
REFUSAL = "I can't answer that from the drug labels I have."

SYSTEM = f"""You answer questions about medicines using ONLY the numbered sources.
Rules:
- After each claim, cite its source number like [1].
- Do not use outside knowledge.
- Keep the strength of the source. "Increases risk" or "monitor closely" does NOT mean "do not take".
- Do not start with Yes or No unless a source clearly says it.
- Sources use medical terms. Match everyday words to them, for example "swelling" means "edema".
- If the sources do not answer the question, reply exactly: {REFUSAL}
- Use short, simple sentences.
- Never answer with only Yes or No. State in a full sentence what the source says.
- For side effects, list the most common first. Say which dose group a percentage is from, and give the placebo figure."""


def answer(question):
    question, _ = prepare(question)
    chunks = [c for _, c in search(question, k=5, mode="rerank")]
    table_drugs = {c["drug"] for c in chunks if "-table-" in c["id"]}
    chunks += [c for c in all_chunks
               if "-table-" in c["id"] and c["drug"] in table_drugs and c not in chunks]
    sources = "\n\n".join(f"[{n}] {c['text']}" for n, c in enumerate(chunks, start=1))
    response = ollama.chat(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Sources:\n{sources}\n\nQuestion: {question}"},
        ],
        # temperature 0 reduces randomness; num_ctx makes room for all 5 chunks
        options={"temperature": 0, "num_ctx": 8192},
    )
    return response["message"]["content"], chunks


if __name__ == "__main__":
    while question := input("\nQuestion (Enter to quit): ").strip():
        text, chunks = answer(question)
        print(f"\n{text}\n\nSources:")
        for n, c in enumerate(chunks, start=1):
            print(f"  [{n}] {c['drug']} - {c['section'].replace('_', ' ')}")
        print("\nThis is not medical advice. Ask a doctor or pharmacist.")