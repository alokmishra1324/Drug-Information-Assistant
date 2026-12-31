import ollama
import re

from side_effects import side_effect_list
from search import chunks as all_chunks, prepare, search

# MODEL = "llama3.2:3b"
MODEL = "llama3.1:8b"
REFUSAL = "I can't answer that from the drug labels I have."

SYSTEM = f"""You answer questions about drugs using only the numbered sources.
Rules:
- Cite sources with their numbers, like [1].
- Use no outside knowledge. Never write a number that is not in the sources.
- Keep the strength of the source: "may" stays "may".
- Do not start with Yes or No unless a source says it. Always answer in full sentences.
- Sources use medical terms, for example edema means swelling.
- Never tell the reader to stop or change a medicine on their own. Tell them to talk to a doctor.
- Answer only what was asked, in short simple sentences.
- For "Can I" questions, a warning, interaction or contraindication counts as an answer. State what the source says.
- If the sources do not cover the drug asked about, or say nothing on the topic asked about, reply exactly: {REFUSAL}"""

SIDE_EFFECT_RULES = """
- First write "Serious warnings:" naming the serious risks found in the sources, in at most 3 short points.
- Then write "Common side effects:" and list only effects and figures that appear in the sources."""

def generate(question):
    question, _ = prepare(question)
    chunks = [c for _, c in search(question, k=5, mode="rerank")]
    table_drugs = {c["drug"] for c in chunks if "-table-" in c["id"]}
    chunks += [c for c in all_chunks
               if "-table-" in c["id"] and c["drug"] in table_drugs and c not in chunks]
    sources = "\n\n".join(f"[{n}] {c['text']}" for n, c in enumerate(chunks, start=1))
    response = ollama.chat(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM + (SIDE_EFFECT_RULES if "side effect" in question.lower() else "")},
            {"role": "user", "content": f"Sources:\n{sources}\n\nQuestion: {question}"},
        ],
        # temperature 0 reduces randomness; num_ctx makes room for all 5 chunks
        options={"temperature": 0, "num_ctx": 8192},
    )
    return response["message"]["content"], chunks


def boxed_warning(question, hits):
    _, drugs = prepare(question)
    lines = []
    for drug in sorted(drugs):
        chunk = next((c for c in all_chunks
                      if c["drug"] == drug and c["section"] == "boxed_warning"), None)
        if chunk:
            if chunk not in hits:
                hits.append(chunk)
            body = chunk["text"].split("\n", 1)[-1]
            start = " ".join(re.split(r"(?<=\.)\s+", body)[:2])
            lines.append(f"Boxed warning for {drug} (the FDA's strongest warning): "
                         f"{start} [{hits.index(chunk) + 1}]")
    return "\n".join(lines)


def answer(question):
    text, hits = generate(question)
    if "side effect" in question.lower() and text != REFUSAL:
        listing = side_effect_list(hits)
        if listing:
            warnings = re.split(r"(?i)common side effects", text)[0].rstrip()
            text = f"{warnings}\n\nCommon side effects:\n{listing}"
        boxed = boxed_warning(question, hits)
        if boxed:
            text = f"{boxed}\n\n{text}"
    return text, hits

if __name__ == "__main__":
    while question := input("\nQuestion (Enter to quit): ").strip():
        text, chunks = answer(question)
        print(f"\n{text}\n\nSources:")
        for n, c in enumerate(chunks, start=1):
            print(f"  [{n}] {c['drug']} - {c['section'].replace('_', ' ')}")
        print("\nThis is not medical advice. Ask a doctor or pharmacist.")