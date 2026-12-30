import ollama
import re

from side_effects import side_effect_list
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
- For side effects, list the most common first. Say which dose group a percentage is from, and give the placebo figure.
- For side effect questions, first state any serious warnings found in the sources, with when to contact a doctor.
- Then give ONE list of common side effects, combining all tables. Mention each effect only once.
- Sort the list from highest to lowest percentage. Do not create "common" and "less common" groups.
- For each effect, write the any-dose figure and the placebo figure, like: Diarrhea: 6.8% (placebo 6.3%) [n].
- For side effect questions, first write "Serious warnings:" naming the serious risk and the symptoms to report to a doctor, in at most 3 short points.
- Instructions to stop or change a medicine are for doctors. Never tell the reader to stop a medicine on their own.
- Then write the heading "Common side effects:" and one list without repeats.
- Give each warning only once and keep its condition, for example "after stopping the medicine"."""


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
            {"role": "system", "content": SYSTEM},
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