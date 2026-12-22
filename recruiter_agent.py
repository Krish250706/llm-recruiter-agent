"""Recruiter agent: retrieval + tool calling over your resume dataset.

Setup:
    pip install pandas numpy sentence-transformers ollama
    ollama pull qwen2.5:7b
Run:
    python recruiter_agent.py
"""
import re

import ollama
import pandas as pd
from sentence_transformers import SentenceTransformer

CSV = "dummy_resumes.csv"
TEXT_COL = "Resume_str"  # change to the resume text column in your CSV
MODEL = "qwen2.5:7b"

df = pd.read_csv(CSV)
df["candidate_id"] = df["candidate_id"].astype(str)
texts = df[TEXT_COL].fillna("").astype(str).tolist()

# The embedder reads only the start of long text; chunking is your next upgrade.
embedder = SentenceTransformer("all-MiniLM-L6-v2")
vectors = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=True)


def search_resumes(query: str) -> str:
    """Find the 5 resumes closest in meaning to the query.

    Args:
        query: Job description or required skills.
    """
    q = embedder.encode([query], normalize_embeddings=True)[0]
    top = (vectors @ q).argsort()[::-1][:5]
    return "\n".join(
        f"id={df.candidate_id.iloc[i]} category={df.category.iloc[i]}" for i in top
    )


def read_resume(candidate_id: str) -> str:
    """Read one candidate's resume.

    Args:
        candidate_id: ID returned by search_resumes.
    """
    rows = df.index[df.candidate_id == str(candidate_id)]
    return texts[rows[0]][:3000] if len(rows) else "No such candidate."


def check_skill(candidate_id: str, skill: str) -> str:
    """Check whether a skill is literally written in a candidate's resume.

    Args:
        candidate_id: ID returned by search_resumes.
        skill: One skill, such as python or sql.
    """
    pattern = rf"(?<![\w+]){re.escape(skill)}(?![\w+])"
    found = re.search(pattern, read_resume(candidate_id), re.IGNORECASE)
    return "found" if found else "not found"


TOOLS = {f.__name__: f for f in (search_resumes, read_resume, check_skill)}

SYSTEM = (
    "You are a recruiting assistant. Search for candidates, read their resumes "
    "and check required skills before answering. Return the top 3 with IDs and "
    "one line of evidence each. Never state a skill you did not verify."
)


def run(job: str, max_steps: int = 10) -> str:
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": job},
    ]
    for _ in range(max_steps):
        reply = ollama.chat(
            model=MODEL,
            messages=messages,
            tools=list(TOOLS.values()),
            options={"num_ctx": 16384},
        ).message
        messages.append(reply)
        if not reply.tool_calls:
            return reply.content
        for call in reply.tool_calls:
            name, args = call.function.name, call.function.arguments
            print(f"-> {name}({args})")
            try:
                result = TOOLS[name](**args)
            except Exception as e:
                result = f"Tool error: {e}"
            messages.append({"role": "tool", "tool_name": name, "content": result})
    return "Stopped: step limit reached."


if __name__ == "__main__":
    print(run(input("Job description: ")))