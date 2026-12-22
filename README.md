# LLM Recruiter Agent

A local LLM agent that shortlists candidates for a job description. It searches resumes by meaning, reads them, checks required skills and returns a top 3 with evidence.

**Status:** work in progress.

## How it works

```mermaid
flowchart LR
    A[Job description] --> B[LLM agent]
    B <--> C[search_resumes]
    B <--> D[read_resume]
    B <--> E[check_skill]
    B --> F[Top 3 with evidence]
```

| Tool | What it does |
|---|---|
| `search_resumes` | Returns the 5 closest resumes using sentence embeddings |
| `read_resume` | Returns the first 3,000 characters of a resume |
| `check_skill` | Checks whether a skill is written in that text |

**Stack:** Python, Ollama (Qwen2.5 7B), Sentence-Transformers (all-MiniLM-L6-v2), Pandas, NumPy

## Setup

Install [Python](https://www.python.org) and [Ollama](https://ollama.com), then:

```bash
pip install -r requirements.txt
ollama pull qwen2.5:7b
python recruiter_agent.py
```

## Data

`dummy_resumes.csv` holds fake records for testing. Set `CSV = "dummy_resumes.csv"` in the script.

To use your own data, provide the columns `candidate_id`, `category` and `Resume_str`.

## Example input

```text
Data science intern with Python, SQL and machine learning
```

## Limitations

- Embeddings cover only the start of long resumes.
- Skill checks are literal matches within the first 3,000 characters.
- The model can still make mistakes, so verify its shortlist.
- Not suitable for real hiring decisions.

## Roadmap

- [ ] Chunk long resumes
- [ ] Compare TF-IDF and embeddings using precision@5
- [ ] Measure accuracy of skill claims, latency and tool calls
- [ ] Add a Streamlit UI
