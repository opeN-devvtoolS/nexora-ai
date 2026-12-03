# AgentOS

A terminal assistant that uses Groq to query local documents, analyze CSVs, and train basic classification and regression models.

## Setup

1. Open a terminal in the project folder with Python 3.11 installed.
2. Install dependencies with `py -3.11 -m pip install -r requirements.txt`.
3. Get a Groq API key and add `GROQ_API_KEY=your_groq_key` to `.env`.

## Run

```powershell
py -3.11 agent.py
```

Put CSVs in `workspace/input/` and reference documents in `workspace/knowledge/`. Type `exit` to quit.
