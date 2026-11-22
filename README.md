# AgentOS

A terminal assistant that uses Gemini to query local documents, analyze CSVs, and train basic classification and regression models.

## Setup

1. Open a terminal in the project folder with Python 3.14 installed.
2. Install dependencies with `py -3.14 -m pip install -r requirements.txt`.
3. Get a Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey) and add `GEMINI_API_KEY=your_gemini_key` to `.env`.

## Run

```powershell
py -3.14 agent.py
```

Put CSVs in `workspace/input/` and reference documents in `workspace/knowledge/`. Type `exit` to quit.
