# AgentOS

AgentOS is a command-line assistant for working with local files. Ask it questions in plain language and it uses tools to find answers, analyze data, or train models.

## Tools

- **CSV analysis:** Preview, filter, sort, summarize, and compare data.
- **Document search (RAG):** Search TXT, Markdown, JSON, and PDF files and cite the relevant sources.
- **File tools:** List files, read their contents, and look up specific values in JSON.
- **Machine learning:** Train classification and regression models from CSV data and use saved models to make predictions.

## Run

Install dependencies with `python -m pip install -r requirements.txt`, set `GEMINI_API_KEY` in `.env`, and run `python agent.py` from the project folder.
