# AgentOS

### Your files. Your questions. One local-first assistant.

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Groq](https://img.shields.io/badge/LLM-Groq-F55036)
![FAISS](https://img.shields.io/badge/Search-FAISS-2563EB)

AgentOS is a command-line assistant for exploring local documents and CSV datasets. It combines Groq-hosted language models with purpose-built tools for grounded document search, data analysis, and supervised machine learning.

> **Built for practical answers:** search your reference files, inspect real dataset values, and train models from your own CSVs—all from one interactive prompt.

## At a glance

| | Capability | What you can do |
| --- | --- | --- |
| 📚 | **Document search** | Ask questions about TXT, Markdown, JSON, and PDF files with relevant source evidence. |
| 📊 | **CSV analysis** | Preview, filter, sort, aggregate, group, and correlate data. |
| 🧾 | **JSON lookup** | Retrieve a field from a uniquely matched record. |
| 🧠 | **Machine learning** | Train classification or regression models, compare results, and make predictions. |
| 🔒 | **Workspace-scoped tools** | Work with files in the project's designated workspace folders. |

## Contents

- [Quick start](#quick-start)
- [Run the assistant](#run-the-assistant)
- [Add your data](#add-your-data)
- [Capabilities and limitations](#capabilities-and-limitations)
- [Configuration](#configuration)
- [Project layout](#project-layout)
- [Data and privacy](#data-and-privacy)
- [Troubleshooting](#troubleshooting)

## Quick start

**Requirements:** Python 3.11, a Groq API key, and internet access for language-model requests. The embedding model may also be downloaded the first time document search builds its index.

Run these commands from the repository root.

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Create a `.env` file in the repository root and add your API key:

```text
GROQ_API_KEY=your_groq_api_key
```

Do not commit the `.env` file or share its contents. It is excluded from version control.

### macOS or Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Create a `.env` file in the repository root with the same `GROQ_API_KEY` entry.

## Run the assistant

Start the interactive assistant from the repository root:

```bash
python agent.py
```

Enter requests at the `You:` prompt. Type `exit` or `quit` to end the session.

Examples:

```text
List the files available to you.
Summarize the market news in market_news_2025.txt.
Describe stock_prices_2025.csv and show its columns.
What was AAPL's average closing price in stock_prices_2025.csv?
Train a regression model to predict close from stock_prices_2025.csv.
List the saved models.
```

The assistant may ask for the exact filename, target column, or problem type if a request is ambiguous. For numerical questions, it uses the CSV tools rather than estimating values.

## Add your data

Place files under the `workspace` directory:

| Folder | Purpose | Supported files |
| --- | --- | --- |
| `workspace/input/` | CSV datasets and documents | CSV for data analysis and training; TXT, MD, JSON, and PDF for document search |
| `workspace/knowledge/` | Reference documents | TXT, MD, JSON, and PDF |
| `workspace/output/` | Generated model and search-index files | Created as needed |

Use filenames in requests; the assistant's tools expect filenames, not full paths. CSV tools read CSVs from `workspace/input/`. Document search checks both `workspace/input/` and `workspace/knowledge/`.

The repository includes sample market data and reference documents in these folders. Generated files under `workspace/output/` are excluded from version control.

## Capabilities and limitations

### 📚 Documents

`answer_question` searches supported documents, judges the retrieved passages for relevance, and may rewrite the search question once if no passage is judged relevant. It returns evidence and source names for the assistant to use in its answer. `read_file` is available for raw TXT, JSON, or Markdown content and returns at most 5,000 characters.

### 📊 CSV data

The CSV tools support:

- Preview and dataset description, including column names, data types, missing values, and numeric statistics.
- Row filtering with `and`/`or` conditions, sorting, and paged results.
- Column aggregations: sum, mean, median, minimum, maximum, and count.
- Grouped aggregations and numeric-column correlations.
- Pearson correlation between the percentage changes of two groups over matching date intervals.

### 🧠 Machine learning

Training uses selected existing CSV columns as features and an existing target column. The workflow evaluates logistic regression and random forest for classification, or linear regression and random forest for regression. It uses an 80/20 random train/test split and cross-validation to select a model, then saves the trained model and metadata under `workspace/output/models/`.

This is general supervised learning, not a time-series forecasting workflow: it does not create lagged features, construct labels, or use chronological holdouts automatically. Predictions require a saved model and input fields matching that model's features.

## Configuration

- `GROQ_API_KEY` is required and loaded from the root `.env` file or process environment.
- `GROQ_MODEL` optionally selects the model used by document relevance checks. Its default is `openai/gpt-oss-120b`.
- The main interactive agent currently uses `openai/gpt-oss-120b` directly in `agent.py`.
- Document search settings, including supported extensions, chunk size, overlap, and embedding model, are defined in `tools/rag_config.py`.
- The embedding model is `all-MiniLM-L6-v2`. The FAISS index and its metadata are stored in `workspace/output/rag/` and rebuilt when indexed files or relevant indexing settings change.

## Project layout

```text
agent.py                 Interactive assistant and Groq tool-calling loop
tools/
  __init__.py            Tool implementations and model-facing tool schemas
  paths.py               Workspace paths and access validation
  files.py               File listing and document/JSON access
  csv_tools.py           CSV loading and analysis operations
  rag.py                 Document indexing and evidence retrieval
  rag_config.py          Retrieval and storage configuration
  ml.py                  Model training, selection, and prediction tools
ml/
  analysis.py            Dataset validation and train/test splitting
  workflow.py            Preprocessing, model evaluation, and persistence
workspace/
  input/                 User CSV files and documents
  knowledge/             Reference documents
  output/                Generated search index and trained models
requirements.txt         Python dependencies
```

## Dependencies

Dependencies are listed in `requirements.txt`: OpenAI-compatible API client, pandas, scikit-learn, joblib, python-dotenv, pypdf, sentence-transformers, and FAISS CPU.

## Data and privacy

Your workspace files and generated artifacts are stored locally. Requests to the assistant and the document passages it uses are sent to Groq's API so the configured language model can respond. Do not use this project with confidential or sensitive material unless that data handling is appropriate for your use case and account.

## Troubleshooting

- **`GROQ_API_KEY is missing`:** Add the key to the root `.env` file or set it in the current process environment, then restart the assistant.
- **No documents found:** Confirm that the file is in `workspace/input/` or `workspace/knowledge/` and has a supported extension.
- **CSV not found:** Put the CSV in `workspace/input/` and pass its filename, for example `stock_prices_2025.csv`.
- **Model or package download errors:** Check your internet connection and rerun the command after activating the project virtual environment.
- **Prediction errors:** Confirm the model name exists and that the input contains the feature columns used during training.
