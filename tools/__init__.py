
from .files import list_files, lookup_json_field, read_file
from .ml import train_model, predict, list_models,select_model
from .rag import answer_question


from .csv_tools import (preview_csv,describe_csv,filter_csv,sort_csv,aggregate_csv,group_csv,correlation_csv)
from .csv_tools import return_correlation_csv



TOOLS = {
    "list_files": list_files,
    "read_file": read_file,
    "lookup_json_field": lookup_json_field,
    "preview_csv": preview_csv,
    "describe_csv": describe_csv,
    "filter_csv": filter_csv,
    "sort_csv": sort_csv,
    "aggregate_csv": aggregate_csv,
    "group_csv": group_csv,
    "correlation_csv": correlation_csv,
    "return_correlation_csv": return_correlation_csv,
    "train_model": train_model,
    "predict": predict,
    "list_models": list_models,
    "select_model": select_model,
    "answer_question": answer_question,
}


def tool(name, description, properties=None, required=None):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties or {},
                "required": required or []
            }
        }
    }


FILTER_PARAMETERS = {
    "conditions": {
        "minItems": 1,
        "description": "Each condition is [column, operator, value]. Use ==, !=, contains, >, >=, <, or <=. For date ranges use ISO bounds and an exclusive next-day or next-month end for timestamps.",
        "type": "array",
        "items": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 3,
            "maxItems": 3
        }
    },
    "logic": {
        "type": "string",
        "enum": ["and", "or"]
    },
}


TOOL_LIST = [
    tool(
        "lookup_json_field",
        "Return an exact field such as supplier or regular price from one JSON record selected by an exact string match. Use this for catalog facts instead of document search.",
        {
            "filename": {"type": "string"},
            "match_field": {"type": "string"},
            "match_value": {"type": "string"},
            "field": {"type": "string"},
            "records_key": {"type": ["string", "null"], "description": "Key containing the list, or omit for a root list."},
        },
        ["filename", "match_field", "match_value", "field"],
    ),
    tool(
        "return_correlation_csv",
        "Calculate Pearson correlation between two groups' percentage changes over matching date intervals. Use the actual column names from the CSV.",
        {
            "filename": {"type": "string"},
            "date_column": {"type": "string"},
            "group_column": {"type": "string"},
            "value_column": {"type": "string"},
            "group_a": {"type": "string"},
            "group_b": {"type": "string"},
        },
        ["filename", "date_column", "group_column", "value_column", "group_a", "group_b"],
    ),
    tool(
        "answer_question",
        "Retrieve evidence for questions about policies, explanations, or incidents in TXT, Markdown, JSON, or PDF documents. For exact JSON fields use lookup_json_field, and for recorded CSV values use CSV tools.",
        {
            "question": {"type": "string"},
            "filename": {"type": ["string", "null"], "description": "Exact document filename, or omit/use null to search all documents."}
        },
        ["question"]
    ),
    tool(
        "list_files",
        "List files in the input, knowledge, and output folders."
    ),

    tool(
        "read_file",
        "Read a text, JSON, or Markdown file from the knowledge or input folder.",
        {
            "filename": {"type": "string"}
        },
        ["filename"]
    ),

    tool(
        "preview_csv",
        "Show the first five rows of a CSV dataset.",
        {
            "filename": {"type": "string"}
        },
        ["filename"]
    ),

    tool(
        "describe_csv",
        "Describe a CSV dataset, including columns, data types, missing values, and numerical statistics.",
        {
            "filename": {"type": "string"}
        },
        ["filename"]
    ),

    tool(
        "filter_csv",
        "Filter CSV rows. Returns the total matching count and a page of results. Defaults to ten rows. Use limit and zero-based offset to request more.",
        {
            "filename": {"type": "string"},
            **FILTER_PARAMETERS,
            "limit": {"type": "integer", "minimum": 1, "maximum": 50},
            "offset": {"type": "integer", "minimum": 0}
        },
        ["filename", "conditions"]
    ),

    tool(
        "sort_csv",
        "Sort a CSV dataset by a selected column. Returns the total row count and the first ten sorted rows.",
        {
            "filename": {"type": "string"},
            "column": {"type": "string"},
            "ascending": {"type": "boolean"}
        },
        ["filename", "column"]
    ),

    tool(
        "aggregate_csv",
        "Calculate sum, mean, median, minimum, maximum, or count for a CSV column.",
        {
            "filename": {"type": "string"},
            "column": {"type": "string"},
            **FILTER_PARAMETERS,
            "operation": {
                "type": "string",
                "enum": ["sum", "mean", "median", "min", "max", "count"]
            }
        },
        ["filename", "column", "operation"]
    ),

    tool(
        "group_csv",
        "Group CSV data by one column and aggregate another column.",
        {
            "filename": {"type": "string"},
            "group_column": {"type": "string"},
            "value_column": {"type": "string"},
            **FILTER_PARAMETERS,
            "operation": {
                "type": "string",
                "enum": ["sum", "mean", "median", "min", "max", "count"]
            }
        },
        ["filename", "group_column", "value_column", "operation"]
    ),

    tool(
        "correlation_csv",
        "Calculate correlations between numerical columns in a CSV dataset.",
        {
            "filename": {"type": "string"}
        },
        ["filename"]
    ),

    tool(
        "train_model",
        "Train ordinary supervised models using existing CSV columns and a random row holdout, then save the best model. Classification needs an existing class label. Does not create lagged features or class labels, perform time-series forecasting, or use chronological holdouts.",
        {
            "csv_path": {
                "type": "string",
                "description": "CSV filename in workspace/input"},
            "target_column": {"type": "string"},
            "problem_type": {
                "type": "string",
                "enum": ["classification", "regression"]
            },
            "feature_columns": {
                "description": "Explicit inputs available when making a prediction.",
                "minItems": 1,
                "uniqueItems": True,
                "type": "array",
                "items": {"type": "string"}
            }
        },
        ["csv_path", "target_column", "problem_type", "feature_columns"]
    ),

    tool(
        "predict",
        "Make predictions using a previously saved machine learning model.",
        {
            "input_data": {"type": "object"},
            "model_name": {"type": "string"}
        },
        ["input_data", "model_name"]
    ),

    tool(
        "list_models",
        "List all saved machine learning models."
    ),

    tool(
    "select_model",
    "Select the best saved model matching a dataset, problem type, and optional target column.",
    {
        "dataset_name": {
            "type": "string",
            "description": "The exact dataset filename, for example students.csv."
        },
        "problem_type": {
            "type": "string",
            "enum": ["classification", "regression"]
        },
        "target_column": {
            "type": "string",
            "description": "The target column to match."
        }
    },
    ["dataset_name", "problem_type"]
),
]
