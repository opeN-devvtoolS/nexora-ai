
import json
import os
from tools.paths import WORKSPACE, get_path


def list_files():

    result = ""

    for folder in ["input", "knowledge", "output"]:

        folder_path = WORKSPACE / folder

        files = os.listdir(folder_path) if folder_path.is_dir() else []

        result += folder + ": " + str(files) + "\n"

    return result


def read_file(filename):

    for folder in ["knowledge", "input"]:

        path = get_path(folder, filename)

        if path.is_file():

            if path.suffix.lower() not in [".txt", ".json", ".md"]:
                raise ValueError("Unsupported file type")

            with open(path, "r", encoding="utf-8") as file:

                return file.read()[:5000]

    return "File not found"


def lookup_json_field(filename, match_field, match_value, field, records_key=None):
    """Read one field from a uniquely identified JSON record."""
    if not filename.lower().endswith(".json"):
        raise ValueError("Use a JSON filename.")
    for folder in ("knowledge", "input"):
        path = get_path(folder, filename)
        if path.is_file():
            break
    else:
        raise FileNotFoundError(filename)

    records = json.loads(path.read_text(encoding="utf-8-sig"))
    if records_key is not None:
        if not isinstance(records, dict) or records_key not in records:
            raise ValueError(f"JSON records key not found: {records_key}")
        records = records[records_key]
    if not isinstance(records, list) or any(not isinstance(row, dict) for row in records):
        raise ValueError("Expected a list of JSON records. Provide records_key for a named list.")
    matches = [row for row in records if match_field in row and row[match_field] == match_value]
    if len(matches) != 1:
        raise ValueError(f"Expected one matching record, found {len(matches)}.")
    if field not in matches[0]:
        raise ValueError(f"Field not found in matching record: {field}")
    return {
        "source": f"{folder}/{path.name}",
        "matched_record": {match_field: match_value},
        "field": field,
        "value": matches[0][field],
    }
