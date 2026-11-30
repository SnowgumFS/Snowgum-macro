# snowgum-macro-private

PRIVATE. Holds third-party survey data (NAB, Westpac-Melbourne Institute, Australian Industry Group) for Snowgum's internal macro
dashboard. Never make this repository public and never copy its data into the public `snowgum-macro` repository.

- `inbox/` : drop survey report PDFs, text extracts or history files here. The `ingest-surveys` workflow parses them.
- `data/surveys/survey_values.csv` : the merged store (created by the workflow).
- `ingest_report.txt` : latest coverage and any problems (reports that failed their own checks are listed, never guessed).

The parsing code lives in the public repo (`pipeline/surveys.py`); this repo only holds the data and the workflow that applies the code to it.
