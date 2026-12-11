# ML Challenge 2026: Business Entity Resolution

Code for matching noisy business records across three sources in the Amazon ML Challenge 2026. The pipeline explores classical feature-based matching, neural retrieval and re-ranking, LLM verification, and graph-based resolution.

## Repository contents

- `src/`: shared preprocessing and matching pipelines (`path_a` through `path_d`).
- `eval/` and `tests/`: evaluation and automated checks.
- `splits/`, `scores/`, and `output/`: experiment scripts, notes, and small result artifacts.
- `files/`: challenge notes and problem statement.
- `utils/`: submission validator.

## Setup

Use Python 3.13 and install the listed dependencies:

```bash
python -m venv .venv
.venv/Scripts/activate
pip install -r requirements.txt
```

The large challenge TSV datasets and trained model weights are intentionally excluded from Git. Place the challenge dataset under `student_resource/dataset/` as described in the supplied challenge documentation. Data files use tab separators (`sep="\t"` in pandas). Do not treat the repository as a complete backup of those datasets or model artifacts.

See `files/` and the source modules for experiment details. The test suite can be run with `pytest` after installing its dependencies.


The legacy/ directory preserves the earlier top-level scripts and notes from the original local folder.

