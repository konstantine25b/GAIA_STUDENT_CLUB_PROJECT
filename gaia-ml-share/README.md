# Gaia LLM item-difficulty models

Open this folder in Cursor/VS Code, create a venv, install, then run the notebooks **from this directory**.

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name gaia-ml-share --display-name "gaia-ml-share"
```

Pick kernel **gaia-ml-share** and run all cells.

| file | what |
|---|---|
| `training_dataset.csv` | regression target = `n_correct / 10` |
| `training_dataset_binary.csv` | same rows; `target` = 1 if rate > 0.5 |
| `xgboost_regression.ipynb` | predict exact rate |
| `xgboost_binary.ipynb` | predict usually-correct vs not |

No Excel, no raw question text, no trial letters. CSVs sit next to the notebooks on purpose.
