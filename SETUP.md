# Setup

Use Python 3.12 from the project root. The notebook environment includes the app dependencies. If you prefer one environment, install only the root `requirements.txt` and use that Python for every command. The commands below also show the smaller, separate app environment.

Windows (PowerShell):

```powershell
py -3.12 -m venv evangeline\.venv
.\evangeline\.venv\Scripts\python.exe -m pip install -r requirements.txt
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r app\requirements.txt
```

macOS or Linux:

```bash
python3.12 -m venv evangeline/.venv
evangeline/.venv/bin/python -m pip install -r requirements.txt
python3.12 -m venv .venv
.venv/bin/python -m pip install -r app/requirements.txt
```

## Check the data

The [images and masks](data/README.md) come with the repository. Open the project folder containing `data/` and `requirements.txt`. To check the files, run `python group_study/check_dataset.py` using the notebook environment. You can skip `prepare.py`, which is only for rebuilding slices from the original volumes.

## Notebooks

Select the Python interpreter in `evangeline/.venv` as the notebook kernel and follow the [run order](group_study/README.md). The following command uses the installed notebook runner and saves fresh outputs in each notebook.

```bash
evangeline/.venv/bin/jupyter-execute --inplace charvi/Charvi.ipynb sama/Samaa.ipynb kritikaa/Kritikaa.ipynb evangeline/Evangeline.ipynb
```

After changing a method, regenerate the modules, scores and analyses in this order. If another member's features changed after your notebook ran, rerun its last cell in the same kernel to refresh the displayed classifier scores. From the command line you can repeat the notebook command once all features exist.

```bash
evangeline/.venv/bin/python group_study/export_methods.py
evangeline/.venv/bin/python group_study/classify.py
evangeline/.venv/bin/python group_study/false_positives.py
evangeline/.venv/bin/python group_study/failure_report.py
evangeline/.venv/bin/python group_study/supplementary.py
```

## Checks and prototype

```bash
evangeline/.venv/bin/python group_study/check_results.py
.venv/bin/python -B tests/test_study_app.py
.venv/bin/python -B app/app.py                                 # http://127.0.0.1:8765, Ctrl+C to stop
```

On Windows use `evangeline\.venv\Scripts\python.exe`, `evangeline\.venv\Scripts\jupyter-execute.exe` and `.venv\Scripts\python.exe` in place of the corresponding commands above. You can also double-click `run_app.bat` for the prototype.

Restart the server after changing code or training results. If port 8765 is occupied, add `--port 8766` to the app command. The pinned scikit-learn version warns about the SVM's `probability=True` setting. The project keeps that setting to match the approved model list.
