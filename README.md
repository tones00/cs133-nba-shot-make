# cs133-nba-shot-make

SJSU CS 133 (Data Visualization) term project. We predict whether an NBA shot is made or missed using conditions known before the shot, and we built an interactive dashboard to explore the data.

Dataset: Kaggle "NBA Shot Logs" (`data/shot_logs.csv`), 128,069 shots from Oct 28, 2014 to Mar 4, 2015.

## Repo layout

| Path | What it is |
| --- | --- |
| `data/shot_logs.csv` | Raw dataset (unchanged) |
| `Project class notebooks/P1_initial_exploration_NBA_final.ipynb` | Data exploration (EDA questions Q1 to Q9), cleaning, grouped train/test split, logistic regression |
| `Project class notebooks/P2_model_comparison.ipynb` | Logistic regression vs random forest vs gradient boosting, 5-fold GroupKFold CV, test of the best model |
| `app/dashboard.py` | Interactive Panel dashboard |
| `app/train_model.py`, `app/shot_model.joblib` | Rebuilds and saves the best model from P2 (gradient boosting) for the dashboard's Shot predictor |
| `figures/`, `results/` | Plots and tables saved by the notebooks |
| `requirements.txt` | Python libraries |

## Setup (virtual environment)

We used Python 3.14. From the repo root:

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the dashboard

With the virtual environment active, from the repo root:

```bash
panel serve app/dashboard.py --show
```

This opens `http://localhost:5006/dashboard` in your browser. Stop it with Ctrl+C.

How to use it:
- **Shooter**: pick one of 281 players, or "All players".
- **Metric**: field goal %, attempts, or average closest defender distance.
- **Group by**: shot distance, shot clock, or period.
- **Plot type**: bar, line, or scatter.
- **Save plot as HTML**: downloads the current plot as a standalone `.html` file.

We limited the choices on purpose so every combination gives a readable plot. Hover a point to see how many shots it is based on.

The page also shows four stat cards and a 2-pointer vs 3-pointer donut for the chosen shooter. The current choices are saved in the URL, so a view can be bookmarked, for example `http://localhost:5006/dashboard?player=stephen+curry&plot=Line`.

### Shot predictor

The bottom card uses our best model from P2 (gradient boosting, trained on the 716 training games only). Move the sliders to set up a shot and it shows the model's make chance, the real FG% on similar shots, and the model's make chance across all distances. The model does not know who is shooting. Picking a shooter moves the sliders to that player's typical shot and adds their real results, including how their season FG% compares to what the model expected.

The model file `app/shot_model.joblib` is included. To rebuild it (about 2 seconds), run `python app/train_model.py` from the repo root. If the file cannot be loaded, for example with a different scikit-learn version, the dashboard retrains it on startup.

## Run the notebooks

Open the notebooks in Jupyter (`jupyter notebook`) or Google Colab and run all cells top to bottom.

- P1 downloads the dataset from Kaggle with `kagglehub`, so it needs internet.
- P2 reads `../data/shot_logs.csv` (relative to the notebook folder). If that file is missing, for example in Colab, it downloads the data from Kaggle instead.

<!-- TODO: add Colab links once the notebooks are uploaded -->
