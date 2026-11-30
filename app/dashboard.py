"""NBA shot dashboard (CS 133 term project).

Interactive Panel app for exploring the Kaggle "NBA Shot Logs" data
(2014-15 season, Oct 28, 2014 to Mar 4, 2015).

The user picks:
  * a shooter (or all players),
  * one of 3 metrics (field goal %, attempts, average closest defender distance),
  * one of 3 groupings for the x-axis (shot distance, shot clock, period),
  * one of 3 plot types (bar, line, scatter).

Choices are limited on purpose so every combination gives a readable plot.
The "Save plot as HTML" button downloads the current chart as a standalone
.html file. The current choices are also kept in the page URL, so a view can
be bookmarked or shared.

Run from the repo root:
    panel serve app/dashboard.py --show
"""

import sys
from io import StringIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import panel as pn
import plotly.express as px
import plotly.graph_objects as go

# =============================================================================
# Theme
# =============================================================================
# Page colors: neutral dark slate with one mint accent for interactive controls.
BG = "#0b0f14"           # page background
PANEL = "#121821"        # card background
PANEL_2 = "#0e141c"      # inputs, inset areas
BORDER = "#1f2a37"       # card and input borders
GRID = "#1c2531"         # chart grid lines (recessive)
TEXT = "#e6edf3"         # primary text
MUTED = "#8b98a9"        # secondary text
FAINT = "#5c6b7e"        # tertiary text
ACCENT = "#3ddc97"       # mint accent (selected controls, primary button)

# Data colors: first two slots of a colorblind-checked categorical palette
# (dark-mode steps). Blue is the main series, orange is the second series.
BLUE = "#338ced"
ORANGE = "#e76624"
UP = "#3ddc97"           # above league average (always shown with an arrow)
DOWN = "#eb6263"         # below league average (always shown with an arrow)

FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, Roboto, Helvetica, Arial, sans-serif"

# Page-level CSS (lives in <head>, so it styles the page background and fonts).
PAGE_CSS = f"""
html, body {{
  background: {BG};
  background-image: radial-gradient(1200px 500px at 15% -10%, rgba(61,220,151,0.08), transparent 60%),
                    radial-gradient(900px 400px at 100% 0%, rgba(51,140,237,0.07), transparent 60%);
  background-attachment: fixed;
  color: {TEXT};
  font-family: {FONT};
  margin: 0;
}}
"""

# Component CSS. Panel draws each component in its own shadow DOM, so styles
# are attached to every component through `stylesheets=[...]`.
UI_CSS = f"""
:host {{ font-family: {FONT}; color: {TEXT}; }}
.hdr {{ display: flex; align-items: flex-end; justify-content: space-between;
        gap: 16px; flex-wrap: wrap; padding: 8px 4px 4px; }}
.brand {{ display: flex; align-items: center; gap: 12px; }}
.logo {{ width: 38px; height: 38px; border-radius: 10px; display: grid; place-items: center;
         background: linear-gradient(135deg, {ACCENT}, #1fa774); color: #05130d;
         font-weight: 800; font-size: 17px; }}
.title {{ font-size: 22px; font-weight: 650; letter-spacing: -0.01em; color: {TEXT}; }}
.subtitle {{ font-size: 13px; color: {MUTED}; margin-top: 2px; }}
.chips {{ display: flex; gap: 8px; flex-wrap: wrap; }}
.chip {{ font-size: 12px; color: {MUTED}; border: 1px solid {BORDER}; background: {PANEL};
         padding: 5px 10px; border-radius: 999px; white-space: nowrap; }}
.chip b {{ color: {TEXT}; font-weight: 600; }}

.kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 14px; }}
.kpi {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 14px; padding: 16px 18px; }}
.kpi-label {{ font-size: 12.5px; color: {MUTED}; display: flex; align-items: center; gap: 8px; }}
.kpi-dot {{ width: 8px; height: 8px; border-radius: 50%; }}
.kpi-value {{ font-size: 28px; font-weight: 650; letter-spacing: -0.02em; margin: 8px 0 4px;
              font-variant-numeric: tabular-nums; color: {TEXT}; white-space: nowrap; }}
.kpi-sub {{ font-size: 12.5px; color: {MUTED}; white-space: nowrap; overflow: hidden;
            text-overflow: ellipsis; }}
.up {{ color: {UP}; font-weight: 600; }}
.down {{ color: {DOWN}; font-weight: 600; }}

.card-head {{ padding: 2px 4px 0; }}
.card-title {{ font-size: 15px; font-weight: 600; color: {TEXT}; }}
.card-sub {{ font-size: 12.5px; color: {MUTED}; margin-top: 3px; }}

.mix-row {{ margin: 4px 4px 16px; font-size: 13px; }}
.mix-head {{ display: flex; justify-content: space-between; align-items: center; color: {TEXT}; }}
.mix-name {{ display: flex; align-items: center; gap: 8px; }}
.swatch {{ width: 10px; height: 10px; border-radius: 3px; }}
.mix-val {{ font-weight: 600; font-variant-numeric: tabular-nums; }}
.track {{ background: {PANEL_2}; border: 1px solid {BORDER}; height: 8px; border-radius: 999px;
          margin: 8px 0 6px; overflow: hidden; }}
.fill {{ height: 100%; border-radius: 999px; }}
.mix-sub {{ color: {MUTED}; font-size: 12px; font-variant-numeric: tabular-nums; }}

.side-title {{ font-size: 15px; font-weight: 600; color: {TEXT}; }}
.side-sub {{ font-size: 12.5px; color: {MUTED}; margin-top: 3px; line-height: 1.45; }}
.label {{ font-size: 11.5px; font-weight: 600; color: {MUTED}; text-transform: uppercase;
          letter-spacing: 0.07em; }}
.hr {{ height: 1px; background: {BORDER}; margin: 4px 0; }}
.note {{ font-size: 12px; color: {FAINT}; line-height: 1.5; }}
.pred {{ background: {PANEL_2}; border: 1px solid {BORDER}; border-radius: 12px; padding: 14px 16px; margin-bottom: 10px; }}
.pred-label {{ font-size: 12.5px; color: {MUTED}; }}
.pred-value {{ font-size: 44px; font-weight: 700; letter-spacing: -0.03em; color: {ACCENT};
               font-variant-numeric: tabular-nums; line-height: 1.1; margin-top: 4px; }}
.pred-value span {{ font-size: 24px; margin-left: 2px; }}
.pred-sub {{ font-size: 12.5px; color: {MUTED}; margin-top: 4px; }}
.pred-bar {{ height: 8px; background: {BG}; border-radius: 999px; margin-top: 12px; overflow: hidden; border: 1px solid {BORDER}; }}
.pred-bar div {{ height: 100%; background: {ACCENT}; border-radius: 999px; }}
.cmp {{ display: grid; grid-template-columns: 1fr auto; column-gap: 12px; padding: 9px 2px;
        border-bottom: 1px solid {BORDER}; font-size: 13px; color: {MUTED}; }}
.cmp b {{ color: {TEXT}; font-weight: 600; text-align: right; font-variant-numeric: tabular-nums; }}
.cmp em {{ grid-column: 1 / -1; font-style: normal; font-size: 12px; color: {FAINT}; }}
.foot {{ font-size: 12px; color: {FAINT}; text-align: center; padding: 6px 0 18px; }}
"""

# Card container style (applied to Panel layouts directly).
CARD_STYLE = {
    "background": PANEL,
    "border": f"1px solid {BORDER}",
    "border-radius": "14px",
    "padding": "14px 16px",
    "box-shadow": "0 1px 0 rgba(255,255,255,0.02) inset, 0 10px 30px rgba(0,0,0,0.25)",
}

# Widget CSS: dark select box, segmented buttons, mint primary button.
SELECT_CSS = f"""
select.bk-input, .bk-input {{
  background: {PANEL_2} !important; color: {TEXT} !important; border: 1px solid {BORDER} !important;
  border-radius: 10px !important; height: 40px; padding: 0 34px 0 12px; font-size: 14px; font-family: {FONT};
  appearance: none; -webkit-appearance: none; cursor: pointer;
  background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='8' viewBox='0 0 12 8'%3E%3Cpath d='M1 1.5l5 5 5-5' fill='none' stroke='%238b98a9' stroke-width='1.6' stroke-linecap='round' stroke-linejoin='round'/%3E%3C/svg%3E") !important;
  background-repeat: no-repeat !important; background-position: right 12px center !important;
}}
select.bk-input:focus {{ border-color: {ACCENT} !important; box-shadow: 0 0 0 3px rgba(61,220,151,0.15); }}
"""

SEGMENT_CSS = f"""
.bk-btn-group {{ gap: 6px; }}
.bk-btn-group .bk-btn {{
  background: {PANEL_2} !important; color: {MUTED} !important; border: 1px solid {BORDER} !important;
  border-radius: 10px !important; font-size: 13.5px; font-family: {FONT}; font-weight: 500;
  padding: 9px 12px; box-shadow: none !important; transition: all .12s ease;
}}
.bk-btn-group .bk-btn:hover {{ color: {TEXT} !important; border-color: #2c3a4b !important; }}
.bk-btn-group .bk-btn.bk-active {{
  background: rgba(61,220,151,0.10) !important; color: {ACCENT} !important;
  border-color: rgba(61,220,151,0.55) !important; font-weight: 600;
}}
"""
LIST_CSS = SEGMENT_CSS + """
.bk-btn-group .bk-btn { text-align: left; padding-left: 14px; }
"""

PRIMARY_CSS = f"""
.bk-btn, button {{
  background: {ACCENT} !important; color: #04150d !important; border: none !important;
  border-radius: 10px !important; height: 42px; font-size: 14px; font-weight: 650;
  display: flex !important; align-items: center; justify-content: center; line-height: 1;
  padding: 0 !important;
  font-family: {FONT}; box-shadow: 0 6px 18px rgba(61,220,151,0.18) !important;
}}
.bk-btn a, .bk-btn span, .bk-btn label {{ display: flex; align-items: center; justify-content: center;
  width: 100%; height: 100%; color: #04150d !important; text-decoration: none; }}
.bk-btn:hover, button:hover {{ filter: brightness(1.06); }}
"""

SLIDER_CSS = f"""
:host {{ font-family: {FONT}; }}
.bk-slider-title {{ color: {MUTED} !important; font-size: 12.5px; font-family: {FONT}; }}
.bk-slider-value {{ color: {TEXT} !important; font-weight: 600; }}
.noUi-target {{ background: {PANEL_2} !important; border: 1px solid {BORDER} !important;
               box-shadow: none !important; height: 6px !important; border-radius: 999px !important; }}
.noUi-connect {{ background: {ACCENT} !important; }}
.noUi-handle {{ background: {TEXT} !important; border: 2px solid {ACCENT} !important; box-shadow: none !important;
               border-radius: 50% !important; width: 16px !important; height: 16px !important;
               top: -6px !important; right: -8px !important; cursor: grab; }}
.noUi-handle:before, .noUi-handle:after {{ display: none !important; }}
"""

pn.extension("plotly", raw_css=[PAGE_CSS])

# =============================================================================
# Data
# =============================================================================
# Path to the raw CSV, relative to this file so the app works from any folder.
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "shot_logs.csv"

ALL_PLAYERS = "All players"

# Metric label -> (aggregation function, short y-axis label, hover number format)
METRICS = {
    "Field goal %": (lambda g: g["FGM"].mean() * 100, "Field goal %", ".1f"),
    "Attempts": (lambda g: float(len(g)), "Shot attempts", ",.0f"),
    "Avg defender distance": (
        lambda g: g["CLOSE_DEF_DIST"].mean(), "Closest defender distance (ft)", ".1f"
    ),
}

# Grouping label -> name of the column in the cleaned data
GROUPINGS = {
    "Shot distance": "DIST_BIN",
    "Shot clock": "CLOCK_BIN",
    "Period": "PERIOD_LABEL",
}

# X-axis title for each grouping
X_TITLES = {
    "Shot distance": "Shot distance (ft)",
    "Shot clock": "Seconds left on shot clock",
    "Period": "Period",
}

PLOT_TYPES = ["Bar", "Line", "Scatter"]


def load_data(path=DATA_PATH):
    """Load the shot log and apply the same cleaning as our notebooks.

    * Drops the 312 rows with negative TOUCH_TIME (impossible values).
    * Adds binned columns used as x-axis groupings.
    * Shots with a missing SHOT_CLOCK get the bin "Missing" so they are not
      silently dropped from the shot clock view.
    """
    df = pd.read_csv(path)
    df = df[df["TOUCH_TIME"] >= 0].copy()

    dist_edges = [0, 3, 6, 10, 16, 22, 25, 30, 100]
    dist_labels = ["0-3", "3-6", "6-10", "10-16", "16-22", "22-25", "25-30", "30+"]
    df["DIST_BIN"] = pd.cut(
        df["SHOT_DIST"], bins=dist_edges, labels=dist_labels, right=False
    )

    clock_edges = [0, 4, 8, 12, 16, 20, 24.01]
    clock_labels = ["0-4", "4-8", "8-12", "12-16", "16-20", "20-24"]
    clock = pd.cut(df["SHOT_CLOCK"], bins=clock_edges, labels=clock_labels, right=False)
    df["CLOCK_BIN"] = clock.cat.add_categories("Missing").fillna("Missing")

    # Periods 5 to 7 are overtime and very small, so they are grouped as "OT".
    period_labels = ["Q1", "Q2", "Q3", "Q4", "OT"]
    df["PERIOD_LABEL"] = pd.Categorical(
        df["PERIOD"].clip(upper=5).map(dict(zip(range(1, 6), period_labels))),
        categories=period_labels,
        ordered=True,
    )
    return df


def display_name(raw):
    """Turn a lowercase name from the CSV into a display name.

    "stephen curry" -> "Stephen Curry", "jj redick" -> "JJ Redick".
    Spellings are kept exactly as in the dataset.
    """
    words = []
    for word in raw.title().split():
        is_initials = len(word) == 2 and word.isalpha() and not any(v in word.lower() for v in "aeiou")
        words.append(word.upper() if is_initials else word)
    return " ".join(words)


# Cached across browser sessions so each new visitor does not re-read the CSV.
DATA = pn.state.as_cached("shot_data", load_data)
LEAGUE_FG = DATA["FGM"].mean() * 100

# Select options: display name -> raw name used in the data.
PLAYER_OPTIONS = {ALL_PLAYERS: ALL_PLAYERS}
PLAYER_OPTIONS.update(
    {display_name(p): p for p in sorted(DATA["player_name"].unique())}
)


def filter_player(player):
    """Return the shots for one player (raw name), or all shots."""
    return DATA if player == ALL_PLAYERS else DATA[DATA["player_name"] == player]


def label_for(player):
    """Display name for a raw player value."""
    return ALL_PLAYERS if player == ALL_PLAYERS else display_name(player)


def summarize(df, metric, grouping):
    """Return one row per group with the chosen metric and the attempt count."""
    func = METRICS[metric][0]
    col = GROUPINGS[grouping]
    rows = []
    for level, group in df.groupby(col, observed=False):
        rows.append(
            {
                grouping: str(level),
                metric: func(group) if len(group) else None,
                "Attempts in group": len(group),
            }
        )
    return pd.DataFrame(rows)


# =============================================================================
# Figures
# =============================================================================
def style_figure(fig, height):
    """Apply the shared dark styling to a Plotly figure."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=PANEL,
        plot_bgcolor=PANEL,
        font=dict(color=TEXT, family=FONT, size=13),
        height=height,
        margin=dict(l=8, r=8, t=8, b=8),
        hoverlabel=dict(bgcolor="#0a0e13", bordercolor=BORDER, font=dict(color=TEXT, family=FONT, size=13)),
        showlegend=False,
    )
    fig.update_xaxes(
        showgrid=False, showline=True, linecolor=BORDER, ticks="", tickangle=0,
        tickfont=dict(color=MUTED, size=12), title_font=dict(color=MUTED, size=12.5),
        automargin=True, fixedrange=True,
    )
    fig.update_yaxes(
        gridcolor=GRID, zeroline=False, showline=False, ticks="",
        tickfont=dict(color=MUTED, size=12), title_font=dict(color=MUTED, size=12.5),
        automargin=True, fixedrange=True, title_standoff=12,
    )
    return fig


def chart_title(player, metric, grouping):
    """Text for the main chart's title and subtitle."""
    shots = len(filter_player(player))
    return f"{metric} by {grouping.lower()}", f"{label_for(player)} · {shots:,} shots"


def make_figure(player, metric, grouping, plot_type, with_title=False):
    """Build the main Plotly figure for the current widget values.

    The dashboard shows the title in the card header, so the figure itself has
    no title. `with_title=True` adds it for the HTML export.
    """
    table = summarize(filter_player(player), metric, grouping)
    _, y_title, fmt = METRICS[metric]
    unit = "%" if metric == "Field goal %" else (" ft" if metric == "Avg defender distance" else "")
    x_unit = " ft" if grouping == "Shot distance" else (" s" if grouping == "Shot clock" else "")
    hover = (
        f"<b>%{{x}}{x_unit}</b><br>{metric}: %{{y:{fmt}}}{unit}"
        "<br>Attempts: %{customdata[0]:,}<extra></extra>"
    )
    x, y, n = table[grouping], table[metric], table[["Attempts in group"]]

    if plot_type == "Bar":
        fig = go.Figure(go.Bar(
            x=x, y=y, customdata=n, hovertemplate=hover,
            marker=dict(color=BLUE, cornerradius=6, line=dict(width=0)),
        ))
        fig.update_layout(bargap=0.38)
    elif plot_type == "Line":
        # Smoothed line with a soft fill underneath.
        fig = go.Figure(go.Scatter(
            x=x, y=y, customdata=n, hovertemplate=hover, mode="lines+markers",
            line=dict(color=BLUE, width=2.5, shape="spline", smoothing=0.6),
            marker=dict(size=9, color=BLUE, line=dict(color=PANEL, width=2)),
            fill="tozeroy", fillcolor="rgba(51,140,237,0.14)",
        ))
    else:
        # Marker area shows how many shots each point is based on.
        size = n["Attempts in group"]
        fig = go.Figure(go.Scatter(
            x=x, y=y, customdata=n, hovertemplate=hover, mode="markers",
            marker=dict(
                size=size, sizemode="area", sizeref=2.0 * max(size.max(), 1) / (42 ** 2), sizemin=6,
                color="rgba(51,140,237,0.75)", line=dict(color=BLUE, width=1.5),
            ),
        ))

    style_figure(fig, height=430)
    # Half a category of padding on each side so end points are not clipped.
    fig.update_xaxes(title_text=X_TITLES[grouping], type="category", range=[-0.5, len(table) - 0.5])
    fig.update_yaxes(title_text=y_title, ticksuffix="%" if metric == "Field goal %" else "")
    if metric == "Field goal %":
        fig.update_yaxes(range=[0, 100], dtick=20)
    else:
        fig.update_yaxes(rangemode="tozero")

    if with_title:
        title, sub = chart_title(player, metric, grouping)
        fig.update_layout(
            title=dict(text=f"{title}<br><span style='font-size:13px;color:{MUTED}'>{sub}</span>",
                       x=0.02, font=dict(size=18, color=TEXT)),
            margin=dict(l=24, r=24, t=90, b=24), height=560,
        )
    return fig


MISSED = "#4a5a6e"       # neutral slate for missed shots (made shots are blue)


def distance_table(player):
    """Made and missed shots in 1-foot distance bins (30 ft and beyond pooled)."""
    df = filter_player(player)
    feet = df["SHOT_DIST"].clip(upper=30).astype(int)
    labels = [str(f) for f in range(30)] + ["30+"]
    made = df["FGM"].groupby(feet).sum().reindex(range(31), fill_value=0)
    total = df["FGM"].groupby(feet).size().reindex(range(31), fill_value=0)
    return pd.DataFrame({
        "ft": labels,
        "made": made.values,
        "missed": (total - made).values,
        "attempts": total.values,
        "fg": (made / total.where(total > 0) * 100).values,
    })


def make_distance_figure(player):
    """Stacked bars of made and missed shots at each foot of shot distance."""
    t = distance_table(player)
    custom = t[["attempts", "fg"]].fillna(0).values
    hover = ("<b>%{x} ft</b><br>%{fullData.name}: %{y:,}"
             "<br>Attempts: %{customdata[0]:,} · FG %{customdata[1]:.1f}%<extra></extra>")
    fig = go.Figure([
        go.Bar(name="Made", x=t["ft"], y=t["made"], customdata=custom, hovertemplate=hover,
               marker=dict(color=BLUE, line=dict(color=PANEL, width=1))),
        go.Bar(name="Missed", x=t["ft"], y=t["missed"], customdata=custom, hovertemplate=hover,
               marker=dict(color=MISSED, cornerradius=4, line=dict(color=PANEL, width=1))),
    ])
    style_figure(fig, height=340)
    fig.update_layout(
        barmode="stack", bargap=0.18, showlegend=True,
        legend=dict(orientation="h", traceorder="normal", x=1, xanchor="right", y=1.12, font=dict(color=MUTED, size=12.5),
                    bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=8, r=8, t=36, b=8),
    )
    fig.update_xaxes(title_text="Shot distance (ft)", type="category", range=[-0.6, len(t) - 0.4],
                     tickvals=[str(f) for f in range(0, 30, 2)] + ["30+"])
    fig.update_yaxes(title_text="Shots", tickformat=",")
    return fig


def distance_head(player):
    """Header for the made vs missed card, with where the shooter's shots come from."""
    df = filter_player(player)
    rim = (df["SHOT_DIST"] < 6).mean() * 100 if len(df) else 0
    rim_fg = df.loc[df["SHOT_DIST"] < 6, "FGM"].mean() * 100 if (df["SHOT_DIST"] < 6).any() else float("nan")
    far = df.loc[df["SHOT_DIST"] >= 22, "FGM"].mean() * 100 if (df["SHOT_DIST"] >= 22).any() else float("nan")
    fmt = lambda v: "–" if pd.isna(v) else f"{v:.1f}%"
    return html_pane(
        '<div class="card-head"><div class="card-title">Made vs missed by shot distance</div>'
        f'<div class="card-sub">{label_for(player)} · {rim:.0f}% of shots inside 6 ft '
        f'(made {fmt(rim_fg)}) · made {fmt(far)} from 22 ft and out · '
        'hover a bar for its FG%</div></div>'
    )


# =============================================================================
# Shot predictor (gradient boosting model from P2)
# =============================================================================
APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))
import train_model  # noqa: E402  (same folder; holds the P2 cleaning and model settings)


def load_model():
    """Load the saved P2 model, or retrain it (about 2 seconds) if the file is missing or
    was saved with a different scikit-learn version."""
    try:
        return joblib.load(train_model.MODEL_PATH)
    except Exception:
        return train_model.build_model()


MODEL = pn.state.as_cached("shot_model", load_model)
FEATURES = MODEL["features"]
THREE_PT_FROM = 22.0   # at 22 ft and beyond most shots in the data are 3-pointers

# Shots the model can score (shot clock present), with model probabilities.
def score_rows():
    """Model rows with the model's make probability for every shot (cached)."""
    rows = train_model.model_rows(DATA)
    rows["P_MAKE"] = MODEL["model"].predict_proba(rows[FEATURES])[:, 1]
    return rows


MODEL_ROWS = pn.state.as_cached("scored_rows", score_rows)

SLIDER_SPECS = {   # feature -> (label, start, end, step)
    "SHOT_DIST": ("Shot distance (ft)", 0.0, 35.0, 0.5),
    "CLOSE_DEF_DIST": ("Closest defender (ft)", 0.0, 20.0, 0.5),
    "SHOT_CLOCK": ("Shot clock left (s)", 0.0, 24.0, 0.5),
    "DRIBBLES": ("Dribbles before the shot", 0, 20, 1),
    "TOUCH_TIME": ("Touch time (s)", 0.0, 24.0, 0.5),
}


def typical_shot(player):
    """Median shot conditions for a player (or the league), used to set the sliders."""
    rows = MODEL_ROWS if player == ALL_PLAYERS else MODEL_ROWS[MODEL_ROWS["player_name"] == player]
    if rows.empty:
        rows = MODEL_ROWS
    med = rows[FEATURES].median()
    return {f: (int(round(med[f])) if f == "DRIBBLES" else round(float(med[f]) * 2) / 2)
            for f in SLIDER_SPECS} | {"PERIOD": float(med["PERIOD"]), "GAME_CLOCK_SECONDS": float(med["GAME_CLOCK_SECONDS"])}


def predict_make(shot, distances=None):
    """Model make probability for one shot, or for the same shot at many distances."""
    dists = np.atleast_1d(shot["SHOT_DIST"] if distances is None else distances)
    X = pd.DataFrame({f: np.full(len(dists), shot.get(f, 0), dtype=float) for f in FEATURES})
    X["SHOT_DIST"] = dists
    X["PTS_TYPE"] = np.where(dists >= THREE_PT_FROM, 3, 2)
    return MODEL["model"].predict_proba(X[FEATURES])[:, 1]


def similar_shots(rows, shot):
    """Real shots close to the slider settings: distance within 2 ft, defender within 1.5 ft."""
    near = (rows["SHOT_DIST"].sub(shot["SHOT_DIST"]).abs() <= 2) & \
           (rows["CLOSE_DEF_DIST"].sub(shot["CLOSE_DEF_DIST"]).abs() <= 1.5)
    return rows[near]


def predictor_summary(player, dist, defender, clock, dribbles, touch):
    """Big number for the model's make chance plus real-data comparisons."""
    shot = typical_shot(player) | {"SHOT_DIST": dist, "CLOSE_DEF_DIST": defender,
                                   "SHOT_CLOCK": clock, "DRIBBLES": dribbles, "TOUCH_TIME": touch}
    p = predict_make(shot)[0] * 100
    kind = "3-pointer" if dist >= THREE_PT_FROM else "2-pointer"

    league = similar_shots(MODEL_ROWS, shot)
    lines = [f'<div class="cmp"><span>League, similar shots</span><b>'
             f'{league["FGM"].mean() * 100:.1f}%</b><em>{len(league):,} shots</em></div>'
             if len(league) else '<div class="cmp"><span>League, similar shots</span><b>\u2013</b><em>none</em></div>']
    if player != ALL_PLAYERS:
        mine = similar_shots(MODEL_ROWS[MODEL_ROWS["player_name"] == player], shot)
        val = f'{mine["FGM"].mean() * 100:.1f}%' if len(mine) else "\u2013"
        note = f"{len(mine):,} shots" + (" (small sample)" if 0 < len(mine) < 30 else "") if len(mine) else "none"
        lines.append(f'<div class="cmp"><span>{label_for(player)}, similar shots</span><b>{val}</b><em>{note}</em></div>')

        # Whole-season view: what the model expected from this player's shots vs what happened.
        rows = MODEL_ROWS[MODEL_ROWS["player_name"] == player]
        exp, act = rows["P_MAKE"].mean() * 100, rows["FGM"].mean() * 100
        diff = act - exp
        arrow = f'<span class="up">&#9650; {diff:.1f} pts</span>' if diff >= 0 else f'<span class="down">&#9660; {abs(diff):.1f} pts</span>'
        lines.append(f'<div class="cmp"><span>Season: model expected vs actual</span>'
                     f'<b>{exp:.1f}% \u2192 {act:.1f}%</b><em>{arrow} over {len(rows):,} shots</em></div>')

    return html_pane(f"""
      <div class="pred">
        <div class="pred-label">Model make chance</div>
        <div class="pred-value">{p:.0f}<span>%</span></div>
        <div class="pred-sub">for a {dist:g} ft {kind} with the closest defender {defender:g} ft away</div>
        <div class="pred-bar"><div style="width:{p:.1f}%"></div></div>
      </div>
      {''.join(lines)}""")


def predictor_curve(player, dist, defender, clock, dribbles, touch):
    """Model make chance across distances (other sliders held fixed) vs the player's real FG%."""
    shot = typical_shot(player) | {"SHOT_DIST": dist, "CLOSE_DEF_DIST": defender,
                                   "SHOT_CLOCK": clock, "DRIBBLES": dribbles, "TOUCH_TIME": touch}
    grid = np.arange(0, 35.5, 0.5)
    curve = predict_make(shot, grid) * 100

    rows = MODEL_ROWS if player == ALL_PLAYERS else MODEL_ROWS[MODEL_ROWS["player_name"] == player]
    bins = (rows["SHOT_DIST"].clip(upper=33) // 3 * 3 + 1.5)
    real = rows.groupby(bins)["FGM"].agg(["mean", "size"])
    real = real[real["size"] >= 5]

    fig = go.Figure([
        go.Scatter(x=grid, y=curve, mode="lines", name="Model (other sliders fixed)",
                   line=dict(color=ACCENT, width=2.5),
                   hovertemplate="%{x:g} ft: model %{y:.1f}%<extra></extra>"),
        go.Scatter(x=real.index, y=real["mean"] * 100, mode="markers",
                   name=f"{label_for(player)} actual FG% (3 ft bins)",
                   customdata=real["size"],
                   marker=dict(size=9, color=BLUE, line=dict(color=PANEL, width=2)),
                   hovertemplate="%{x:g} ft bin: actual %{y:.1f}% (%{customdata:,} shots)<extra></extra>"),
        go.Scatter(x=[dist], y=[predict_make(shot)[0] * 100], mode="markers", name="Your shot",
                   marker=dict(size=14, color=TEXT, symbol="circle-open", line=dict(width=3, color=TEXT)),
                   hovertemplate="Your shot: %{y:.1f}%<extra></extra>"),
    ])
    style_figure(fig, height=340)
    fig.update_layout(
        showlegend=True, margin=dict(l=8, r=8, t=8, b=8),
        legend=dict(orientation="h", x=0, y=-0.28, yanchor="top", font=dict(color=MUTED, size=12),
                    bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(title_text="Shot distance (ft)", range=[-0.5, 35.5], dtick=5)
    fig.update_yaxes(title_text="Make chance", ticksuffix="%", range=[0, 100], dtick=20)
    return fig


def make_donut(player):
    """Donut chart of the shooter's shot mix (2-pointers vs 3-pointers)."""
    df = filter_player(player)
    counts = df["PTS_TYPE"].value_counts().reindex([2, 3], fill_value=0)
    fig = go.Figure(go.Pie(
        labels=["2-pointers", "3-pointers"],
        values=counts.values,
        hole=0.72,
        sort=False,
        direction="clockwise",
        marker=dict(colors=[BLUE, ORANGE], line=dict(color=PANEL, width=3)),
        textinfo="none",
        hovertemplate="<b>%{label}</b><br>%{value:,} shots (%{percent})<extra></extra>",
    ))
    style_figure(fig, height=210)
    fig.update_layout(annotations=[dict(
        text=f"<b>{len(df):,}</b><br><span style='font-size:12px;color:{MUTED}'>shots</span>",
        showarrow=False, font=dict(size=22, color=TEXT),
    )])
    return fig


# =============================================================================
# HTML pieces
# =============================================================================
def html_pane(html, **kwargs):
    """HTML pane with our component stylesheet attached."""
    kwargs.setdefault("sizing_mode", "stretch_width")
    return pn.pane.HTML(html, stylesheets=[UI_CSS], **kwargs)


def header():
    """Title bar with dataset facts."""
    return html_pane(f"""
    <div class="hdr">
      <div class="brand">
        <div class="logo">NB</div>
        <div>
          <div class="title">NBA Shot Explorer</div>
          <div class="subtitle">How distance, defense and the shot clock relate to made shots, 2014-15 season</div>
        </div>
      </div>
      <div class="chips">
        <span class="chip"><b>{len(DATA):,}</b> shots</span>
        <span class="chip"><b>{DATA['player_name'].nunique()}</b> players</span>
        <span class="chip"><b>{DATA['GAME_ID'].nunique()}</b> games</span>
        <span class="chip">Oct 28, 2014 to Mar 4, 2015</span>
      </div>
    </div>""")


def kpi_tiles(player):
    """Row of four stat cards that update with the chosen shooter."""
    df = filter_player(player)
    threes = df[df["PTS_TYPE"] == 3]
    fg = df["FGM"].mean() * 100
    diff = fg - LEAGUE_FG
    if player == ALL_PLAYERS:
        fg_sub = "League average"
    elif diff >= 0:
        fg_sub = f'<span class="up">&#9650; {diff:.1f} pts</span> vs league'
    else:
        fg_sub = f'<span class="down">&#9660; {abs(diff):.1f} pts</span> vs league'
    three_val = f"{threes['FGM'].mean() * 100:.1f}%" if len(threes) else "–"
    tiles = [
        ("Shot attempts", f"{len(df):,}", f"in {df['GAME_ID'].nunique():,} games", BLUE),
        ("Field goal %", f"{fg:.1f}%", fg_sub, ACCENT),
        ("3-point %", three_val, f"{len(threes):,} three-point tries", ORANGE),
        ("Defender distance", f"{df['CLOSE_DEF_DIST'].mean():.1f} ft",
         f"avg shot from {df['SHOT_DIST'].mean():.1f} ft", "#9887ef"),
    ]
    cards = "".join(
        f"""<div class="kpi">
              <div class="kpi-label"><span class="kpi-dot" style="background:{c}"></span>{label}</div>
              <div class="kpi-value">{value}</div>
              <div class="kpi-sub">{sub}</div>
            </div>"""
        for label, value, sub, c in tiles
    )
    return html_pane(f'<div class="kpis">{cards}</div>')


def chart_head(player, metric, grouping):
    """Header text for the main chart card."""
    title, sub = chart_title(player, metric, grouping)
    return html_pane(
        f'<div class="card-head"><div class="card-title">{title}</div>'
        f'<div class="card-sub">{sub} · hover a point for its shot count</div></div>'
    )


def shot_mix_rows(player):
    """Rows under the donut: share of shots and FG% for 2s and 3s."""
    df = filter_player(player)
    html = ""
    for pts, label, color in [(2, "2-pointers", BLUE), (3, "3-pointers", ORANGE)]:
        part = df[df["PTS_TYPE"] == pts]
        share = len(part) / len(df) * 100 if len(df) else 0
        fg_txt = f"{part['FGM'].mean() * 100:.1f}% made" if len(part) else "no attempts"
        html += f"""
        <div class="mix-row">
          <div class="mix-head">
            <span class="mix-name"><span class="swatch" style="background:{color}"></span>{label}</span>
            <span class="mix-val">{share:.1f}%</span>
          </div>
          <div class="track"><div class="fill" style="width:{share:.1f}%;background:{color}"></div></div>
          <div class="mix-sub">{len(part):,} shots · {fg_txt}</div>
        </div>"""
    return html_pane(html)


# =============================================================================
# Widgets (choices restricted on purpose)
# =============================================================================
player_w = pn.widgets.Select(
    options=PLAYER_OPTIONS, value=ALL_PLAYERS, sizing_mode="stretch_width",
    stylesheets=[SELECT_CSS], margin=(4, 0, 8, 0),
)
metric_w = pn.widgets.RadioButtonGroup(
    options=list(METRICS), value="Field goal %", orientation="vertical",
    sizing_mode="stretch_width", stylesheets=[LIST_CSS], margin=(4, 0, 8, 0),
)
grouping_w = pn.widgets.RadioButtonGroup(
    options=list(GROUPINGS), value="Shot distance", orientation="vertical",
    sizing_mode="stretch_width", stylesheets=[LIST_CSS], margin=(4, 0, 8, 0),
)
plot_w = pn.widgets.RadioButtonGroup(
    options=PLOT_TYPES, value="Bar", sizing_mode="stretch_width",
    stylesheets=[SEGMENT_CSS], margin=(4, 0, 8, 0),
)

# Keep the choices in the URL (?player=...&metric=...) so views can be shared.
if pn.state.location is not None:
    pn.state.location.sync(player_w, {"value": "player"})
    pn.state.location.sync(metric_w, {"value": "metric"})
    pn.state.location.sync(grouping_w, {"value": "group"})
    pn.state.location.sync(plot_w, {"value": "plot"})


def export_html():
    """Write the current main chart (with title) to a standalone HTML file."""
    fig = make_figure(player_w.value, metric_w.value, grouping_w.value, plot_w.value, with_title=True)
    html = fig.to_html(include_plotlyjs="cdn", full_html=True)
    html = html.replace("<body>", f'<body style="background:{PANEL};margin:0">', 1)
    name = label_for(player_w.value).replace(" ", "_").lower()
    metric = metric_w.value.replace(" ", "_").replace("%", "pct").lower()
    group = grouping_w.value.replace(" ", "_").lower()
    download_w.filename = f"{name}_{metric}_by_{group}.html"
    return StringIO(html)


download_w = pn.widgets.FileDownload(
    callback=export_html,
    filename="nba_shot_plot.html",
    label="Save plot as HTML",
    sizing_mode="stretch_width",
    stylesheets=[PRIMARY_CSS],
    margin=(8, 0, 4, 0),
)

# Sliders for the Shot predictor. They reset to the shooter's typical shot
# whenever the shooter changes.
_start = typical_shot(player_w.value)
pred_sliders = {}
for feat, (lbl, lo, hi, step) in SLIDER_SPECS.items():
    cls = pn.widgets.IntSlider if feat == "DRIBBLES" else pn.widgets.FloatSlider
    extra = {} if feat == "DRIBBLES" else {"format": "0.0"}
    pred_sliders[feat] = cls(name=lbl, start=lo, end=hi, step=step, value=_start[feat], **extra,
                             sizing_mode="stretch_width", stylesheets=[SLIDER_CSS], margin=(6, 4, 10, 4))


def reset_sliders(event):
    """Move the predictor sliders to the newly chosen shooter's typical shot."""
    shot = typical_shot(event.new)
    for feat, slider in pred_sliders.items():
        slider.value = shot[feat]


player_w.param.watch(reset_sliders, "value")
# The shooter can also come from the URL, which is applied after the page loads.
pn.state.onload(lambda: reset_sliders(type("E", (), {"new": player_w.value})))

reset_btn = pn.widgets.Button(name="Reset to typical shot", sizing_mode="stretch_width",
                              stylesheets=[SEGMENT_CSS.replace(".bk-btn-group ", "")], margin=(8, 4, 0, 4))
reset_btn.on_click(lambda e: reset_sliders(type("E", (), {"new": player_w.value})))
_pred_args = [player_w] + list(pred_sliders.values())


# =============================================================================
# Layout
# =============================================================================
def label(text):
    """Small uppercase label above a control."""
    return html_pane(f'<div class="label">{text}</div>', margin=(10, 0, 0, 0))


controls = pn.Column(
    html_pane('<div class="side-title">Explore</div>'
              '<div class="side-sub">Pick a shooter and what to plot.</div>', margin=(0, 0, 6, 0)),
    label("Shooter"), player_w,
    label("Metric"), metric_w,
    label("Group by"), grouping_w,
    label("Plot type"), plot_w,
    html_pane('<div class="hr"></div>', margin=(10, 0, 4, 0)),
    download_w,
    html_pane('<div class="note">Downloads the chart on the right as an interactive .html file. '
              'Rows with negative touch time are removed. Small groups are noisy.</div>',
              margin=(8, 0, 0, 0)),
    styles=CARD_STYLE, width=290, margin=(0, 16, 0, 0),
)

main_chart = pn.Column(
    pn.bind(chart_head, player_w, metric_w, grouping_w),
    pn.pane.Plotly(
        pn.bind(make_figure, player_w, metric_w, grouping_w, plot_w),
        sizing_mode="stretch_width", config={"displayModeBar": False, "responsive": True},
    ),
    styles=CARD_STYLE, sizing_mode="stretch_width", margin=(0, 16, 0, 0),
)

mix_card = pn.Column(
    html_pane('<div class="card-head"><div class="card-title">Shot mix</div>'
              '<div class="card-sub">2-pointers vs 3-pointers</div></div>'),
    pn.pane.Plotly(pn.bind(make_donut, player_w), sizing_mode="stretch_width",
                   config={"displayModeBar": False}),
    pn.bind(shot_mix_rows, player_w),
    styles=CARD_STYLE, width=300, margin=0,
)

predictor_card = pn.Column(
    html_pane('<div class="card-head"><div class="card-title">Shot predictor</div>'
              '<div class="card-sub">Our best model (gradient boosting, test ROC AUC 0.640) '
              'scores a shot from conditions known before the release. It does not know who is '
              'shooting, so picking a shooter sets the sliders to that player\'s typical shot and '
              'adds their real results for comparison.</div></div>', margin=(0, 0, 8, 0)),
    pn.Row(
        pn.Column(*pred_sliders.values(), reset_btn, width=280, margin=(0, 12, 0, 0)),
        pn.Column(pn.bind(predictor_summary, *_pred_args), width=320, margin=(0, 12, 0, 0)),
        pn.pane.Plotly(pn.bind(predictor_curve, *_pred_args), sizing_mode="stretch_width",
                       config={"displayModeBar": False, "responsive": True}),
        sizing_mode="stretch_width", margin=0,
    ),
    styles=CARD_STYLE, sizing_mode="stretch_width", margin=0,
)

distance_card = pn.Column(
    pn.bind(distance_head, player_w),
    pn.pane.Plotly(pn.bind(make_distance_figure, player_w), sizing_mode="stretch_width",
                   config={"displayModeBar": False, "responsive": True}),
    styles=CARD_STYLE, sizing_mode="stretch_width", margin=0,
)

content = pn.Column(
    pn.bind(kpi_tiles, player_w),
    pn.Spacer(height=12),
    pn.Row(main_chart, mix_card, sizing_mode="stretch_width", margin=0),
    pn.Spacer(height=16),
    distance_card,
    pn.Spacer(height=16),
    predictor_card,
    sizing_mode="stretch_width", margin=0,
)

page = pn.Column(
    header(),
    pn.Spacer(height=14),
    pn.Row(controls, content, sizing_mode="stretch_width", margin=0),
    html_pane('<div class="foot">CS 133 Data Visualization · SJSU · '
              'Data: Kaggle "NBA Shot Logs"</div>', margin=(18, 0, 0, 0)),
    sizing_mode="stretch_width",
    styles={"padding": "20px 28px"},
)

page.servable(title="NBA Shot Explorer")
