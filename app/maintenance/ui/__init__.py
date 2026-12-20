"""Shared dashboard controls, charts, and export components."""
from dataclasses import dataclass
from functools import lru_cache

import pandas as pd
import plotly.express as px
import streamlit as st

from ..datasets.fd004 import FD004
from ..datasets.ims import Bearing
from ..evidence import FD_TERMINAL, table
from ..settings import DATASETS, FD, FOLDS, IMS_RESULTS, MODELS, SEEDS, UNITS

COLORS = dict(zip(MODELS, ("#2674ad", "#007e68", "#8755af", "#bb5d18")))
COLORS.update(dict(zip(("RF", "XGB"), (COLORS["Random Forest"], COLORS["XGBoost"]))))
for label, shade in (("Mean", "#64748b"), ("Median", "#94a3b8"), ("Age", "#475569")):
    COLORS[label] = shade
    COLORS[f"{label} baseline"] = shade
PAGES = ("Overview", "Predict & Monitor", "Scenario Lab", "Explainable AI", "Model Performance",
         "Cross-Dataset Research", "Methodology and Limitations")

STYLE = """
<style>
.block-container {max-width: 1320px; padding-top: 2rem; padding-bottom: 2rem;}
[data-testid="stSidebar"] {border-right: 1px solid #d7e2eb;}
[data-testid="stMetric"] {border: 1px solid #d7e2eb; border-top: 3px solid #12786a;
border-radius: .45rem; padding: .65rem .85rem; background: transparent;
background: color-mix(in srgb, currentColor 5%, transparent);}
[data-testid="stMetricValue"] {font-size: clamp(1.25rem, 2.4vw, 2rem);}
h1 {font-size: clamp(1.45rem, 3vw, 2.25rem);}
h2 {font-size: 1.35rem;}
</style>
"""


def select(label, options, key, container=st, default=None):
    options = list(options)
    widget = f"widget_{key}"
    value = st.session_state.get(key, default)
    if value not in options:
        value = options[0]
    if st.session_state.get(widget) not in options:
        st.session_state[widget] = value

    def update():
        st.session_state[key] = st.session_state[widget]

    result = container.selectbox(label, options, key=widget, on_change=update)
    st.session_state[key] = result
    return result


def go(page):
    st.session_state["page"] = page
    st.session_state["widget_page"] = page


def reset():
    st.session_state.clear()


def demo(dataset):
    reset()
    st.session_state.update(dataset=dataset, source="Benchmark replay", fold="set2",
                            asset_fd=1, asset_set2=1, seed=42, model="XGBoost", guided=True)
    go("Predict & Monitor")


def sidebar():
    box = st.sidebar
    box.markdown("### Predictive Maintenance Analytics")
    box.caption("Robust and Explainable Remaining Useful Life Prediction")
    page = select("Page", PAGES, "page", box)
    dataset = select("Dataset", DATASETS, "dataset", box)
    model = select("Model focus", MODELS, "model", box, "XGBoost")
    box.divider()
    box.caption("Guided faculty demonstrations")
    box.button("FD004 turbofan", on_click=demo, args=(FD,), use_container_width=True)
    box.button("IMS bearing", on_click=demo, args=(DATASETS[1],), use_container_width=True)
    box.button("Reset to defaults", on_click=reset, use_container_width=True)
    return page, dataset, model


@lru_cache(maxsize=12)
def adapter(registry, dataset, fold):
    return FD004(registry) if dataset == FD else Bearing(registry, fold)


def download(label, frame, filename, key):
    st.download_button(label, frame.to_csv(index=False).encode(), filename, "text/csv", key=key)


def chart(frame, *, x, y, color=None, kind="bar", key, **kwargs):
    draw = {"bar": px.bar, "line": px.line, "scatter": px.scatter}[kind]
    figure = draw(frame, x=x, y=y, color=color, color_discrete_map=COLORS,
                  color_discrete_sequence=["#2674ad", "#007e68", "#8755af", "#bb5d18"], **kwargs)
    if kind == "bar" and color == x:
        figure.update_layout(barmode="overlay", showlegend=False)
        figure.update_traces(width=0.65)
    figure.update_layout(height=350, margin=dict(l=12, r=16, t=56 if color and color != x else 18, b=12),
                         legend=dict(orientation="h", y=1.03, yanchor="bottom"),
                         hoverlabel=dict(namelength=-1))
    st.plotly_chart(figure, use_container_width=True, key=key)


@dataclass
class Selection:
    dataset: str
    source: str
    assets: pd.DataFrame
    asset: object
    time: str
    anchor: object
    history: object
    fold: str
    seed: int
    reference: float | None

    def provenance(self):
        return {"Dataset": self.dataset, "Source": self.source, "Asset": self.asset,
                "Anchor": str(self.anchor), "Fold": self.fold if self.dataset != FD else "Official",
                "Training seed": self.seed if self.dataset != FD else None,
                "Observed inputs": len(self.history.values), "Padded inputs": self.history.steps - len(self.history.values)}


def workflow(registry, dataset):
    source = select("Input source", ("Benchmark replay", "CSV upload"), "source", st.sidebar)
    fold = select("IMS outer test fold", FOLDS, "fold", st.sidebar) if dataset != FD else None
    seed = select("IMS training seed", SEEDS, "seed", st.sidebar) if dataset != FD else 42
    if dataset != FD and source == "CSV upload":
        st.sidebar.caption("Choose a frozen IMS fold for the upload. Its development runs and scaler follow the selected checkpoint.")
    service = adapter(registry, dataset, fold)
    asset_name, time = service.columns[:2]
    suffix = "fd" if dataset == FD else fold
    if source == "CSV upload":
        st.info("Upload a history using the selected dataset schema. Values must be in the original sensor or extracted-feature units.")
        download("Download sample CSV", service.examples.head(12), f"{suffix}-sample.csv", "sample")
        file = st.file_uploader("Observation history CSV", type=["csv"], key=f"file_{suffix}")
        content_key = f"bytes_{suffix}"
        if file is not None:
            st.session_state[content_key] = file.getvalue()
        content = st.session_state.get(content_key)
        if content is None:
            return None
        if file is None:
            st.caption("Using the uploaded history saved for this session.")
        rows = service.upload(content)
    else:
        rows = service.examples
    asset = select("Engine" if dataset == FD else "Bearing", rows[asset_name].unique(),
                   f"asset_{suffix}_{source}", st.sidebar,
                   st.session_state.get(f"asset_{suffix}"))
    st.session_state[f"asset_{suffix}"] = asset
    rows = rows.loc[rows[asset_name].eq(asset)].sort_values(time)
    anchors = rows[time].tolist()
    if dataset != FD and source == "Benchmark replay":
        saved = table(registry.root, f"{IMS_RESULTS}/{fold}_predictions.csv")
        saved = saved.loc[saved.bearing.eq(asset) & saved.method.eq("RF") & saved.seed.eq(42)].copy()
        saved["timestamp"] = pd.to_datetime(saved.timestamp)
        references = saved.set_index("timestamp").actual_hours
        anchors = [anchor for anchor in anchors if anchor in references.index]
    anchor = select("Cycle" if dataset == FD else "Snapshot timestamp", anchors,
                    f"anchor_{suffix}_{source}_{asset}", st.sidebar, anchors[-1])
    history = service.history(rows, anchor)
    reference = None
    if source == "Benchmark replay":
        if dataset == FD:
            terminal = table(registry.root, FD_TERMINAL).set_index("engine_id").loc[asset]
            reference = float(terminal.Actual_RUL + terminal.cycle - anchor)
        else:
            reference = float(references.loc[anchor])
    return Selection(dataset, source, rows.loc[rows[time].le(anchor)], asset, time, anchor,
                     history, fold, seed, reference)


def export(frame, selection, predictor, filename):
    records = frame.assign(**selection.provenance())
    if "Model" in records:
        paths = {family: predictor.registry.model(selection.dataset, family, selection.fold, selection.seed)[0]
                 .relative_to(predictor.registry.root).as_posix() for family in MODELS}
        records["Checkpoint"] = records.Model.map(paths)
    download(f"Download {filename.replace('-', ' ')} CSV", records, f"{filename}.csv", f"download_{filename}")


def selection_caption(s):
    st.caption(f"{s.source} · Asset {s.asset} · {s.anchor} · {UNITS[s.dataset]}"
               + (f" · Held-out fold {s.fold} · Seed {s.seed}" if s.fold else " · FD004 official freeze"))
