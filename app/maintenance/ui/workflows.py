"""Prediction, intervention, and explanation pages."""
import numpy as np
import pandas as pd
import streamlit as st

from . import chart, export, go, selection_caption, select, workflow
from ..evidence import FD_ATTRIBUTION, IMS_ATTRIBUTION, IMS_OMISSION, table
from ..explanations import sensitivity, tree_shap
from ..scenarios import intervene
from ..settings import CODES, FD, FD_RESULTS, IMS_BATCH, MODELS, UNITS


def prediction(registry, predictor, dataset, focus):
    st.title("Predict & Monitor")
    st.caption("On-demand inference from benchmark replay or uploaded observations")
    s = workflow(registry, dataset)
    if s is None:
        return
    selection_caption(s)
    if st.session_state.get("guided"):
        st.info("Faculty demo · Review the four predictions, inspect an input trend, then open Scenario Lab "
                "and Explainable AI. The selected asset and anchor follow you.")
    with st.spinner("Running four frozen models…"):
        results = predictor.compare(dataset, s.history, s.fold, s.seed, s.reference)
    for column, (_, row) in zip(st.columns(4), results.iterrows()):
        column.metric(row.Model, f"{row['Predicted RUL']:.2f}",
                      f"{row['Signed error']:+.2f}" if s.reference is not None else None,
                      delta_color="off")
    if s.reference is not None:
        st.caption(f"Reference RUL {s.reference:.2f} {UNITS[dataset]}. Card deltas show signed error; positive means overestimation.")
    st.subheader("Observed history")
    feature = select("Input to visualize", s.history.features, f"trend_{dataset}")
    source = s.assets.tail(400)
    chart(source, x=s.time, y=feature, kind="line", key="history",
          labels={s.time: s.time.capitalize(), feature: feature.replace("_", " ").capitalize()})
    st.caption(f"{len(s.history.values)} observed and {s.history.steps - len(s.history.values)} padded input positions "
               f"in the model window. History chart shows up to 400 observations through the selected anchor.")
    st.caption(f"Input checks passed · {len(s.history.features)} finite, ordered inputs per observation · "
               + ("seven snapshots within the gap limit" if s.fold else "one engine and trailing cycles"))
    st.subheader("Prediction comparison")
    details = results.loc[results.Model.eq(focus)].iloc[0]
    st.caption(f"Focused model · {focus} · {details.Device} · {details['Inference ms']:.2f} ms. "
               "Inference timing excludes artifact loading, preprocessing, and chart rendering.")
    st.dataframe(results, hide_index=True, use_container_width=True)
    export(results, s, predictor, "prediction-comparison")
    export(results.loc[results.Model.eq(focus)], s, predictor, "focused-prediction")
    left, right = st.columns(2)
    left.button("Open Scenario Lab", on_click=go, args=("Scenario Lab",))
    right.button("Open Explainable AI", on_click=go, args=("Explainable AI",))


def scenarios(registry, predictor, dataset, focus):
    st.title("Scenario Lab")
    st.caption("Individual prediction sensitivity and archived aggregate robustness")
    s = workflow(registry, dataset)
    if s is None:
        return
    selection_caption(s)
    left, center, right = st.columns(3)
    noise = left.slider("Normalized Gaussian SD", 0.0, 0.30, 0.0, 0.01, key="noise")
    seed = int(center.number_input("Perturbation seed", 0, 2**32 - 1, 42, key="scenario_seed"))
    maximum = len(s.history.values)
    keep_key = f"history_keep_{dataset}_{maximum}"
    keep = right.slider("Retained observations", 1, maximum, maximum, key=keep_key) if maximum > 1 else 1
    drop = st.multiselect("Missing inputs to impute at the fitted mean", s.history.features,
                          key=f"missing_{dataset}_{s.fold}")
    noise_inputs = None
    if noise and st.checkbox("Choose inputs for Gaussian noise", key=f"noise_subset_{dataset}"):
        noise_inputs = st.multiselect("Inputs receiving Gaussian noise", s.history.features,
                                      key=f"noise_inputs_{dataset}_{s.fold}")
    changed = intervene(s.history, noise=noise, noise_features=noise_inputs, omitted=drop, retain=keep, seed=seed)
    with st.spinner("Evaluating the shared scenario across four models…"):
        predictions, _ = predictor.predict(dataset, np.stack([s.history.tensor(), changed.tensor()]),
                                            fold=s.fold, seed=s.seed)
    result = pd.DataFrame([(name, *p, p[1] - p[0]) for name, p in predictions.items()],
                          columns=["Model", "Clean RUL", "Scenario RUL", "Signed change"])
    st.subheader("Selected observation")
    graph = result.melt(id_vars="Model", value_vars=["Clean RUL", "Scenario RUL"], var_name="Input", value_name="RUL")
    chart(graph, x="Input", y="RUL", color="Model", barmode="group", key="scenario",
          labels={"RUL": f"RUL ({UNITS[dataset]})"})
    st.caption(f"{keep} observations retained, {s.history.steps - keep} padded. Signed change equals scenario minus clean prediction.")
    st.dataframe(result, hide_index=True, use_container_width=True)
    export(result.assign(Unit=UNITS[dataset], Noise_SD=noise, Perturbation_seed=seed,
                         Noise_inputs="all" if noise_inputs is None else "|".join(noise_inputs),
                         Retained_observations=keep, Imputed_inputs="|".join(drop)), s, predictor, "scenario-results")
    st.subheader("Archived aggregate robustness")
    mode = st.radio("Experiment", ("Noise", "Missing inputs", "Limited history"), horizontal=True)
    if dataset == FD:
        file = {"Noise": "sensor_noise_summary", "Missing inputs": "missing_sensor_summary",
                "Limited history": "limited_history_performance"}[mode]
        data = table(registry.root, f"{FD_RESULTS}/{file}.csv")
        if mode == "Limited history":
            groups = list(data.Group.unique())
            group = st.selectbox("Archived cohort", groups, index=groups.index("At least 30 cycles"))
            data = data.loc[data.Group.eq(group)]
            x, y = "History_Cap", "RMSE"
        else:
            x, y = "Severity", "RMSE_mean"
        color = "Model"
    else:
        data = table(registry.root, f"{IMS_BATCH}/robustness_balanced.csv")
        scenario = {"Noise": "noise", "Missing inputs": "missing", "Limited history": "history"}[mode]
        data = data.loc[data.scenario.eq(scenario) & data.training_seed.eq(42)]
        x, y, color = "level", "rmse_hours_mean", "method"
        st.caption("Experiment-balanced results · primary training seed 42")
    chart(data.sort_values(x), x=x, y=y, color=color, kind="line", markers=True, key="aggregate",
          labels={y: f"RMSE ({UNITS[dataset]})"})
    if dataset != FD:
        st.subheader("IMS Set 1 · Recorded acquisition-axis experiment")
        axes = table(registry.root, f"{IMS_BATCH}/robustness_per_fold_and_bearing.csv")
        axes = axes.loc[axes.scenario.eq("axis_outage") & axes.stratum.eq("experiment") & axes.training_seed.eq(42)].copy()
        axes["Retained axis"] = axes.level.astype(int).astype(str)
        chart(axes, x="Retained axis", y="rmse_change_pct_mean", color="method", barmode="group",
              key="axes", labels={"rmse_change_pct_mean": "RMSE change (%)"})
        st.caption("The archived study used feature values from one surviving recorded axis per Set 1 bearing.")


def explain(registry, predictor, dataset, focus):
    st.title("Explainable AI")
    st.caption("Model reliance under explicit interventions")
    s = workflow(registry, dataset)
    if s is None:
        return
    selection_caption(s)
    st.subheader(f"Local explanation · {focus}")
    with st.spinner("Computing local contributions…"):
        if focus == "XGBoost":
            local, base, margin = tree_shap(predictor, dataset, s.history, s.fold, s.seed)
            value = "Contribution"
            st.caption(f"Native XGBoost TreeSHAP · base {base:.3f} + grouped contributions = "
                       f"raw margin {margin:.3f} {UNITS[dataset]}. Displayed RUL is floored at zero.")
        else:
            local = sensitivity(predictor, dataset, focus, s.history, s.fold, s.seed)
            value = "Change in RUL"
            st.caption("One input at a time is replaced with its fitted mean at every lag. Bars show signed prediction change.")
    chart(local.sort_values(value), x="Input", y=value, key="local",
          labels={value: f"{value} ({UNITS[dataset]})"})
    st.subheader("Archived global importance and omission vulnerability")
    if dataset == FD:
        saved = table(registry.root, FD_ATTRIBUTION)
        data = saved.loc[saved.Model.eq(focus), ["Sensor", "Delta_RMSE", "Official_Zero_Impute_Delta_RMSE"]].copy()
    else:
        shift = table(registry.root, IMS_ATTRIBUTION)
        omission = table(registry.root, IMS_OMISSION)
        filters = lambda rows: rows.experiment.eq(s.fold) & rows.method.eq(CODES[focus])
        data = shift.loc[filters(shift), ["feature", "rmse_delta_hours"]].merge(
            omission.loc[filters(omission), ["feature", "rmse_delta_hours"]], on="feature", suffixes=("_shift", "_omit"))
        st.caption("Archived global evidence uses seed 42, irrespective of the local explanation seed.")
    data.columns = ["Input", "Shift ΔRMSE", "Omission ΔRMSE"]
    tabs = st.tabs(["Trajectory-shift ranking", "Omission ranking", "Agreement"])
    with tabs[0]:
        chart(data.sort_values("Shift ΔRMSE", ascending=False), x="Input", y="Shift ΔRMSE", key="shift")
    with tabs[1]:
        chart(data.sort_values("Omission ΔRMSE", ascending=False), x="Input", y="Omission ΔRMSE", key="omit")
    with tabs[2]:
        chart(data, x="Shift ΔRMSE", y="Omission ΔRMSE", kind="scatter", hover_name="Input", key="agreement")
        st.dataframe(data, hide_index=True)
    st.caption(f"Changes are in {UNITS[dataset]}. Trajectory shifts use development data. "
               "Omission vulnerability uses held-out data. These interventions describe model reliance.")
