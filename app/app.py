"""Streamlit entry point for Predictive Maintenance Analytics."""
import streamlit as st

from maintenance.inference import Predictor
from maintenance.registry import Registry
from maintenance.settings import research_root
from maintenance.ui import STYLE, sidebar
from maintenance.ui.research import cross_dataset, methodology, overview, performance
from maintenance.ui.workflows import explain, prediction, scenarios

st.set_page_config(page_title="Predictive Maintenance Analytics", page_icon="⚙", layout="wide")
st.markdown(STYLE, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Verifying frozen research artifacts…")
def resources(root):
    registry = Registry(root)
    return registry, Predictor(registry)


try:
    registry, predictor = resources(research_root())
except (OSError, ValueError, KeyError) as error:
    st.title("Predictive Maintenance Analytics")
    st.error(str(error))
    st.caption("Check the original project path and the missing or mismatched artifact, then restart the app.")
    st.stop()

page, dataset, focus = sidebar()
try:
    if page == "Overview":
        overview()
    elif page == "Predict & Monitor":
        prediction(registry, predictor, dataset, focus)
    elif page == "Scenario Lab":
        scenarios(registry, predictor, dataset, focus)
    elif page == "Explainable AI":
        explain(registry, predictor, dataset, focus)
    elif page == "Model Performance":
        performance(registry, dataset)
    elif page == "Cross-Dataset Research":
        cross_dataset(registry)
    else:
        methodology(registry)
except (ValueError, OSError) as error:
    st.error(str(error))
