"""Dataset Doctor — Streamlit UI (Phase 1.6)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from doctor import Severity, __version__, audit, load
from doctor.report import Report

_MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # 100 MB
_DEMO_PATH = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "demo_churn.csv"


@st.cache_data(show_spinner=False)
def _run_audit_from_bytes(
    file_bytes: bytes,
    filename: str,
    target_column: str | None,
    task_type: str | None,
    date_column: str | None,
    sensitive_columns: tuple[str, ...],
    run_ml: bool,
) -> dict:
    suffix = Path(filename).suffix or ".csv"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file_bytes)
        tmp_path = Path(tmp.name)
    try:
        report = audit(
            tmp_path,
            target=target_column,
            task_type=task_type,  # type: ignore[arg-type]
            date_column=date_column,
            sensitive_columns=list(sensitive_columns) if sensitive_columns else None,
            run_ml=run_ml,
        )
        report.dataset_name = filename
        return report.model_dump(mode="json")
    finally:
        tmp_path.unlink(missing_ok=True)


@st.cache_data(show_spinner=False)
def _inspect_columns(file_bytes: bytes, filename: str) -> list[str]:
    suffix = Path(filename).suffix or ".csv"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file_bytes)
        tmp_path = Path(tmp.name)
    try:
        loaded = load(tmp_path, max_sample_rows=1_000)
        return loaded.sample.columns
    finally:
        tmp_path.unlink(missing_ok=True)


def main() -> None:
    st.set_page_config(page_title="Dataset Doctor", layout="wide")
    st.title(f"Dataset Doctor v{__version__}")
    st.caption("Upload a CSV, TSV, or Parquet file (max 100 MB) to run automated ML diagnostics.")

    col_up, col_demo = st.columns([3, 1])
    with col_up:
        uploaded = st.file_uploader("Upload dataset", type=["csv", "tsv", "parquet", "pq"])
    with col_demo:
        st.write("")
        st.write("")
        if _DEMO_PATH.exists() and st.button(
            "Load Demo Dataset", type="primary", use_container_width=True
        ):
            st.session_state["demo_bytes"] = _DEMO_PATH.read_bytes()
            st.session_state["demo_name"] = _DEMO_PATH.name

    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        filename = uploaded.name
        st.session_state.pop("demo_bytes", None)
        st.session_state.pop("demo_name", None)
    elif "demo_bytes" in st.session_state:
        raw_bytes = st.session_state["demo_bytes"]
        filename = st.session_state["demo_name"]
    else:
        st.info("Upload a dataset or click **Load Demo Dataset** to begin.")
        return

    if len(raw_bytes) > _MAX_UPLOAD_BYTES:
        st.error("File exceeds the 100 MB upload limit.")
        return

    columns = _inspect_columns(raw_bytes, filename)
    is_demo = filename == _DEMO_PATH.name

    with st.sidebar:
        st.header("Configuration")
        target_options = ["(None)"] + columns
        default_target_idx = (
            target_options.index("churned") if is_demo and "churned" in target_options else 0
        )
        target_choice = st.selectbox(
            "Target column (optional)", target_options, index=default_target_idx
        )
        target_col = None if target_choice == "(None)" else target_choice

        task_choice = st.selectbox("Task type", ["auto", "classification", "regression"])
        task_type = None if task_choice == "auto" else task_choice

        date_options = ["(None)"] + columns
        default_date_idx = (
            date_options.index("signup_date") if is_demo and "signup_date" in date_options else 0
        )
        date_choice = st.selectbox(
            "Date/time column (optional)", date_options, index=default_date_idx
        )
        date_col = None if date_choice == "(None)" else date_choice

        avail_sensitive = [c for c in columns if c != target_col]
        default_sensitive = ["region"] if is_demo and "region" in avail_sensitive else []
        sensitive_cols = st.multiselect(
            "Sensitive / protected columns (optional)",
            avail_sensitive,
            default=default_sensitive,
        )
        run_ml = st.checkbox("Run LightGBM leakage & slice probes", value=True)

    with st.spinner("Running diagnostics..."):
        report_dict = _run_audit_from_bytes(
            raw_bytes,
            filename,
            target_col,
            task_type,
            date_col,
            tuple(sensitive_cols),
            run_ml,
        )
        report = Report.model_validate(report_dict)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Rows", f"{report.n_rows:,}")
    col2.metric("Columns", report.n_cols)
    col3.metric("Findings", len(report.findings))
    blockers = sum(1 for f in report.findings if f.severity in (Severity.BLOCKER, Severity.DANGER))
    col4.metric("Blockers / Danger", blockers)

    dl1, dl2 = st.columns(2)
    dl1.download_button(
        "Download Markdown Report",
        data=report.to_markdown(),
        file_name=f"{Path(filename).stem}_doctor.md",
        mime="text/markdown",
    )
    dl2.download_button(
        "Download PDF Report",
        data=report.to_pdf_bytes(),
        file_name=f"{Path(filename).stem}_doctor.pdf",
        mime="application/pdf",
    )

    tab_profile, tab_target, tab_findings, tab_deep = st.tabs(
        ["Profile", "Target", "Findings", "Deep Diagnostics"]
    )

    with tab_profile:
        st.subheader("Column Profile")
        cols_prof = report.profile.get("columns", {})
        if cols_prof:
            rows = [
                {
                    "column": name,
                    "dtype": info["dtype"],
                    "null_count": info["null_count"],
                    "null_pct": info["null_pct"],
                    "n_unique": info["n_unique"],
                    "semantic": info.get("semantic_type", ""),
                }
                for name, info in cols_prof.items()
            ]
            st.dataframe(rows, use_container_width=True)

    with tab_target:
        st.subheader("Target Summary")
        if not report.target_summary:
            st.info("Select a target column in the sidebar to inspect target diagnostics.")
        else:
            st.json(report.target_summary)

    with tab_findings:
        st.subheader("Diagnostic Findings (Sorted by Severity)")
        for f in report.sorted_findings():
            badge = f.severity.value.upper()
            header = f"[{badge}] {f.title}" + (f" (`{f.column}`)" if f.column else "")
            with st.expander(header, expanded=f.severity in (Severity.BLOCKER, Severity.DANGER)):
                st.write(f.detail)
                if f.suggested_fix_code:
                    st.code(f.suggested_fix_code, language="python")
                if f.evidence:
                    st.json(f.evidence)

    with tab_deep:
        st.subheader("Leakage, Missingness, Drift & Fairness")
        if report.leakage:
            st.markdown("**Leakage Probes**")
            st.json(report.leakage)
        if report.missingness:
            st.markdown("**Missingness Forensics**")
            st.json(report.missingness)
        if report.correlation:
            st.markdown("**Multicollinearity & Clusters**")
            st.json(
                {
                    "clusters": report.correlation.get("clusters", []),
                    "vif": report.correlation.get("vif", {}),
                }
            )
        if report.fairness:
            st.markdown("**Fairness & Slice Metrics**")
            st.json(report.fairness)


if __name__ == "__main__":
    main()
