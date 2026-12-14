import json
import os
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from groq import Groq


REQUIRED_COLUMNS = {
    "call_id",
    "agent_id",
    "call_date",
    "duration_sec",
    "transcript",
    "resolved",
}

CHECKLIST_ITEMS = ["Greeting", "Verification", "Empathy", "Resolution", "Closing"]


load_dotenv()

st.set_page_config(
    page_title="Agent Call Quality Dashboard",
    page_icon=":telephone_receiver:",
    layout="wide",
)


def read_uploaded_csv(uploaded_file: Any) -> pd.DataFrame:
    if uploaded_file is None:
        raise ValueError("Please upload a CSV file.")

    if uploaded_file.size == 0:
        raise ValueError("The uploaded file is empty.")

    try:
        return pd.read_csv(uploaded_file)
    except pd.errors.EmptyDataError:
        raise ValueError("The uploaded CSV is empty.")
    except pd.errors.ParserError:
        raise ValueError("The uploaded file could not be parsed as a valid CSV.")


def validate_dataframe(df: pd.DataFrame) -> list[str]:
    if df.empty:
        return ["The CSV contains no call records."]

    missing = sorted(REQUIRED_COLUMNS - set(df.columns))
    if missing:
        return [f"Missing required column(s): {', '.join(missing)}"]

    missing_values = df[list(REQUIRED_COLUMNS)].isna().sum()
    missing_values = missing_values[missing_values > 0]
    if not missing_values.empty:
        details = ", ".join(
            f"{column} ({count} row(s))"
            for column, count in missing_values.items()
        )
        return [f"Required fields contain blank values: {details}"]

    if not pd.to_numeric(df["duration_sec"], errors="coerce").notna().all():
        return ["The duration_sec column must contain only numeric values."]

    return []


def normalize_resolved(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value == 1

    text = str(value).strip().lower()
    return text in {"yes", "y", "true", "1", "resolved"}


def build_agent_metrics(df: pd.DataFrame) -> pd.DataFrame:
    metrics = df.copy()
    metrics["duration_sec"] = pd.to_numeric(metrics["duration_sec"], errors="coerce")
    metrics["is_resolved"] = metrics["resolved"].apply(normalize_resolved)

    result = (
        metrics.groupby("agent_id", as_index=False)
        .agg(
            calls=("call_id", "count"),
            average_duration_sec=("duration_sec", "mean"),
            resolution_rate=("is_resolved", "mean"),
        )
        .sort_values("agent_id")
    )
    result["average_duration_sec"] = result["average_duration_sec"].round(1)
    result["resolution_rate"] = (result["resolution_rate"] * 100).round(1)
    return result


def extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:].strip()
    return json.loads(text)


def analyze_call(client: Groq, model: str, call: pd.Series) -> dict[str, Any]:
    prompt = f"""
Analyze this customer support call transcript.

Return ONLY one valid JSON object with this exact structure:
{{
  "summary": ["issue", "action", "outcome"],
  "checklist": {{
    "Greeting": "Yes or No",
    "Verification": "Yes or No",
    "Empathy": "Yes or No",
    "Resolution": "Yes or No",
    "Closing": "Yes or No"
  }},
  "coaching_tip": "One concise, specific coaching tip"
}}

Rules:
- summary must contain exactly 3 bullet strings: issue, action, outcome.
- checklist values must be only "Yes" or "No".
- base each score on evidence in the transcript.
- coaching_tip must be one practical tip for this call.

Call ID: {call["call_id"]}
Agent ID: {call["agent_id"]}
Recorded resolved status: {call["resolved"]}
Transcript:
{call["transcript"]}
"""

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a customer service quality analyst. "
                    "Return only valid JSON, with no Markdown or commentary."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
        max_completion_tokens=700,
        response_format={"type": "json_object"},
    )

    result = extract_json(response.choices[0].message.content)
    summary = result.get("summary")
    checklist = result.get("checklist")

    if not isinstance(summary, list) or len(summary) != 3:
        raise ValueError("Groq returned an invalid summary.")
    if not isinstance(checklist, dict):
        raise ValueError("Groq returned an invalid checklist.")

    normalized_checklist = {}
    for item in CHECKLIST_ITEMS:
        value = str(checklist.get(item, "No")).strip().title()
        normalized_checklist[item] = "Yes" if value == "Yes" else "No"

    tip = result.get("coaching_tip")
    if not isinstance(tip, str) or not tip.strip():
        tip = "Review the call and identify one specific behavior to improve next time."

    return {
        "summary": [str(point).strip() for point in summary],
        "checklist": normalized_checklist,
        "coaching_tip": tip.strip(),
    }


st.title("Agent Call Quality Dashboard")
st.caption("Upload support call transcripts for summary, checklist scoring, coaching, and agent-level reporting.")

with st.sidebar:
    st.header("Configuration")
    api_key = os.getenv("GROQ_API_KEY")
    model = st.text_input(
        "Groq model",
        value=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        help="Set GROQ_MODEL in .env to change the default.",
    )
    if api_key:
        st.success("GROQ_API_KEY loaded")
    else:
        st.warning("GROQ_API_KEY not found. Add it to a .env file.")

uploaded_file = st.file_uploader(
    "Upload call transcript CSV",
    type=["csv"],
    help="CSV must include call_id, agent_id, call_date, duration_sec, transcript, and resolved.",
)

if uploaded_file is None:
    st.info("Upload a CSV to begin.")
    st.stop()

try:
    df = read_uploaded_csv(uploaded_file)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

df = df.copy()
validation_errors = validate_dataframe(df)
if validation_errors:
    for error in validation_errors:
        st.error(error)
    st.stop()

df["duration_sec"] = pd.to_numeric(df["duration_sec"], errors="raise")
df["call_date"] = pd.to_datetime(df["call_date"], errors="coerce")

st.subheader("CSV Preview")
st.dataframe(df, use_container_width=True)

metrics = build_agent_metrics(df)

st.subheader("Agent-Level Quality Dashboard")
metric_col1, metric_col2, metric_col3 = st.columns(3)
metric_col1.metric("Calls", f"{len(df):,}")
metric_col2.metric(
    "Average Duration",
    f"{df['duration_sec'].mean():.1f} sec",
)
metric_col3.metric(
    "Overall Resolution Rate",
    f"{df['resolved'].apply(normalize_resolved).mean() * 100:.1f}%",
)

table_col, chart_col = st.columns([1, 1])
with table_col:
    st.dataframe(
        metrics.rename(
            columns={
                "agent_id": "Agent",
                "calls": "Calls",
                "average_duration_sec": "Avg Duration (sec)",
                "resolution_rate": "Resolution Rate (%)",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )
with chart_col:
    st.bar_chart(
        metrics.set_index("agent_id")["resolution_rate"],
        use_container_width=True,
    )

st.divider()
st.subheader("Call Analysis")

if not api_key:
    st.error("Set GROQ_API_KEY in a .env file before analyzing calls.")
    st.stop()

try:
    client = Groq(api_key=api_key)
except Exception as exc:
    st.error(f"Could not initialize the Groq client: {exc}")
    st.stop()

analysis_key = f"{uploaded_file.name}:{uploaded_file.size}:{model}"
if "analysis_key" not in st.session_state or st.session_state["analysis_key"] != analysis_key:
    st.session_state["analysis_key"] = analysis_key
    st.session_state["call_analyses"] = {}

analyze_button = st.button(
    "Analyze all calls",
    type="primary",
    use_container_width=True,
)

if analyze_button:
    progress = st.progress(0, text="Analyzing calls...")
    analyses = {}
    failed_calls = []

    for index, (_, call) in enumerate(df.iterrows(), start=1):
        progress.progress(
            (index - 1) / len(df),
            text=f"Analyzing call {index} of {len(df)}",
        )
        try:
            analyses[str(call["call_id"])] = analyze_call(client, model, call)
        except Exception as exc:
            failed_calls.append((str(call["call_id"]), str(exc)))

    st.session_state["call_analyses"] = analyses
    progress.progress(1.0, text="Analysis complete")

    if failed_calls:
        st.warning(f"{len(failed_calls)} call(s) could not be analyzed.")
        with st.expander("View analysis errors"):
            for call_id, error in failed_calls:
                st.write(f"- **{call_id}:** {error}")

analyses = st.session_state.get("call_analyses", {})

if analyses:
    st.success(f"Analyzed {len(analyses)} call(s).")
    call_choices = [
        str(call_id)
        for call_id in df["call_id"].astype(str).tolist()
        if str(call_id) in analyses
    ]

    selected_call_id = st.selectbox("Select a call", call_choices)
    selected_row = df[df["call_id"].astype(str) == str(selected_call_id)].iloc[0]
    selected_analysis = analyses[str(selected_call_id)]

    detail_col1, detail_col2 = st.columns([1, 1])
    with detail_col1:
        st.markdown("### 3-Bullet Summary")
        for point in selected_analysis["summary"]:
            st.markdown(f"- {point}")

        st.markdown("### Coaching Tip")
        st.info(selected_analysis["coaching_tip"])

    with detail_col2:
        st.markdown("### Quality Checklist")
        checklist_df = pd.DataFrame(
            [
                {"Item": item, "Score": selected_analysis["checklist"][item]}
                for item in CHECKLIST_ITEMS
            ]
        )
        st.dataframe(
            checklist_df,
            use_container_width=True,
            hide_index=True,
        )

    with st.expander("View transcript and call details"):
        st.write(
            {
                "call_id": selected_row["call_id"],
                "agent_id": selected_row["agent_id"],
                "call_date": (
                    selected_row["call_date"].strftime("%Y-%m-%d")
                    if pd.notna(selected_row["call_date"])
                    else ""
                ),
                "duration_sec": int(selected_row["duration_sec"]),
                "resolved": selected_row["resolved"],
            }
        )
        st.write(selected_row["transcript"])