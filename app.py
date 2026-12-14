from pathlib import Path
import plotly.express as px
import streamlit as st

from src.search_engine import FacultySearchEngine, generate_outreach_email

st.set_page_config(page_title="ScholarMatch — Semantic Faculty Search", layout="wide")

DATA_PATH = Path("data/faculty_profiles.json")


@st.cache_resource
def load_engine() -> FacultySearchEngine:
    return FacultySearchEngine.from_json(DATA_PATH)


engine = load_engine()

st.title("ScholarMatch: Semantic Faculty & Research Matcher")
st.caption(
    "Match your research interests or project ideas to faculty labs using hybrid TF-IDF + Latent Semantic Analysis (LSA)."
)

# Sidebar controls
st.sidebar.header("Search Configuration")
search_mode = st.sidebar.radio(
    "Retrieval Method",
    [
        "Hybrid (TF-IDF + Semantic LSA)",
        "Lexical (TF-IDF Only)",
        "Keyword Overlap",
    ],
)

all_depts = sorted(engine.df["department"].unique())
selected_depts = st.sidebar.multiselect("Departments", all_depts, default=all_depts)
only_accepting = st.sidebar.checkbox("Only show labs accepting students", value=False)
min_score = st.sidebar.slider("Minimum Match Score (%)", 0, 80, 10, step=5)

tab1, tab2, tab3 = st.tabs(
    ["Semantic Search", "Research Landscape Map", "Outreach Email Helper"]
)

# --- TAB 1: Semantic Search ---
with tab1:
    sample_queries = [
        "reinforcement learning for portfolio optimization and risk",
        "retrieval augmented generation and llm evaluation",
        "a/b testing causal inference and user retention",
        "credit risk modeling and explainable ai in fintech",
    ]
    st.markdown("**Try an example query:** " + " · ".join(f"`{q}`" for q in sample_queries[:2]))

    query = st.text_input(
        "Describe your research topic, skills, or project idea",
        value="reinforcement learning for portfolio optimization and risk",
        placeholder="e.g., graph neural networks for financial fraud detection",
    )

    results = engine.search(query, mode=search_mode, top_k=len(engine.df))
    results = results[results["department"].isin(selected_depts)]
    if only_accepting:
        results = results[results["accepting_students"]]
    if query.strip():
        results = results[results["match_score"] >= min_score]

    m1, m2, m3 = st.columns(3)
    m1.metric("Matching Faculty", len(results))
    m2.metric(
        "Top Match Score",
        f"{results['match_score'].max():.1f}%" if not results.empty else "0.0%",
    )
    m3.metric("Retrieval Mode", search_mode.split(" ")[0])

    if results.empty:
        st.info("No faculty matched the current query and filters. Try lowering the minimum match score or broadening your query.")
    else:
        for _, row in results.iterrows():
            status = "Accepting Students" if row["accepting_students"] else "Currently Full"
            with st.container(border=True):
                top_l, top_r = st.columns([4, 1])
                top_l.subheader(f"{row['name']} — {row['department']}")
                top_l.caption(f"{row['lab']} · {status}")
                top_r.metric("Match", f"{row['match_score']:.1f}%")

                st.write(row["bio"])
                st.markdown(f"**Recent Focus:** {row['recent_topics']}")
                st.markdown(
                    "**Research Areas:** "
                    + ", ".join(f"`{area}`" for area in row["research_areas"])
                )
                if row["matched_tags"]:
                    st.markdown(
                        "**Direct Term Overlap:** "
                        + ", ".join(row["matched_tags"])
                    )
                st.caption(
                    f"Score breakdown — Lexical TF-IDF: {row['lexical_score']:.1f}% | Semantic LSA: {row['semantic_score']:.1f}%"
                )

# --- TAB 2: Research Landscape Map ---
with tab2:
    st.subheader("2D Semantic Map of Faculty Research Labs")
    st.caption(
        "Projected using TruncatedSVD over TF-IDF vectors — labs closer together share overlapping research methods or domains."
    )
    landscape_df = engine.get_landscape_df()
    landscape_df = landscape_df[landscape_df["department"].isin(selected_depts)]

    fig_map = px.scatter(
        landscape_df,
        x="x",
        y="y",
        color="department",
        hover_name="name",
        hover_data={"lab": True, "areas": True, "x": False, "y": False},
        title="Faculty Research Similarity Map (2D SVD Projection)",
        height=500,
    )
    fig_map.update_traces(marker=dict(size=14, line=dict(width=1, color="white")))
    st.plotly_chart(fig_map, use_container_width=True)

    dept_counts = (
        landscape_df.groupby("department", as_index=False)["id"]
        .count()
        .rename(columns={"id": "Faculty Count"})
    )
    fig_dept = px.bar(
        dept_counts,
        x="department",
        y="Faculty Count",
        color="department",
        title="Faculty Coverage by Department",
    )
    fig_dept.update_layout(showlegend=False)
    st.plotly_chart(fig_dept, use_container_width=True)

# --- TAB 3: Outreach Email Helper ---
with tab3:
    st.subheader("Draft a Tailored Research Outreach Email")
    c1, c2 = st.columns(2)
    student_name = c1.text_input("Your Name", value="Your Name")
    background = c2.text_input(
        "Short Background",
        value="an undergraduate student interested in ML, data, and quantitative analytics",
    )
    prof_names = engine.df["name"].tolist()
    chosen_prof = st.selectbox("Select Faculty Member", prof_names)
    prof_row = engine.df[engine.df["name"] == chosen_prof].iloc[0]

    email_text = generate_outreach_email(student_name, background, query, prof_row)
    st.text_area("Generated Email Draft", value=email_text, height=260)
