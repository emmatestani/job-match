"""Job Match: type your skills, get the best-fit job position.

Model:   sentence-transformers/all-MiniLM-L6-v2
Dataset: keerthanshetty/resume-skill-extractor-dataset
Run:     streamlit run app.py
"""

import random
from collections import Counter

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import matcher

st.set_page_config(page_title="Job Match", page_icon="💼", layout="wide")


# Streamlit re-runs this whole file on every click, so we cache the slow stuff.
@st.cache_resource(show_spinner="Loading the embedding model (first run downloads ~90 MB)…")
def get_model():
    return matcher.load_model()


@st.cache_resource(show_spinner="Loading job postings and embedding their skills (first run takes a minute or two)…")
def get_jobs():
    return matcher.load_jobs(get_model())


st.title("💼 Job Match")
st.caption(
    f"Model: [`{matcher.MODEL_ID}`](https://huggingface.co/{matcher.MODEL_ID}) · "
    f"Dataset: [`{matcher.DATASET_ID}`](https://huggingface.co/datasets/{matcher.DATASET_ID})"
)

df, emb = get_jobs()
fam = df["family"].to_numpy()

tab_match, tab_data, tab_eval = st.tabs(["🎯 Find my job", "📚 Explore the dataset", "📊 Evaluate"])

# ---- Tab 1: recommend a position ------------------------------------------ #
with tab_match:
    st.write("List your skills, separated by commas. The app finds the real job postings "
             "whose required skills are closest to yours and recommends a position.")
    examples = {
        "(write my own)": "",
        "Aspiring data scientist": "Python, pandas, scikit-learn, statistics, SQL, data visualization",
        "Cloud / DevOps": "Docker, Kubernetes, Terraform, AWS, CI/CD, Linux",
        "Machine learning": "PyTorch, deep learning, NLP, transformers, Python",
        "Data engineering": "SQL, Spark, Airflow, ETL pipelines, Snowflake, Python",
        "Software developer": "Java, REST APIs, microservices, Git, SQL, agile",
    }
    choice = st.selectbox("Pick an example or write your own:", list(examples))
    text = st.text_area("Your skills", value=examples[choice], height=110,
                        placeholder="e.g. Python, SQL, Tableau, statistics")
    k = st.slider("How many closest postings should vote?", 5, 30, 15, key="k_match")

    if st.button("Find my best-fit position", type="primary", disabled=not text.strip()):
        mine = matcher.parse_skills(text)
        query = get_model().encode([", ".join(mine)], normalize_embeddings=True)[0]
        sims = emb @ query
        ranking, top_idx = matcher.vote(sims, fam, k)

        best_family, share = ranking[0]
        headline = df.iloc[top_idx[0]]["title"] if best_family == "Other" else best_family

        c1, c2 = st.columns([1, 2])
        c1.metric("Best-fit position", headline, f"{share:.0%} of the top-{k} matches")
        chart = pd.DataFrame(ranking[:6], columns=["role", "share"]).sort_values("share")
        fig = px.bar(chart, x="share", y="role", orientation="h", range_x=[0, 1],
                     text=chart["share"].map(lambda p: f"{p:.0%}"))
        fig.update_layout(height=260, margin=dict(l=0, r=0, t=10, b=0), yaxis_title=None)
        c2.plotly_chart(fig, width="stretch")

        st.subheader("Closest real job postings")
        rows = []
        for i in top_idx[:5]:
            job = df.iloc[i]
            have, missing = matcher.split_skills(job["skills"], mine)
            rows.append({
                "title": job["title"],
                "match": float(sims[i]),
                "skills you have": ", ".join(have[:6]) or "-",
                "skills to learn": ", ".join(missing[:6]) or "-",
            })
        st.dataframe(
            pd.DataFrame(rows), width="stretch", hide_index=True,
            column_config={"match": st.column_config.ProgressColumn(
                "match", min_value=0, max_value=1, format="%.2f")},
        )

    st.info("Matches come from only ~3,000 postings, mostly tech and data roles. "
            "Skills outside that world (e.g. nursing, carpentry) will give poor results.",
            icon="ℹ️")

# ---- Tab 2: dataset explorer ---------------------------------------------- #
with tab_data:
    c1, c2 = st.columns(2)
    with c1:
        st.metric("Job postings", f"{len(df):,}")
        counts = df["family"].value_counts().reset_index()
        counts.columns = ["role family", "postings"]
        fig = px.bar(counts, x="postings", y="role family", orientation="h", text="postings")
        fig.update_layout(height=340, margin=dict(l=0, r=0, t=10, b=0),
                          yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig, width="stretch")
        st.caption("Role families are grouped from job titles with keywords (see matcher.py).")
    with c2:
        st.markdown("**20 most common required skills**")
        top_skills = Counter(s.lower() for skills in df["skills"] for s in skills).most_common(20)
        sk = pd.DataFrame(top_skills, columns=["skill", "postings"])
        fig = px.bar(sk, x="postings", y="skill", orientation="h")
        fig.update_layout(height=340, margin=dict(l=0, r=0, t=10, b=0),
                          yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig, width="stretch")

    families = sorted(df["family"].unique())
    filt = st.multiselect("Filter by role family", families, default=families)
    query_text = st.text_input("Search titles or skills contains…")
    view = df[df["family"].isin(filt)]
    if query_text:
        hit = (view["title"].str.contains(query_text, case=False, regex=False)
               | view["skills_text"].str.contains(query_text, case=False, regex=False))
        view = view[hit]
    st.dataframe(
        view[["title", "family", "skills_text"]].rename(columns={"skills_text": "required skills"}),
        width="stretch", height=320, hide_index=True,
    )

    st.subheader("Can the recommender recover a real posting's role?")
    if st.button("🎲 Draw a random posting"):
        st.session_state["job_idx"] = random.randrange(len(df))
    i = st.session_state.get("job_idx")
    if i is not None and i < len(df):
        row = df.iloc[i]
        sims = emb @ emb[i]
        sims[i] = -np.inf  # hide the posting itself
        ranking, _ = matcher.vote(sims, fam, 15)
        pred = ranking[0][0]
        st.markdown(f"**{row['title']}**: {row['skills_text']}")
        a, b, c = st.columns(3)
        a.metric("True role family", row["family"])
        b.metric("Predicted from skills only", pred, f"{ranking[0][1]:.0%}")
        c.metric("Result", "✅ correct" if pred == row["family"] else "❌ different")

# ---- Tab 3: evaluation ---------------------------------------------------- #
with tab_eval:
    st.write(
        "Hide one posting at a time, predict its role family from its skills alone, and check "
        "against its real title. Postings in the 'Other' family are skipped because they have no label."
    )
    eligible = np.where(fam != "Other")[0]
    if len(eligible) < 100:
        st.warning("Too few labelled postings to evaluate.")
        st.stop()
    n = st.slider("Sample size", 50, len(eligible), min(500, len(eligible)), step=50)
    k_eval = st.slider("Neighbours that vote (k)", 5, 30, 15, key="k_eval")
    seed = st.number_input("Random seed", value=42, step=1)

    if st.button("Run evaluation", type="primary"):
        rng = np.random.default_rng(int(seed))
        idx = rng.choice(eligible, size=n, replace=False)
        with st.spinner(f"Predicting {n} postings…"):
            preds, top1 = matcher.leave_one_out(emb, fam, idx, k_eval)
        truth = fam[idx]
        acc = float(np.mean(np.array(preds) == truth))
        acc1 = float(np.mean(np.array(top1) == truth))
        baseline = float(pd.Series(fam[eligible]).value_counts(normalize=True).iloc[0])

        m1, m2, m3 = st.columns(3)
        m1.metric(f"Accuracy (k={k_eval} vote)", f"{acc:.1%}")
        m2.metric("Accuracy (nearest posting only)", f"{acc1:.1%}")
        m3.metric("Baseline: always guess the commonest role", f"{baseline:.1%}")
        st.caption("Many postings from the same company share almost identical skill lists, so "
                   "this test is easier than real life. Treat the number as an upper bound.")

        cm = pd.crosstab(pd.Series(truth, name="true"), pd.Series(preds, name="predicted"))
        fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues", aspect="auto")
        fig.update_layout(height=420, margin=dict(l=0, r=0, t=10, b=0))
        st.markdown("**Confusion matrix** (rows = true, columns = predicted)")
        st.plotly_chart(fig, width="stretch")

        st.markdown("**Misclassified postings**")
        wrong = pd.DataFrame({"title": df.iloc[idx]["title"].to_numpy(),
                              "true": truth, "predicted": preds})
        st.dataframe(wrong[wrong["true"] != wrong["predicted"]], width="stretch", hide_index=True)