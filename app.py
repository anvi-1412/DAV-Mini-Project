"""
Kindle Review Detective - Streamlit Dashboard
Run:  streamlit run app.py
Needs: streamlit plotly pandas numpy scikit-learn   (nltk optional, for better sentiment)
Put your reviews CSV in the same folder (any file name works) or upload it in the sidebar.
"""

import html
import re
from collections import Counter

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

st.set_page_config(page_title="Kindle Review Detective", page_icon="🕵️", layout="wide")

import glob
import os

# Finds the CSV automatically, whatever it is called and even if it is in a subfolder
APP_DIR = os.path.dirname(os.path.abspath(__file__))
_found = sorted(glob.glob(os.path.join(APP_DIR, "**", "*.csv"), recursive=True))
CSV_PATH = _found[0] if _found else None

# Clue name -> (weight, plain-English meaning)
CLUES = {
    "near_dup":         (2.0, "Text almost identical to another review"),
    "mismatch":         (2.0, "Star rating and text sentiment disagree"),
    "extreme_reviewer": (1.5, "Reviewer with 5+ reviews, always the same 1 or 5 stars"),
    "same_day_flag":    (1.0, "Reviewer posted 3+ reviews on the same day"),
    "burst_flag":       (1.0, "Inside a burst of 5+ five-star reviews of one book in 7 days"),
    "short_generic":    (1.0, "Very short review with gushing praise"),
    "generic_flag":     (0.5, "Long-ish review with almost no names or specific details"),
    "no_votes":         (0.5, "Nobody voted on whether it was helpful"),
}


# ---------------------------------------------------------------------
# DATA PREPARATION (cleaning + clues + suspicion score)
# ---------------------------------------------------------------------
def clean_review(text):
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"([a-z])([.!?])([A-Z])", r"\1\2 \3", text)
    return re.sub(r"\s+", " ", text).strip()


def nlp_clean(text):
    words = re.findall(r"[a-z]+", text.lower())
    return " ".join(w for w in words if w not in ENGLISH_STOP_WORDS and len(w) > 2)


def get_sentiment_scores(texts):
    try:
        from nltk.sentiment import SentimentIntensityAnalyzer
        sia = SentimentIntensityAnalyzer()
        return texts.apply(lambda t: sia.polarity_scores(t)["compound"]), "VADER"
    except Exception:
        pos = {"great", "good", "love", "loved", "excellent", "amazing", "wonderful", "best", "enjoyed",
               "enjoyable", "fantastic", "awesome", "perfect", "recommend", "fun", "favorite", "beautiful",
               "happy", "interesting", "recommended", "nice", "well"}
        neg = {"bad", "boring", "terrible", "awful", "worst", "hate", "hated", "poor", "waste", "disappointed",
               "disappointing", "dull", "weak", "annoying", "unrealistic", "confusing", "slow", "predictable",
               "mediocre", "horrible", "bland", "lacking", "wasted", "skip"}

        def simple(t):
            words = [w.strip(".,!?;:\"'()").lower() for w in t.split()]
            p = sum(w in pos for w in words)
            n = sum(w in neg for w in words)
            return (p - n) / max(p + n, 1) * min((p + n) / 3, 1)

        return texts.apply(simple), "simple word list"


@st.cache_data(show_spinner="Cleaning data and hunting for clues...")
def prepare(raw: pd.DataFrame):
    df = raw.drop(columns=["Unnamed: 0.1", "Unnamed: 0"], errors="ignore").copy()

    # --- cleaning ---
    df["reviewerName"] = df["reviewerName"].fillna("UNKNOWN")
    df["summary"] = df["summary"].fillna("").apply(clean_review)
    df["reviewText"] = df["reviewText"].fillna("").apply(clean_review)
    df["clean_text"] = df["reviewText"].apply(nlp_clean)
    df["date"] = pd.to_datetime(df["unixReviewTime"], unit="s")
    df["year"] = df["date"].dt.year
    df["weekday"] = df["date"].dt.day_name()
    h = df["helpful"].str.strip("[]").str.split(",", expand=True).astype(int)
    df["helpful_yes"], df["helpful_total"] = h[0], h[1]
    df["word_count"] = df["reviewText"].str.split().str.len()

    # --- text clues ---
    df["exclaim"] = df["reviewText"].str.count("!")
    df["specificity"] = df["reviewText"].str.count(r"\b[A-Z][a-z]+\b") / df["word_count"].clip(lower=1)
    sup = (r"\b(best|amazing|awesome|perfect|must read|loved it|love it|highly recommend|"
           r"great book|wonderful|fantastic|excellent)\b")
    df["superlatives"] = df["reviewText"].str.lower().str.count(sup)

    # --- sentiment mismatch ---
    df["sentiment"], sentiment_method = get_sentiment_scores(df["reviewText"])
    df["mismatch"] = (((df["rating"] >= 4) & (df["sentiment"] < -0.2)) |
                      ((df["rating"] <= 2) & (df["sentiment"] > 0.5))).astype(int)

    # --- reviewer clues ---
    g = df.groupby("reviewerID")["rating"]
    df["reviewer_count"] = g.transform("count")
    df["reviewer_avg"] = g.transform("mean")
    df["reviewer_std"] = g.transform("std").fillna(0)
    df["same_day_reviews"] = df.groupby(["reviewerID", "reviewTime"])["rating"].transform("count")
    df["extreme_reviewer"] = ((df["reviewer_count"] >= 5) & (df["reviewer_std"] == 0) &
                              df["reviewer_avg"].isin([1, 5])).astype(int)

    # --- book clues (5-star burst in 7 days) ---
    df["book_count"] = df.groupby("asin")["rating"].transform("count")
    df = df.sort_values(["asin", "date"]).reset_index(drop=True)
    df["five_star"] = (df["rating"] == 5).astype(int)
    burst = df.set_index("date").groupby("asin")["five_star"].rolling("7D").sum().reset_index()
    df["burst_flag"] = ((burst["five_star"].values >= 5) & (df["book_count"] >= 10)).astype(int)

    # --- near-duplicate text ---
    X = TfidfVectorizer(stop_words="english", min_df=2).fit_transform(df["reviewText"])
    nn = NearestNeighbors(n_neighbors=2, metric="cosine", algorithm="brute").fit(X)
    dist, idx = nn.kneighbors(X)
    df["nearest_similarity"] = 1 - dist[:, 1]
    df["near_dup"] = (df["nearest_similarity"] > 0.8).astype(int)

    # --- score ---
    df["same_day_flag"] = (df["same_day_reviews"] >= 3).astype(int)
    df["short_generic"] = ((df["word_count"] < 15) & (df["superlatives"] >= 1)).astype(int)
    df["generic_flag"] = ((df["specificity"] < 0.03) & (df["word_count"] >= 15)).astype(int)
    df["no_votes"] = (df["helpful_total"] == 0).astype(int)
    df["suspicion"] = sum(df[c] * w for c, (w, _) in CLUES.items())
    df["verdict"] = pd.cut(df["suspicion"], bins=[-1, 1.0, 2.5, 100],
                           labels=["Likely genuine", "Worth a look", "Suspicious"]).astype(str)
    return df, sentiment_method


# ---------------------------------------------------------------------
# SIDEBAR: DATA SOURCE + FILTERS
# ---------------------------------------------------------------------
st.sidebar.title("🕵️ Case controls")
uploaded = st.sidebar.file_uploader("Upload a different CSV (optional)", type="csv")

if uploaded is not None:
    raw = pd.read_csv(uploaded)
elif CSV_PATH is not None:
    raw = pd.read_csv(CSV_PATH)
else:
    st.error("No CSV file was found next to app.py. Upload your reviews CSV using the sidebar, "
             "or add the CSV to the same folder as app.py in your repository.")
    st.write("Files this app can see in its folder:")
    st.code("\n".join(sorted(os.listdir(APP_DIR))))
    st.stop()

df_all, sentiment_method = prepare(raw)

st.sidebar.header("Filters")
ratings = st.sidebar.multiselect("Star rating", [1, 2, 3, 4, 5], default=[1, 2, 3, 4, 5])
ymin, ymax = int(df_all["year"].min()), int(df_all["year"].max())
years = st.sidebar.slider("Year range", ymin, ymax, (ymin, ymax))
verdicts = st.sidebar.multiselect("Verdict", ["Suspicious", "Worth a look", "Likely genuine"],
                                  default=["Suspicious", "Worth a look", "Likely genuine"])
min_words = st.sidebar.slider("Minimum review length (words)", 0, 200, 0)

df = df_all[
    df_all["rating"].isin(ratings)
    & df_all["year"].between(*years)
    & df_all["verdict"].isin(verdicts)
    & (df_all["word_count"] >= min_words)
]

st.sidebar.caption(f"Sentiment method: {sentiment_method}")
st.sidebar.caption("Reviewer and book clues are always computed on the full dataset, "
                   "filters only change what you see.")

# ---------------------------------------------------------------------
# HEADER + KPIs
# ---------------------------------------------------------------------
st.title("🕵️ Kindle Review Detective")
st.caption("Hunting for suspicious reviews. The dataset has no fake/real labels, "
           "so results mean *suspicious*, not *proven fake*.")

if df.empty:
    st.warning("No reviews match these filters. Loosen the filters in the sidebar.")
    st.stop()

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Reviews", f"{len(df):,}")
c2.metric("Reviewers", f"{df['reviewerID'].nunique():,}")
c3.metric("Books", f"{df['asin'].nunique():,}")
c4.metric("Avg rating", f"{df['rating'].mean():.2f}")
c5.metric("Avg length (words)", f"{df['word_count'].mean():.0f}")
c6.metric("Suspicious", f"{(df['verdict'] == 'Suspicious').mean():.1%}")

tab_over, tab_rev, tab_book, tab_text, tab_sus, tab_data = st.tabs(
    ["📊 Overview", "👤 Reviewers", "📚 Books", "💬 Text", "🚨 Suspects", "📋 Data"])

# ---------------------------------------------------------------------
# TAB 1: OVERVIEW
# ---------------------------------------------------------------------
with tab_over:
    a, b = st.columns(2)
    rc = df["rating"].value_counts().sort_index().reset_index()
    rc.columns = ["rating", "reviews"]
    a.plotly_chart(px.bar(rc, x="rating", y="reviews", title="Reviews per star rating",
                          color_discrete_sequence=["#2980b9"]))
    yc = df["year"].value_counts().sort_index().reset_index()
    yc.columns = ["year", "reviews"]
    b.plotly_chart(px.bar(yc, x="year", y="reviews", title="Reviews per year",
                          color_discrete_sequence=["#27ae60"]))

    a, b = st.columns(2)
    box = px.box(df[df["word_count"] <= 500], x="rating", y="word_count",
                 title="Review length by rating (up to 500 words)", points=False,
                 color_discrete_sequence=["#8e44ad"])
    a.plotly_chart(box)
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    wk = df["weekday"].value_counts().reindex(order).fillna(0).reset_index()
    wk.columns = ["weekday", "reviews"]
    b.plotly_chart(px.bar(wk, x="weekday", y="reviews", title="Reviews by weekday",
                          color_discrete_sequence=["#e67e22"]))

    st.info("The ratings in this sample were balanced on purpose (1-3 stars: 2,000 each; 4-5 stars: 3,000 each), "
            "so 'too many 5-star reviews' can't be used as a fake-review clue here.")

# ---------------------------------------------------------------------
# TAB 2: REVIEWERS
# ---------------------------------------------------------------------
with tab_rev:
    per_rev = df["reviewerID"].value_counts()
    a, b = st.columns(2)
    hist = (per_rev.clip(upper=15).value_counts().sort_index()
            .rename_axis("reviews_by_one_reviewer").reset_index(name="reviewers"))
    a.plotly_chart(px.bar(hist, x="reviews_by_one_reviewer", y="reviewers",
                          title="How many reviews each reviewer wrote (15 = 15+)",
                          color_discrete_sequence=["#e67e22"]))
    b.metric("Reviewers who wrote only 1 review", f"{(per_rev == 1).mean():.0%}")
    b.metric("Reviewers with 5+ reviews", f"{(per_rev >= 5).sum():,}")
    b.metric("Reviewers with 10+ reviews", f"{(per_rev >= 10).sum():,}")

    st.subheader("Most active reviewers")
    top = (df.groupby("reviewerID")
             .agg(name=("reviewerName", "first"), reviews=("rating", "count"),
                  avg_rating=("rating", "mean"), rating_std=("rating", "std"),
                  avg_suspicion=("suspicion", "mean"))
             .sort_values("reviews", ascending=False).head(15).round(2))
    st.dataframe(top)
    st.caption("A reviewer with many reviews, an average near 1 or 5 and a rating_std near 0 is worth a closer look.")

    st.subheader("Biggest same-day posting sprees")
    sd = (df.groupby(["reviewerID", "reviewTime"])
            .agg(name=("reviewerName", "first"), reviews_that_day=("rating", "count"),
                 avg_rating=("rating", "mean"))
            .reset_index().sort_values("reviews_that_day", ascending=False).head(10).round(2))
    st.dataframe(sd, hide_index=True)

# ---------------------------------------------------------------------
# TAB 3: BOOKS
# ---------------------------------------------------------------------
with tab_book:
    per_book = df["asin"].value_counts()
    a, b = st.columns(2)
    hist = (per_book.clip(upper=20).value_counts().sort_index()
            .rename_axis("reviews_per_book").reset_index(name="books"))
    a.plotly_chart(px.bar(hist, x="reviews_per_book", y="books",
                          title="Reviews per book (20 = 20+)",
                          color_discrete_sequence=["#16a085"]))
    b.metric("Books with 5+ reviews", f"{(per_book >= 5).sum():,}")
    b.metric("Books with 10+ reviews", f"{(per_book >= 10).sum():,}")
    b.metric("Reviews inside 5-star bursts", f"{int(df['burst_flag'].sum()):,}")

    st.subheader("Books with the highest average suspicion (10+ reviews)")
    bk = (df.groupby("asin")
            .agg(reviews=("rating", "count"), avg_rating=("rating", "mean"),
                 avg_suspicion=("suspicion", "mean"), burst_reviews=("burst_flag", "sum"))
            .query("reviews >= 10").sort_values("avg_suspicion", ascending=False).head(15).round(2))
    if bk.empty:
        st.write("No books with 10+ reviews under the current filters.")
    else:
        st.dataframe(bk)

# ---------------------------------------------------------------------
# TAB 4: TEXT
# ---------------------------------------------------------------------
with tab_text:
    def top_words(series, n=15):
        c = Counter()
        for t in series:
            c.update(t.split())
        return pd.DataFrame(c.most_common(n), columns=["word", "count"])

    a, b = st.columns(2)
    pos = top_words(df[df["rating"] >= 4]["clean_text"])
    neg = top_words(df[df["rating"] <= 2]["clean_text"])
    if not pos.empty:
        a.plotly_chart(px.bar(pos[::-1], x="count", y="word", orientation="h",
                              title="Top words: 4-5 star reviews",
                              color_discrete_sequence=["#27ae60"]))
    if not neg.empty:
        b.plotly_chart(px.bar(neg[::-1], x="count", y="word", orientation="h",
                              title="Top words: 1-2 star reviews",
                              color_discrete_sequence=["#c0392b"]))

    a, b = st.columns(2)
    ex = df.groupby("rating")["exclaim"].mean().reset_index()
    a.plotly_chart(px.bar(ex, x="rating", y="exclaim", title="Average '!' per review",
                          color_discrete_sequence=["#f39c12"]))
    sp = df.groupby("rating")["specificity"].mean().reset_index()
    b.plotly_chart(px.bar(sp, x="rating", y="specificity",
                          title="Specificity (share of names/places) by rating",
                          color_discrete_sequence=["#34495e"]))

# ---------------------------------------------------------------------
# TAB 5: SUSPECTS
# ---------------------------------------------------------------------
with tab_sus:
    a, b = st.columns(2)
    fired = pd.DataFrame({"clue": list(CLUES), "reviews": [int(df[c].sum()) for c in CLUES]})
    a.plotly_chart(px.bar(fired.sort_values("reviews"), x="reviews", y="clue", orientation="h",
                          title="How often each clue fired",
                          color_discrete_sequence=["#2980b9"]))
    vc = df["verdict"].value_counts().reset_index()
    vc.columns = ["verdict", "reviews"]
    b.plotly_chart(px.pie(vc, names="verdict", values="reviews", hole=0.5, title="Verdicts",
                          color="verdict",
                          color_discrete_map={"Likely genuine": "#27ae60", "Worth a look": "#f39c12",
                                              "Suspicious": "#c0392b"}))

    with st.expander("What does each clue mean?"):
        for c, (w, meaning) in CLUES.items():
            st.write(f"**{c}** (weight {w}): {meaning}")

    st.subheader("Most suspicious reviews")
    n_show = st.slider("How many to show", 5, 100, 25)
    sus = df.sort_values("suspicion", ascending=False).head(n_show).copy()
    sus["clues_fired"] = sus.apply(lambda r: ", ".join(c for c in CLUES if r[c] == 1), axis=1)
    sus["text_preview"] = sus["reviewText"].str[:140] + "..."
    st.dataframe(sus[["suspicion", "rating", "reviewerName", "clues_fired", "text_preview"]],
                 hide_index=True)

    st.subheader("Inspect one review")
    pick = st.selectbox("Choose a suspect (by rank)", range(1, len(sus) + 1))
    r = sus.iloc[pick - 1]
    st.write(f"**Reviewer:** {r['reviewerName']}  |  **Rating:** {r['rating']}  |  "
             f"**Suspicion score:** {r['suspicion']}  |  **Date:** {r['date'].date()}")
    st.write(f"**Clues fired:** {r['clues_fired'] or 'none'}")
    st.write(f"**Title:** {r['summary']}")
    st.write(r["reviewText"])
    st.caption("Remember: read the review yourself. A high score means 'worth investigating', not 'fake'.")

# ---------------------------------------------------------------------
# TAB 6: DATA
# ---------------------------------------------------------------------
with tab_data:
    st.write(f"{len(df):,} reviews match the current filters.")
    show_cols = ["asin", "reviewerID", "reviewerName", "rating", "date", "summary", "reviewText",
                 "word_count", "suspicion", "verdict"] + list(CLUES)
    st.dataframe(df[show_cols], hide_index=True)
    st.download_button("⬇️ Download filtered data (CSV)",
                       df[show_cols].to_csv(index=False).encode("utf-8"),
                       "filtered_reviews.csv", "text/csv")
