import streamlit as st
import pandas as pd
import numpy as np
import ast

st.set_page_config(page_title="BookFlix", layout="wide")

# =========================
# LOAD DATA (CACHE)
# =========================

@st.cache_data
def load_data():
    # Note: Ensure these paths are correct relative to where you run the script
    user_factors = pd.read_csv("../model/user_factors.csv")
    item_factors = pd.read_csv("../model/item_factors.csv")
    books = pd.read_csv("../data/books_clean.csv")
    ratings = pd.read_csv("../data/ratings_clean.csv")

    user_factors["id"] = user_factors["id"].astype(int)
    item_factors["id"] = item_factors["id"].astype(int)
    books["book_id"] = books["book_id"].astype(int)

    user_factors["features"] = user_factors["features"].apply(ast.literal_eval)
    item_factors["features"] = item_factors["features"].apply(ast.literal_eval)

    def clean_genres(x):
        if pd.isna(x) or x == "":
            return []
        try:
            return ast.literal_eval(x)
        except:
            return []

    books["genres"] = books["genres"].apply(clean_genres)
    return user_factors, item_factors, books, ratings

user_factors, item_factors, books, ratings = load_data()

# =========================
# UI STYLING
# =========================

st.markdown("""
<style>
.big-title { font-size: 40px; font-weight: bold; margin-bottom: 20px; }
.book-card {
    padding: 15px;
    border-radius: 10px;
    background-color: #1e1e1e;
    color: white;
    text-align: center;
    height: 100px;
    display: flex;
    align-items: center;
    justify-content: center;
    border: 1px solid #333;
}
</style>
""", unsafe_allow_html=True)

# =========================
# SESSION STATE
# =========================

if "page" not in st.session_state:
    st.session_state.page = "onboarding"
if "selected_books" not in st.session_state:
    st.session_state.selected_books = []
if "selected_genres" not in st.session_state:
    st.session_state.selected_genres = []

# =========================
# HELPER FUNCTIONS
# =========================

def get_diverse_books():
    item_factors["variance"] = item_factors["features"].apply(np.var)
    popularity = ratings.groupby("book_id")["rating"].count().reset_index()
    popularity.columns = ["book_id", "count"]
    
    items = item_factors.merge(popularity, left_on="id", right_on="book_id", how="left")
    items["count"] = items["count"].fillna(0)
    items["score"] = items["variance"] + 0.01 * items["count"]
    
    top_books = items.sort_values(by="score", ascending=False).head(20)
    return top_books.merge(books, left_on="id", right_on="book_id", how="left")

def generate_recommendations():
    # Calculate book preference vector
    selected_books_df = item_factors[item_factors["id"].isin(st.session_state.selected_books)]
    book_vectors = np.array(selected_books_df["features"].tolist())
    book_vector = np.mean(book_vectors, axis=0)

    # Calculate genre preference vector
    genre_vector = np.zeros_like(book_vector)
    if st.session_state.selected_genres:
        genre_books = books[books["genres"].apply(lambda g: any(x in g for x in st.session_state.selected_genres))]
        genre_items = item_factors[item_factors["id"].isin(genre_books["book_id"])]
        if len(genre_items) > 0:
            genre_vectors = np.array(genre_items["features"].tolist())
            genre_vector = np.mean(genre_vectors, axis=0)

    # Weighted Average
    final_user_vector = 0.8 * book_vector + 0.2 * genre_vector

    # Score all items
    item_matrix = np.array(item_factors["features"].tolist())
    scores = item_matrix.dot(final_user_vector)
    item_factors["score"] = scores

    # Filter out already selected and return top 20
    recs = item_factors[~item_factors["id"].isin(st.session_state.selected_books)]
    recs = recs.sort_values(by="score", ascending=False).head(20)
    return recs.merge(books, left_on="id", right_on="book_id", how="left")

# =========================
# PAGE 1: ONBOARDING
# =========================

if st.session_state.page == "onboarding":
    st.markdown('<div class="big-title">🎬 BookFlix</div>', unsafe_allow_html=True)
    
    st.subheader("1. Select 3 books you enjoyed")
    top_books = get_diverse_books()
    
    # Use columns for book selection
    selected_ids = []
    cols = st.columns(5)
    for i, row in enumerate(top_books.itertuples()):
        with cols[i % 5]:
            if st.checkbox(row.title, key=f"book_{row.id}"):
                selected_ids.append(row.id)

    st.divider()

    st.subheader("2. Select your favorite genres")
    all_genres = sorted(list(set([g for sub in books["genres"] for g in sub])))
    genres_selected = st.multiselect("Pick up to 3 genres", all_genres)

    # Submission Logic
    if st.button("🎯 Get Recommendations", type="primary"):
        if len(selected_ids) != 3:
            st.error(f"Please select exactly 3 books (You have {len(selected_ids)})")
        elif not (1 <= len(genres_selected) <= 3):
            st.error("Please select between 1 and 3 genres")
        else:
            st.session_state.selected_books = selected_ids
            st.session_state.selected_genres = genres_selected
            st.session_state.page = "recommend"
            st.rerun()

# =========================
# PAGE 2: RECOMMENDATIONS
# =========================

elif st.session_state.page == "recommend":
    st.markdown('<div class="big-title">🔥 Your Recommendations</div>', unsafe_allow_html=True)
    
    if st.button("⬅ Back to Selection"):
        st.session_state.page = "onboarding"
        st.rerun()

    recs = generate_recommendations()

    st.subheader("Top Picks For You")
    cols = st.columns(5)
    for i, row in enumerate(recs.itertuples()):
        with cols[i % 5]:
            st.markdown(f'<div class="book-card"><b>{row.title}</b></div>', unsafe_allow_html=True)

    st.divider()
    st.subheader("Because You Liked")
    liked_books = books[books["book_id"].isin(st.session_state.selected_books)]
    for row in liked_books.itertuples():
        st.write(f"✅ {row.title}")