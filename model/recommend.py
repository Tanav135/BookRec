import pandas as pd
import numpy as np
import ast

print("🔄 Loading data...")

# =========================
# LOAD DATA
# =========================

user_factors = pd.read_csv("../model/user_factors.csv")
item_factors = pd.read_csv("../model/item_factors.csv")
books = pd.read_csv("../data/books_clean.csv")
ratings = pd.read_csv("../data/ratings_clean.csv")

# Fix types
user_factors["id"] = user_factors["id"].astype(int)
item_factors["id"] = item_factors["id"].astype(int)
books["book_id"] = books["book_id"].astype(int)
ratings["book_id"] = ratings["book_id"].astype(int)

print("✅ Data loaded successfully")


# =========================
# CLEAN GENRES
# =========================

def clean_genres(x):
    if pd.isna(x) or x == "":
        return []
    try:
        return ast.literal_eval(x)
    except:
        return []

books["genres"] = books["genres"].apply(clean_genres)

print("✅ Genres cleaned")


# =========================
# PREPARE FEATURES
# =========================

user_factors["features"] = user_factors["features"].apply(ast.literal_eval)
item_factors["features"] = item_factors["features"].apply(ast.literal_eval)

print("✅ Feature vectors ready")


# =========================
# STEP 1: SELECT 20 BOOKS
# =========================

print("\n🎯 Selecting 20 diverse books...")

# Add variance score
item_factors["variance"] = item_factors["features"].apply(np.var)

# Add popularity (from ratings)
popularity = ratings.groupby("book_id")["rating"].count().reset_index()
popularity.columns = ["book_id", "count"]

# Merge
items = item_factors.merge(popularity, left_on="id", right_on="book_id", how="left")
items["count"] = items["count"].fillna(0)

# Combine score (variance + popularity)
items["diversity_score"] = items["variance"] + 0.01 * items["count"]

top_books = items.sort_values(by="diversity_score", ascending=False).head(20)

# Attach book info
top_books = top_books.merge(books, left_on="id", right_on="book_id", how="left")

print("\n📚 Select 3 books you like:\n")

for i, row in enumerate(top_books.itertuples(), 1):
    print(f"{i}. {row.title}")

# =========================
# STEP 2: USER SELECT BOOKS
# =========================

choices = input("\nEnter 3 numbers (comma separated): ")
choices = [int(x.strip()) for x in choices.split(",")]

selected_books = top_books.iloc[[i-1 for i in choices]]

print("\n✅ You selected:")
for row in selected_books.itertuples():
    print("-", row.title)


# =========================
# STEP 3: GENRE SELECTION
# =========================

# Extract all available genres
all_genres = set()
for g_list in books["genres"]:
    all_genres.update(g_list)

all_genres = list(all_genres)

if len(all_genres) == 0:
    print("\n⚠ No genre data available — skipping genre preference")
    selected_genres = []
else:
    print("\n🎭 Available genres:\n")
    for i, g in enumerate(all_genres, 1):
        print(f"{i}. {g}")

    genre_choices = input("\nEnter top 3 genres: ")
    genre_choices = [int(x.strip()) for x in genre_choices.split(",")]

    selected_genres = [all_genres[i-1] for i in genre_choices]

print("\n✅ Selected genres:", selected_genres)


# =========================
# STEP 4: CREATE TEMP USER
# =========================

print("\n🧠 Creating temporary user profile...")

# Book preference vector
book_vectors = np.array(selected_books["features"].tolist())
book_vector = np.mean(book_vectors, axis=0)

# Genre preference vector
genre_vector = np.zeros_like(book_vector)

if len(selected_genres) > 0:
    genre_books = books[books["genres"].apply(lambda g: any(x in g for x in selected_genres))]
    genre_items = item_factors[item_factors["id"].isin(genre_books["book_id"])]

    if len(genre_items) > 0:
        genre_vectors = np.array(genre_items["features"].tolist())
        genre_vector = np.mean(genre_vectors, axis=0)

# =========================
# STEP 5: WEIGHTED USER VECTOR
# =========================

final_user_vector = 0.8 * book_vector + 0.2 * genre_vector

print("✅ Temporary user vector created")


# =========================
# STEP 6: PREDICT SCORES
# =========================

print("\n📊 Generating recommendations...")

item_matrix = np.array(item_factors["features"].tolist())
scores = item_matrix.dot(final_user_vector)

item_factors["score"] = scores

# Remove already selected
selected_ids = selected_books["id"].tolist()
recommendations = item_factors[~item_factors["id"].isin(selected_ids)]

top_recommendations = recommendations.sort_values(by="score", ascending=False).head(10)

# Attach book details
top_recommendations = top_recommendations.merge(
    books, left_on="id", right_on="book_id", how="left"
)

# =========================
# STEP 7: OUTPUT
# =========================

print("\n🔥 TOP 10 RECOMMENDATIONS:\n")

for row in top_recommendations.itertuples():
    print(f"{row.title}")

print("\n✅ Done!")