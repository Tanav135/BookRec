import pandas as pd

# Load datasets
books = pd.read_csv("../data/Books.csv", low_memory=False, encoding="latin-1")
ratings = pd.read_csv("../data/Ratings.csv")
genres = pd.read_csv("../data/goodreads_data.csv")

print("Data loaded successfully.")

print("Books shape:", books.shape)
print("Ratings shape:", ratings.shape)
print("Genres shape:", genres.shape)


# =========================
# Books dataset
# =========================

print("Books dataset")

books = books.drop_duplicates()
print("duplicates removed")

books = books.dropna(subset=["Book-Title", "Book-Author"])
print("null values removed")

books["Book-Title"] = books["Book-Title"].str.strip()
books["Book-Author"] = books["Book-Author"].str.strip()

books = books.rename(columns={
    "ISBN": "isbn",
    "Book-Title": "title",
    "Book-Author": "author",
    "Year-Of-Publication": "year",
    "Publisher": "publisher"
})

print("columns renamed")

books = books[["isbn", "title", "author", "year"]]

print("columns reduced")


# =========================
# Ratings dataset
# =========================

print("Ratings dataset")

ratings = ratings.rename(columns={
    "User-ID": "user_id",
    "ISBN": "isbn",
    "Book-Rating": "rating"
})

print("columns renamed")

ratings = ratings[ratings["rating"] != 0]

ratings = ratings.drop_duplicates()

print("duplicates removed")


# =========================
# Genres dataset
# =========================

print("Genres dataset")

genres = genres.drop_duplicates()

# Rename FIRST
genres = genres.rename(columns={
    "Book": "title",
    "Author": "author",
    "Genres": "genres"
})

# Now remove nulls
genres = genres.dropna(subset=["title", "author"])

print("duplicates and empty values removed")

genres["title"] = genres["title"].str.strip()
genres["author"] = genres["author"].str.strip()

print("columns renamed and whitespace stripped")


# =========================
# Merge Books + Genres
# =========================

books = books.merge(
    genres[["title", "genres"]],
    on="title",
    how="left"
)

print("Books and Genres merged")


# =========================
# Create Numeric Book IDs
# =========================

books["book_id"] = range(1, len(books) + 1)

print("Book IDs assigned")


# =========================
# Map ISBN → Book ID
# =========================

isbn_to_id = dict(zip(books["isbn"], books["book_id"]))

ratings["book_id"] = ratings["isbn"].map(isbn_to_id)

ratings = ratings.dropna(subset=["book_id"])

print("Ratings mapped to book IDs")


# =========================
# Keep Final Columns
# =========================

ratings = ratings[["user_id", "book_id", "rating"]]


# =========================
# Save Clean Files
# =========================

books.to_csv("../data/books_clean.csv", index=False)
ratings.to_csv("../data/ratings_clean.csv", index=False)

print("Cleaned data saved to CSV files.")