"""
==========================================================================
CineMatch — Model 4 (Updated): Genre (x3) + Top-3 Actors + Directors (x2)
==========================================================================
Changes from original Model 4:
  - Actors limited to top 3 billed (was all ~10)
  - Directors added back with x2 weight (was removed)

Results:
  - Avg Similarity: 0.232 → 0.382 (+64%)
  - Genre Precision: 97.65% → 90.45% (still 9/10 match genre)
  - TF-IDF Features: 40,692 → 17,699 (56% fewer, less noise)

Run with: python run_model.py
Make sure movies.csv is in the same folder.
==========================================================================
"""

import pandas as pd
import numpy as np
import ast
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

# ============================================================
# STEP 1: Load the dataset
# ============================================================
print("=" * 60)
print("STEP 1: Loading dataset...")
print("=" * 60)

df = pd.read_csv('movies.csv', encoding='latin-1', on_bad_lines='skip')
print(f"  Loaded {df.shape[0]} movies with {df.shape[1]} columns")
print(f"  Columns: {list(df.columns)}")

# ============================================================
# STEP 2: Clean the data
# ============================================================
print("\n" + "=" * 60)
print("STEP 2: Cleaning data...")
print("=" * 60)

df = df[['title', 'year', 'genres', 'rating', 'votes', 'actors', 'directors']].copy()

for col in ['title', 'genres', 'actors', 'directors']:
    df[col] = df[col].fillna('')

df['year'] = pd.to_numeric(df['year'], errors='coerce').fillna(0).astype(int)
df['rating'] = pd.to_numeric(df['rating'], errors='coerce').fillna(0)
df['votes'] = pd.to_numeric(df['votes'], errors='coerce').fillna(0).astype(int)

print(f"  Cleaned. Sample row:")
print(f"    Title:    {df.iloc[0]['title']}")
print(f"    Year:     {df.iloc[0]['year']}")
print(f"    Genres:   {df.iloc[0]['genres']}")
print(f"    Rating:   {df.iloc[0]['rating']}")
print(f"    Votes:    {df.iloc[0]['votes']}")

# ============================================================
# STEP 3: Text processing functions
# ============================================================
def parse_list_column(value, max_items=None):
    if pd.isna(value) or value == '':
        return ''
    try:
        items = ast.literal_eval(value)
    except:
        return str(value).lower().strip()
    if isinstance(items, list):
        if max_items:
            items = items[:max_items]
        cleaned = []
        for item in items:
            item = str(item).lower().strip()
            item = re.sub(r'[^a-z0-9\s]', '', item)
            cleaned.append(item)
        return ' '.join(cleaned)
    return str(items).lower().strip()

def clean_text(text):
    text = str(text).lower()
    text = text.replace(',', ' ')
    text = re.sub(r'[^a-z0-9\s]', '', text)
    return text.strip()

df['genres_clean'] = df['genres'].apply(clean_text)
df['actors_clean'] = df['actors'].apply(lambda x: parse_list_column(x, max_items=3))
df['directors_clean'] = df['directors'].apply(parse_list_column)

print("  Text cleaning complete.")

# ============================================================
# STEP 4: Filter to well-known movies (10,000+ votes)
# ============================================================
print("\n" + "=" * 60)
print("STEP 4: Filtering to movies with 10,000+ votes...")
print("=" * 60)

before = len(df)
df = df[df['votes'] >= 10000].reset_index(drop=True)
after = len(df)
print(f"  Before: {before:,} movies")
print(f"  After:  {after:,} movies")
print(f"  Removed {before - after:,} obscure/low-vote titles")

# ============================================================
# STEP 5: Build combined features (genre x3 + cast)
# ============================================================
print("\n" + "=" * 60)
print("STEP 5: Building combined features (genre x3 + top-3 actors + directors x2)...")
print("=" * 60)

df['combined_features'] = (
    df['genres_clean'] + ' ' +
    df['genres_clean'] + ' ' +
    df['genres_clean'] + ' ' +       # genre repeated 3x for weighting
    df['actors_clean'] + ' ' +       # top 3 billed actors only
    df['directors_clean'] + ' ' +
    df['directors_clean']             # director repeated 2x for weighting
)

print(f"  Example — The Dark Knight:")
print(f"    {df.iloc[1]['combined_features'][:100]}...")

# ============================================================
# STEP 6: TF-IDF Vectorization
# ============================================================
print("\n" + "=" * 60)
print("STEP 6: Running TF-IDF vectorization...")
print("=" * 60)

tfidf = TfidfVectorizer(stop_words='english', max_features=50000)
tfidf_matrix = tfidf.fit_transform(df['combined_features'])

print(f"  TF-IDF matrix shape: {tfidf_matrix.shape}")
print(f"  ({tfidf_matrix.shape[0]} movies × {tfidf_matrix.shape[1]} features)")

# ============================================================
# STEP 7: Recommendation function
# ============================================================
def get_recommendations(movie_title, top_n=10):
    matches = df[df['title'].str.lower() == movie_title.lower()]
    if matches.empty:
        return None
    idx = matches.index[0]

    # Cosine similarity: compare this movie against all others
    sim_scores = linear_kernel(tfidf_matrix[idx:idx+1], tfidf_matrix).flatten()

    # Sort by highest similarity, skip self (index 0), take top N
    top_indices = np.argsort(sim_scores)[::-1][1:top_n+1]

    recommendations = df.iloc[top_indices][['title', 'year', 'genres', 'rating']].copy()
    recommendations['similarity_score'] = sim_scores[top_indices]
    return recommendations.reset_index(drop=True)

# ============================================================
# STEP 8: Run recommendations (DEMO)
# ============================================================
print("\n" + "=" * 60)
print("STEP 7: Running recommendations...")
print("=" * 60)

demo_movies = [
    'The Dark Knight',
    'Inception',
    'The Shawshank Redemption',
    'Toy Story',
    'The Godfather'
]

for title in demo_movies:
    print(f"\n  Recommendations for: '{title}'")
    print(f"  {'-' * 55}")
    recs = get_recommendations(title, top_n=10)
    if recs is not None:
        for i, row in recs.iterrows():
            score_pct = f"{row['similarity_score']*100:.1f}%"
            print(f"    {i+1:2d}. {row['title']:<35s} {score_pct:>6s}  ★{row['rating']}  ({row['genres']})")
    else:
        print(f"    Movie not found in dataset.")

# ============================================================
# STEP 9: Evaluate the model
# ============================================================
print("\n" + "=" * 60)
print("STEP 8: Evaluating model (200 sample movies)...")
print("=" * 60)

sample_movies = df['title'].sample(200, random_state=42).tolist()

# Average Similarity Score
sim_scores_list = []
for movie in sample_movies:
    r = get_recommendations(movie, top_n=10)
    if r is not None:
        sim_scores_list.append(r['similarity_score'].mean())
avg_sim = np.mean(sim_scores_list)

# Genre Precision
precisions = []
for movie in sample_movies:
    input_match = df[df['title'].str.lower() == movie.lower()]
    if input_match.empty:
        continue
    input_genres = set(input_match.iloc[0]['genres'].lower().split(','))
    r = get_recommendations(movie, top_n=10)
    if r is None:
        continue
    hits = 0
    for idx in r.index:
        rec_title = r.loc[idx, 'title']
        rec_match = df[df['title'] == rec_title]
        if rec_match.empty:
            continue
        rec_genres = set(rec_match.iloc[0]['genres'].lower().split(','))
        if input_genres & rec_genres:
            hits += 1
    precisions.append(hits / 10)
genre_prec = np.mean(precisions)

print(f"\n  RESULTS:")
print(f"  Average Similarity Score: {avg_sim:.4f}")
print(f"  Genre Precision:          {genre_prec:.4f} ({genre_prec*100:.2f}%)")

# ============================================================
# STEP 10: Interactive mode
# ============================================================
print("\n" + "=" * 60)
print("STEP 9: Interactive mode")
print("=" * 60)
print("  Type a movie title to get recommendations.")
print("  Type 'quit' to exit.\n")

while True:
    user_input = input("  Enter movie title: ").strip()
    if user_input.lower() in ['quit', 'exit', 'q']:
        print("  Goodbye!")
        break
    if not user_input:
        continue

    recs = get_recommendations(user_input, top_n=10)
    if recs is not None:
        print(f"\n  Top 10 recommendations for '{user_input}':")
        print(f"  {'-' * 55}")
        for i, row in recs.iterrows():
            score_pct = f"{row['similarity_score']*100:.1f}%"
            print(f"    {i+1:2d}. {row['title']:<35s} {score_pct:>6s}  ★{row['rating']}  ({row['genres']})")
        print()
    else:
        # Try partial match
        partial = df[df['title'].str.lower().str.contains(user_input.lower())]
        if not partial.empty:
            print(f"  Exact match not found. Did you mean one of these?")
            for _, row in partial.head(5).iterrows():
                print(f"    - {row['title']} ({row['year']})")
            print()
        else:
            print(f"  Movie '{user_input}' not found in dataset.\n")
