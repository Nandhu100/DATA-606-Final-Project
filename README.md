# 🎬 CineMatch: Optimizing Movie Recommendation Systems

**The Impact of Feature Combinations on Recommendation Performance**

> DATA 606: Capstone in Data Science — University of Maryland Baltimore County
>
> Nandhu Unnikrishnan · Hari Krishnan Sudheendran · Nanda Shiny Binu

---

## Overview

CineMatch is a content-based movie recommendation system that investigates which combination of movie features (genre, cast, director, title, release year) most improves recommendation accuracy. Through four iterations of a TF-IDF + cosine similarity pipeline, the project demonstrates that **genre is the dominant feature** for recommendation relevance, and that thoughtful feature engineering has a greater impact on quality than model complexity.

The final model (Updated Model 4) uses **Genre (x3 weight) + Top-3 Actors (x1) + Directors (x2 weight)** and achieves:
- **0.382** average similarity score (+64% improvement over original Model 4)
- **90.45%** genre precision (9 out of 10 recommendations match genre)
- **17,699** TF-IDF features (56% fewer than original, less noise)

The system is deployed as a **browser-based interactive UI** where the model runs live in JavaScript with real movie posters from TMDB.

---

## Live Demo

### Running the CineMatch UI (No Installation Required)

1. Download both `cinematch_final_2.html` and `movies.csv` from this repository
2. Open `cinematch_final_2.html` in any modern browser (Chrome, Firefox, Safari, Edge)
3. Click **"Choose movies.csv"** and select the `movies.csv` file from your computer
4. Wait ~5-10 seconds for the model to build (the TF-IDF vectors are computed live)
5. Browse Top Rated / Most Popular rows, or search for any movie in the search bar
6. Click any movie to see its top 10 recommendations with similarity percentage badges

No server, no Python, no terminal, no installation required. Everything runs in the browser. Internet is needed for movie poster images (TMDB API); the app works offline with gradient placeholders.

### Screenshots

**Step 1: Loading Page — Load your dataset**

![Loading Page](screenshots/Loading%20Page.png)

**Step 2: Home Page — Browse, search, and filter 12,000+ movies with real TMDB posters**

![Home Page](screenshots/Home%20Page.png)

---

## Repository Structure

```
├── README.md
├── movies.csv                                      # IMDb dataset (340,295 movies, 7 features)
│
├── app/
│   └── cinematch_final_2.html                      # Interactive UI (single HTML file, runs model live in browser)
│
├── models/
│   ├── Model 1 - (Title + Genre + Cast + Director + Year).ipynb    # 340K, unfiltered
│   ├── Model 2 - (Genre + Cast + Director).ipynb                   # 340K, unfiltered
│   ├── Model 3 - (Filtered + Genre Weighted).ipynb                 # 12K, filtered, genre x2
│   ├── Model 4 (Genre-Weighted, No Director).ipynb                 # 12K, genre x3, no director
│   └── run_model.py                                # Updated Model 4: Genre (x3) + Top-3 Actors + Directors (x2)
│
├── figures/
│   ├── Figure_1_Rating_Distribution.png
│   ├── Figure_2_Top_Genres.png
│   ├── Figure_3_Avg_Rating_by_Genre.png
│   ├── Figure_4_Rating_Over_Time.png
│   ├── Figure_5_Feature_Weights.png
│   ├── Figure_6_Model_Comparison.png
│   ├── Figure_7_Model_Evolution.png
│   └── Figure_7_Precision_Progression.png
│
├── screenshots/
│   ├── Loading Page.png                            # Loading page — CSV file picker
│   └── Home Page.png                               # Home page — movie rows, posters, filters
│
└── reports/
    ├── Project Proposal.pdf
    ├── Progress Report 1.pdf
    ├── Progress Report 1 Presentation.pdf
    ├── Progress Report 2.pdf
    ├── Progress Report 2 Presentation.pdf
    ├── 606 Final Report.docx
    └── 606 Final Presentation.pdf
```

> **Note:** Notebook filenames in `models/` use spaces and parentheses as shown above. Quote the filename when running from a terminal, e.g. `jupyter notebook "Model 1 - (Title + Genre + Cast + Director + Year).ipynb"`.

---

## Research Question

> Which combination of movie features (genre, cast, director, title, release year) most improves recommendation accuracy, and how can optimizing these feature combinations enhance user engagement, watch time, and subscription retention for streaming platforms?

---

## Dataset

- **Source:** [IMDb Datasets](https://datasets.imdbws.com/)
- **Size:** 340,295 movies → filtered to 12,195 (10,000+ votes)
- **Features:** title, year, genres, rating, votes, actors, directors
- **Coverage:** 1894–2025, all major genres

The 10,000-vote threshold filters out obscure, low-quality titles to ensure recommendations are well-known films that users would recognize.

---

## Methodology

### TF-IDF + Cosine Similarity Pipeline

1. **Build a text profile** — Combine genre, cast, and director into one string per movie. Weight features by repeating them (genre x3, directors x2).
2. **Score word importance** — TF-IDF assigns high weights to rare/distinctive words and low weights to common words.
3. **Compare movies** — Cosine similarity measures the angle between two movie vectors: `cos(θ) = (A·B) / (||A|| × ||B||)`. Range: 0 (different) to 1 (identical).
4. **Rank and return** — Sort by similarity, exclude the input movie, return the top 10.

### Feature Weighting Example

```
Without weighting:
"action crime drama christian bale heath ledger"

With genre x3 + directors x2:
"action crime drama action crime drama action crime drama christian bale heath ledger christopher nolan christopher nolan"
```

---

## Model Iterations & Results

| Model | Features | Dataset | Avg Similarity | Genre Precision |
|-------|----------|---------|---------------|----------------|
| Model 1 | Title + Genre + Cast + Director + Year | 340,295 | 0.474 | 59.1% |
| Model 2 | Genre + Cast + Director | 340,295 | 0.367 | 47.8% |
| Model 3 | Genre (x2) + Cast + Director, filtered | 12,301 | 0.183 | 89.85% |
| Model 4 | Genre (x3) + Cast, filtered | 12,301 | 0.232 | 97.65% |
| **Updated Model 4 ✓** | **Genre (x3) + Top-3 Actors + Directors (x2)** | **12,195** | **0.382** | **90.45%** |

### Key Decisions at Each Step

- **Model 1 → 2:** Removed title and year (title words created fake matches)
- **Model 2 → 3:** Filtered to 10K+ votes, added genre x2 weighting (precision: 47% → 89%)
- **Model 3 → 4:** Increased genre to x3, removed director (precision: 89% → 97%)
- **Model 4 → Updated:** Limited actors to top 3, added directors back at x2 (similarity: +64%)

---

## Evaluation Metrics

Both metrics computed on the same 200 randomly sampled movies (`random_state=42`) across all models for fair comparison.

**Average Similarity Score** — Mean cosine similarity of top-10 recommendations, averaged across 200 test movies. Measures model confidence.

**Genre Precision** — Proportion of recommendations sharing at least one genre with the input movie. Measures relevance to users.

---

## Running the Model (Python)

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Step-by-Step Setup

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/cinematch.git
cd cinematch

# 2. Install dependencies
pip install pandas numpy scikit-learn

# 3. Make sure movies.csv is in the same directory as run_model.py
# (it should be if you cloned the repo)

# 4. Run the model
python models/run_model.py
```

### What Happens When You Run It

The script executes the full pipeline step by step with printed output at each stage:

1. **Loads** 340,295 movies from movies.csv
2. **Cleans** text fields (actors, directors, genres)
3. **Filters** to 12,195 movies with 10,000+ votes
4. **Builds** combined features with genre x3 + top-3 actors + directors x2
5. **Runs TF-IDF** vectorization (17,699 features)
6. **Shows recommendations** for 5 demo movies (The Dark Knight, Inception, etc.)
7. **Evaluates** on 200 sample movies — prints similarity score and genre precision
8. **Enters interactive mode** — type any movie title to get live recommendations

### Example Output

```
Recommendations for: 'The Dark Knight'
   1. Batman Begins                          79.0%  ★8.2  (Action,Crime,Drama)
   2. The Dark Knight Rises                  76.3%  ★8.4  (Action,Crime,Drama)
   3. The Prestige                           48.2%  ★8.5  (Drama,Mystery,Sci-Fi)
   4. Inception                              45.1%  ★8.8  (Action,Adventure,Sci-Fi)
   ...

RESULTS:
  Average Similarity Score: 0.3815
  Genre Precision:          0.9045 (90.45%)

Interactive mode — type a movie title to get recommendations.
Type 'quit' to exit.

  Enter movie title: Toy Story

  Top 10 recommendations for 'Toy Story':
   1. Toy Story 2                            82.3%  ★7.9  (Animation,Adventure,Comedy)
   ...
```

---

## CineMatch UI

The interactive web application is a single HTML file (`cinematch_final_2.html`) that runs the Updated Model 4 live in the browser.

### Features

- **Live model execution** — TF-IDF + cosine similarity computed in real-time using JavaScript when a movie is clicked
- **TMDB poster integration** — Real movie posters fetched from The Movie Database API with caching and gradient fallbacks
- **Search** — Real-time autocomplete across 12,000+ movies
- **Filters** — Genre, year range, minimum rating, actor, director
- **Similarity badges** — Red percentage badges on each recommendation card
- **My List** — Bookmark movies with session persistence

### How to Use

1. Open `cinematch_final_2.html` in any modern browser
2. Click the file upload area and select `movies.csv`
3. Wait for the model to build (~5-10 seconds)
4. Search for any movie or browse the curated rows
5. Click a movie to see its top 10 recommendations with similarity scores

Internet is required for TMDB poster images. The app works without internet using colored gradient placeholders.

---

## Key Findings

1. **Genre is the dominant feature** — Weighting genre 3x drove precision from 59% to 97%. No other feature had comparable impact.

2. **High similarity ≠ good recommendations** — Model 1 had the highest similarity (0.474) but the worst precision (59%). Genre precision is the more reliable metric.

3. **Data quality > model complexity** — Filtering to 10K+ votes had a bigger impact than any algorithmic change.

4. **Removed features can be reintroduced** — Directors were removed for precision, then added back with controlled 2x weight, recovering the signal without overwhelming genre.

---

## Technologies

- **Python 3.11** — pandas, NumPy, scikit-learn (TfidfVectorizer, linear_kernel), matplotlib
- **JavaScript** — Vanilla JS TF-IDF implementation, cosine similarity, DOM rendering
- **HTML/CSS** — Single-file application, CSS Grid, Flexbox, CSS variables
- **TMDB API** — Movie poster images
- **IMDb** — Source dataset

---

## References

- IMDb Datasets. https://datasets.imdbws.com/
- Elsonbaty, A., et al. (2026). An Accurate Similarity-Based Model for Movie Rating Prediction and Recommendation Using an Uncertainty Score. *Egyptian Informatics Journal*.
- Khasawneh, A., et al. (2024). Movie Recommendation System: A Comparison of Content-Based and Collaborative Filtering. *Procedia Computer Science*.
- El-Dosuky, M., et al. (2026). Movie Recommendation System with Sentiment Analysis Using Deep Learning Algorithms. *Egyptian Informatics Journal*.

---

## Team

| Name | Role |
|------|------|
| Nandhu Unnikrishnan | Model development, UI development, feature engineering |
| Hari Krishnan Sudheendran | Data preprocessing, EDA, evaluation metrics |
| Nanda Shiny Binu | Literature review, report writing, testing |

---

## License

This project was developed as part of the DATA 606 Capstone course at UMBC. The dataset is sourced from IMDb and is subject to their terms of use.
