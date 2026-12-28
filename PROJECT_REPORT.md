# Project Report: MCU Compass – Marvel Movie & Series Recommendation & Watchlist System

## 1. Introduction
**MCU Compass** is a Python- and Machine-Learning-based interactive application built entirely in **Google Colab**. Because the Marvel Cinematic Universe (MCU) spans 53 interconnected live-action titles released from **May 2008 to December 2026**, viewers often struggle to track recurring actors/characters, find similar titles, or decide what to watch before a major crossover film such as *Avengers: Infinity War*, *Avengers: Endgame*, or *Avengers: Doomsday*.

## 2. Objectives
- Recommend similar MCU movies and series using content-based Machine Learning (**TF-IDF + Cosine Similarity**).
- Enable actor lookups, actor collaboration discovery, and character/alias lookups while properly modeling recasts and multi-role actors.
- Generate personalized watchlists (`Essential`, `Recommended`, `Complete`) from curated storyline links while excluding watched titles and handling **standalone entry points** cleanly.
- Visualize MCU trends with Matplotlib and Seaborn and provide a clean `ipywidgets` interface inside Google Colab.

## 3. Dataset Summary
| File | Rows | Key Details |
|---|---|---|
| `data/movies.csv` | 53 | 39 theatrical movies + 14 live-action Disney+ series (Phases 1–6, through Dec 2026) |
| `data/actors.csv` | 452 | 198 unique actors mapped to titles by `movie_id` |
| `data/characters.csv` | 452 | 194 unique characters kept separate from actors |
| `data/movie_connections.csv` | 107 | Manually curated `Essential`, `Recommended`, and `Optional` storyline links |

*Excluded / Upcoming:* Unreleased films (e.g., *Avengers: Secret Wars*, scheduled Dec 2027), animated series, and Special Presentations are excluded so no unverified data is fabricated.

## 4. Technologies Used
- **Python, NumPy, Pandas:** Data cleaning, validation, filtering, merging, and aggregation.
- **Matplotlib & Seaborn:** EDA dashboards and focused similarity heatmaps.
- **Scikit-learn (`TfidfVectorizer`, `cosine_similarity`):** Content-based recommendation engine.
- **ipywidgets:** Tabbed interactive controls directly inside Google Colab (no Streamlit/Flask/web frontend).

## 5. Methodology
1. **Relational Normalization:** Separate `movies.csv`, `actors.csv`, `characters.csv`, and `movie_connections.csv` linked via `movie_id` and `actor_id` preserve casting accuracy (e.g., **Bruce Banner**, **James Rhodes**, **Howard Stark**, and **Thaddeus Ross** recasts; **Robert Downey Jr.** playing both *Tony Stark* and *Victor Von Doom*).
2. **Content-Based Recommendation:** Combines genres, normalized actor tokens, character/alias tokens, keywords, and synopses into a TF-IDF matrix and ranks titles by cosine similarity, explaining shared metadata terms for each match.
3. **Curated Watchlist & Standalone Detection:** Uses manually verified storyline links sorted chronologically within `Essential`, `Recommended`, and `Optional` tiers. Titles with zero `Essential`/`Recommended` prerequisites (e.g., *Guardians of the Galaxy*, *Doctor Strange*, *Shang-Chi*, *Moon Knight*) are flagged as **Standalone Entry Points** and also display **Where This Leads Next** forward links.
4. **Safe Reference Discovery:** Links open TMDB search pages for trailers, runtimes, and legal streaming availability notes—MCU Compass does **not** host or stream any copyrighted content.

## 6. Key Results & Verification
- Verified referential integrity and zero duplicate keys across all 4 CSV files.
- Verified Python AST syntax across all 13 notebook code cells.
- Verified core scenarios: metadata recommendations (e.g., *Iron Man* → *Iron Man 2*), dual-role lookup (*Robert Downey Jr.*), recast lookup (*Thaddeus Ross*), actor collaborations, standalone entry-point detection (*Guardians of the Galaxy*), and watched-title exclusion for *Avengers: Doomsday*.

## 7. Limitations & Future Scope
- Focuses on main/supporting/key cameo credits rather than every minor role.
- Metadata similarity does not guarantee personal taste or automatically infer plot continuity.
- Future updates can incorporate *Avengers: Secret Wars*, animated series, Special Presentations, and graph-based (`NetworkX`) timeline visualization.

## 8. Conclusion
MCU Compass demonstrates a practical, well-structured end-to-end Data Science & ML workflow inside Google Colab, delivering reliable actor/character intelligence, explainable movie recommendations, and personalized MCU watchlists ready for internship submission.
