# MCU Compass — Marvel Movie & Series Recommendation & Watchlist System

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/blackmamba845/mcu-compass/blob/main/MCU_Compass_Full.ipynb)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-TF--IDF%20%2B%20Cosine-F7931E?logo=scikit-learn&logoColor=white)
![Google Colab](https://img.shields.io/badge/Environment-Google%20Colab-F9AB00?logo=googlecolab&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-0d9488)

**MCU Compass** is an interactive Python & Machine Learning project built entirely in **Google Colab** that helps Marvel Cinematic Universe (MCU) fans explore movies and live-action Disney+ series, track actors and characters across Phases 1–6, discover similar titles, and generate personalized watchlists.

Covers **53 canon live-action MCU titles** from ***Iron Man* (May 2008)** through ***Avengers: Doomsday* (December 2026)** and ***VisionQuest* (October–November 2026)**.

---

## Try the Live Demo (No Setup Needed!)

1. Click the **Open in Colab** badge above.
2. Click **`Runtime → Run all`** in Google Colab.
3. The notebook automatically loads all 4 CSV datasets straight from this repository—**zero manual uploads required!**
4. Scroll to **Cell 12** to explore the 3 interactive tabs (**Recommender**, **Actors & Characters**, and **Watchlist**).

---

## Key Features

| Module | What It Does |
|---|---|
| **Smart Movie & Series Recommender** | Content-based ML recommender using **TF-IDF Vectorization + Cosine Similarity** across genres, actors, characters, aliases, keywords, and synopses. Displays similarity scores, progress bars, metadata explanations, and clickable **TMDB Info ↗** links. |
| **Actor & Character Intelligence** | Three Pandas-powered tools (**Actor Appearance Finder**, **Actor Collaboration Finder**, and **Character / Alias Finder**) with `All / Movie / Series` filtering. Keeps actors and characters strictly separate to model recasts and multi-role casting accurately. |
| **Personalized Watchlist Generator** | Uses **107 manually curated storyline connections** to generate chronological **Essential** (`#dc2626` Red), **Recommended** (`#d97706` Amber), and **Optional** (`#475569` Slate Grey) watchlists excluding already-watched titles—plus **`+ Phase 1 / 2 / 3`** quick buttons. |
| **Standalone Entry Point Detection** | Automatically detects **16 standalone entry points** (e.g., *Guardians of the Galaxy*, *Doctor Strange*, *Shang-Chi*, *Moon Knight*, *The Fantastic Four: First Steps*, *Wonder Man*) with a **Standalone** (`#0d9488` Teal/Cyan) badge and shows **"Where This Leads Next"** forward connections. |
| **Exploratory Data Analysis (EDA)** | Matplotlib & Seaborn dashboards covering releases by year/phase (Movies vs Series), top actors & characters, largest casts, collaboration pairs, and a focused similarity heatmap. |
| **Interactive `ipywidgets` UI** | Clean tabbed interface right inside Google Colab (works cleanly in both light and dark mode) with pre-loaded default results and zero separate web frameworks. |

---

## Dataset Overview

All datasets live in [`data/`](data/) and follow a clean relational schema linked by `movie_id`, `actor_id`, and `character_id`:

| File | Rows | Description |
|---|---:|---|
| [`data/movies.csv`](data/movies.csv) | 53 | **39 theatrical movies** + **14 live-action Disney+ series** (Phases 1–6), release dates, directors/creators, genres, overviews, keywords, and TMDB search links. |
| [`data/actors.csv`](data/actors.csv) | 450 | **196 unique actors** mapped to titles by `movie_id` and billing/role type. |
| [`data/characters.csv`](data/characters.csv) | 450 | **194 unique characters** (with superhero aliases) linked separately to `actor_id` and `movie_id`. |
| [`data/movie_connections.csv`](data/movie_connections.csv) | 107 | Manually curated storyline links with importance (`Essential`, `Recommended`, `Optional`) and short explanations. |

### Interesting Verified Data Highlights
- **Recasts handled cleanly:** *Bruce Banner* (Edward Norton / Mark Ruffalo), *James Rhodes* (Terrence Howard / Don Cheadle), *Thaddeus Ross* (William Hurt / Harrison Ford), and *Howard Stark* (Dominic Cooper / John Slattery).
- **Multi-role actors handled cleanly:** *Robert Downey Jr.* (*Tony Stark* & *Victor Von Doom*) and *Paul Bettany* (*J.A.R.V.I.S.* & *Vision*).
- **Most frequent actors / characters (in this dataset):** *Samuel L. Jackson* / *Nick Fury* (13), *Robert Downey Jr.* (11) / *Tony Stark* (10), *Chris Hemsworth* / *Thor* (9).
- **Sample TF-IDF Cosine Similarity results:**
  - *Iron Man* → *Iron Man 2* (`0.447`), *Iron Man 3* (`0.248`), *The Avengers* (`0.232`)
  - *Guardians of the Galaxy* → *Vol. 2* (`0.444`), *Vol. 3* (`0.380`), *Avengers: Infinity War* (`0.284`)
  - *Avengers: Infinity War* → *Avengers: Endgame* (`0.610`), *Captain America: Civil War* (`0.301`), *Guardians of the Galaxy* (`0.284`)
  - *WandaVision* → *Agatha All Along* (`0.156`), *Avengers: Age of Ultron* (`0.147`), *Doctor Strange in the Multiverse of Madness* (`0.122`)

---

## Repository Structure

```text
mcu-compass/
├── MCU_Compass_Full.ipynb      # Complete interactive Google Colab notebook (Phases 1–7)
├── PROJECT_REPORT.md           # Concise internship-style project report
├── README.md                   # Project overview & one-click Colab demo
├── requirements.txt            # Python library dependencies
├── LICENSE                     # MIT License
├── .gitignore                  # Clean Git ignores for Python/Jupyter/OS files
└── data/
    ├── movies.csv              # 53 movies & live-action Disney+ series
    ├── actors.csv              # 450 actor appearance rows
    ├── characters.csv          # 450 character appearance rows
    └── movie_connections.csv   # 107 curated storyline connections
```

---

## Technologies Used
- **Python 3** — Core programming language
- **NumPy & Pandas** — Data cleaning, merging, filtering, aggregation, and validation
- **Matplotlib & Seaborn** — EDA charts and similarity heatmaps
- **Scikit-learn** — `TfidfVectorizer` and `cosine_similarity`
- **ipywidgets** — Interactive tabbed UI inside Google Colab

---

## Scope & Limitations
- Covers **released** live-action MCU theatrical movies (39) and Marvel Studios Disney+ series (14) through **December 2026**.
- Upcoming unreleased films (such as *Avengers: Secret Wars*, scheduled for December 2027), animated series, and Special Presentations are intentionally excluded so no unverified plot or cast information is invented.
- Similarity scores represent **metadata similarity**, not guaranteed enjoyment or automatic storyline continuity.
- **No movies or series are hosted or streamed.** Optional **TMDB Info ↗** links open public TMDB search pages for trailers, runtimes, and legal viewing options (availability varies by region).

---

## Author
Built by **[@blackmamba845](https://github.com/blackmamba845)**.  
Full documentation is available in [`PROJECT_REPORT.md`](PROJECT_REPORT.md).
