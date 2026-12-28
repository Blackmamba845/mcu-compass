"""Core Python engine for MCU Compass.

Provides the reusable data validation, Actor & Character Intelligence,
TF-IDF + Cosine Similarity recommender, and curated Watchlist Generator
logic used by MCU_Compass_Full.ipynb.

Note: Requires numpy, pandas, and scikit-learn.
"""

from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

IMPORTANCE_ORDER = {"Essential": 1, "Recommended": 2, "Optional": 3}


def load_and_clean_data(data_dir="data"):
    """Load, strip whitespace, deduplicate, and validate the 4 MCU CSV tables."""
    data_path = Path(data_dir)
    movies_df = pd.read_csv(data_path / "movies.csv")
    actors_df = pd.read_csv(data_path / "actors.csv")
    characters_df = pd.read_csv(data_path / "characters.csv")
    connections_df = pd.read_csv(data_path / "movie_connections.csv")

    for df in (movies_df, actors_df, characters_df, connections_df):
        for col in df.select_dtypes(include="object").columns:
            df[col] = df[col].fillna("").astype(str).str.strip()

    movies_df["release_year"] = movies_df["release_year"].astype(int)
    movies_df = (
        movies_df.drop_duplicates(subset=["movie_id"])
        .sort_values("release_date")
        .reset_index(drop=True)
    )
    actors_df = actors_df.drop_duplicates(subset=["actor_id", "movie_id"]).reset_index(drop=True)
    characters_df = characters_df.drop_duplicates(
        subset=["character_id", "actor_id", "movie_id"]
    ).reset_index(drop=True)
    connections_df = connections_df.drop_duplicates(
        subset=["source_movie_id", "target_movie_id"]
    ).reset_index(drop=True)

    valid_movies = set(movies_df["movie_id"])
    valid_actors = set(actors_df["actor_id"])
    assert set(actors_df["movie_id"]).issubset(valid_movies)
    assert set(characters_df["movie_id"]).issubset(valid_movies)
    assert set(characters_df["actor_id"]).issubset(valid_actors)
    assert set(connections_df["source_movie_id"]).issubset(valid_movies)
    assert set(connections_df["target_movie_id"]).issubset(valid_movies)

    return movies_df, actors_df, characters_df, connections_df


def _apply_type_filter(df, content_filter):
    if content_filter in ("Movie", "Series"):
        return df[df["content_type"] == content_filter]
    return df


def find_movies_by_actor(movies_df, actors_df, characters_df, actor_name, content_filter="All"):
    """Return all titles featuring the given actor along with their portrayed character."""
    actor_name = (actor_name or "").strip()
    if not actor_name:
        return pd.DataFrame(), "Please select an actor name."

    matches = actors_df[actors_df["actor_name"].str.lower() == actor_name.lower()]
    if matches.empty:
        return pd.DataFrame(), f"No actor found matching '{actor_name}'."

    result = (
        matches.merge(
            movies_df[["movie_id", "title", "content_type", "release_year", "release_date", "phase"]],
            on="movie_id",
        )
        .merge(
            characters_df[["movie_id", "actor_id", "character_name", "alias"]],
            on=["movie_id", "actor_id"],
            how="left",
        )
    )
    result = _apply_type_filter(result, content_filter).sort_values("release_date")
    if result.empty:
        return pd.DataFrame(), f"{actor_name} has no '{content_filter}' appearances in this dataset."

    out = result[
        ["title", "content_type", "release_year", "phase", "character_name", "alias", "billing_type"]
    ].rename(
        columns={
            "title": "Title",
            "content_type": "Type",
            "release_year": "Year",
            "phase": "Phase",
            "character_name": "Character",
            "alias": "Alias",
            "billing_type": "Role",
        }
    ).reset_index(drop=True)
    return out, f"{actor_name} appears in {len(out)} title(s) (filter: {content_filter})."


def find_actor_collaborations(movies_df, actors_df, actor_1, actor_2, content_filter="All"):
    """Return all titles in which two distinct actors appear together."""
    actor_1, actor_2 = (actor_1 or "").strip(), (actor_2 or "").strip()
    if not actor_1 or not actor_2:
        return pd.DataFrame(), "Please select two actors."
    if actor_1.lower() == actor_2.lower():
        return pd.DataFrame(), "Please choose two DIFFERENT actors."

    m1 = set(actors_df.loc[actors_df["actor_name"].str.lower() == actor_1.lower(), "movie_id"])
    m2 = set(actors_df.loc[actors_df["actor_name"].str.lower() == actor_2.lower(), "movie_id"])
    shared = m1 & m2
    if not shared:
        return pd.DataFrame(), f"{actor_1} and {actor_2} do not share any titles in this dataset."

    result = _apply_type_filter(
        movies_df[movies_df["movie_id"].isin(shared)], content_filter
    ).sort_values("release_date")
    if result.empty:
        return pd.DataFrame(), f"No shared '{content_filter}' titles found for {actor_1} and {actor_2}."

    out = result[
        ["title", "content_type", "release_year", "phase", "director_or_creator"]
    ].rename(
        columns={
            "title": "Title",
            "content_type": "Type",
            "release_year": "Year",
            "phase": "Phase",
            "director_or_creator": "Director / Creator",
        }
    ).reset_index(drop=True)
    return out, f"{actor_1} and {actor_2} appeared together in {len(out)} title(s) (filter: {content_filter})."


def find_movies_by_character(movies_df, actors_df, characters_df, query, content_filter="All"):
    """Search titles by character name or superhero alias (handles recasts cleanly)."""
    query = (query or "").strip()
    if not query:
        return pd.DataFrame(), "Please enter a character name or alias."

    mask = (
        characters_df["character_name"].str.contains(query, case=False, na=False, regex=False)
        | characters_df["alias"].str.contains(query, case=False, na=False, regex=False)
    )
    matches = characters_df[mask]
    if matches.empty:
        return pd.DataFrame(), f"No character found matching '{query}'."

    result = (
        matches.merge(actors_df[["actor_id", "actor_name"]].drop_duplicates(), on="actor_id")
        .merge(
            movies_df[["movie_id", "title", "content_type", "release_year", "release_date", "phase"]],
            on="movie_id",
        )
    )
    result = _apply_type_filter(result, content_filter).sort_values(["character_name", "release_date"])
    if result.empty:
        return pd.DataFrame(), f"No '{content_filter}' appearances matching '{query}'."

    out = result[
        ["character_name", "alias", "actor_name", "title", "content_type", "release_year", "role_type"]
    ].rename(
        columns={
            "character_name": "Character",
            "alias": "Alias",
            "actor_name": "Portrayed By",
            "title": "Title",
            "content_type": "Type",
            "release_year": "Year",
            "role_type": "Role",
        }
    ).reset_index(drop=True)
    return out, f"Found {len(out)} appearance(s) matching '{query}' (filter: {content_filter})."


def build_recommender(movies_df, actors_df, characters_df):
    """Build TF-IDF feature matrix and pairwise cosine similarity matrix."""
    def norm_tok(text):
        return text.lower().replace(".", "").replace(" ", "_").replace("*", "")

    cast_map = actors_df.groupby("movie_id")["actor_name"].apply(
        lambda s: " ".join(norm_tok(x) for x in sorted(set(s)))
    )
    char_map = characters_df.groupby("movie_id")["character_name"].apply(
        lambda s: " ".join(norm_tok(x) for x in sorted(set(s)))
    )
    alias_map = (
        characters_df[characters_df["alias"] != ""]
        .groupby("movie_id")["alias"]
        .apply(lambda s: " ".join(norm_tok(x) for x in sorted(set(s))))
    )

    rec_df = movies_df.copy()
    rec_df["metadata_soup"] = (
        rec_df["genres"].apply(lambda g: " ".join(norm_tok(x) for x in g.split("|") if x)) + " "
        + rec_df["movie_id"].map(cast_map).fillna("") + " "
        + rec_df["movie_id"].map(char_map).fillna("") + " "
        + rec_df["movie_id"].map(alias_map).fillna("") + " "
        + rec_df["keywords"].apply(lambda k: " ".join(norm_tok(x) for x in k.split("|") if x)) + " "
        + rec_df["overview"].str.lower()
    )

    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(rec_df["metadata_soup"])
    sim_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)
    return rec_df, tfidf_matrix, sim_matrix, vectorizer.get_feature_names_out()


def recommend_movies(
    rec_df, tfidf_matrix, sim_matrix, feature_names,
    actors_df, characters_df, selected_title, top_n=6, content_filter="All"
):
    """Rank similar MCU titles by metadata cosine similarity with explanations."""
    if selected_title not in rec_df["title"].values:
        return pd.DataFrame(), f"Title '{selected_title}' not found."

    idx = rec_df.index[rec_df["title"] == selected_title][0]
    src_id = rec_df.loc[idx, "movie_id"]
    src_g = set(rec_df.loc[idx, "genres"].split("|"))
    src_a = set(actors_df.loc[actors_df["movie_id"] == src_id, "actor_name"])
    src_c = set(characters_df.loc[characters_df["movie_id"] == src_id, "character_name"])
    src_vec = tfidf_matrix[idx].toarray().ravel()

    candidates = [
        (other_idx, score)
        for other_idx, score in enumerate(sim_matrix[idx])
        if other_idx != idx
        and (
            content_filter not in ("Movie", "Series")
            or rec_df.loc[other_idx, "content_type"] == content_filter
        )
    ]
    candidates.sort(key=lambda x: x[1], reverse=True)

    rows = []
    for other_idx, score in candidates[:top_n]:
        oid = rec_df.loc[other_idx, "movie_id"]
        shared_g = sorted(src_g & set(rec_df.loc[other_idx, "genres"].split("|")))
        shared_a = sorted(src_a & set(actors_df.loc[actors_df["movie_id"] == oid, "actor_name"]))
        shared_c = sorted(src_c & set(characters_df.loc[characters_df["movie_id"] == oid, "character_name"]))

        reasons = []
        if shared_g:
            reasons.append("Genres: " + ", ".join(shared_g))
        if shared_a:
            reasons.append("Actors: " + ", ".join(shared_a[:3]) + ("..." if len(shared_a) > 3 else ""))
        if shared_c:
            reasons.append("Characters: " + ", ".join(shared_c[:3]) + ("..." if len(shared_c) > 3 else ""))

        overlap = src_vec * tfidf_matrix[other_idx].toarray().ravel()
        terms = [
            feature_names[i].replace("_", " ")
            for i in overlap.argsort()[::-1][:3]
            if overlap[i] > 0
        ]
        if terms:
            reasons.append("Terms: " + ", ".join(terms))

        rows.append({
            "Recommended Title": rec_df.loc[other_idx, "title"],
            "Type": rec_df.loc[other_idx, "content_type"],
            "Year": int(rec_df.loc[other_idx, "release_year"]),
            "Similarity": round(float(score), 3),
            "Why It Matched (Metadata)": " | ".join(reasons) if reasons else "General text similarity",
            "More Info (TMDB Search)": rec_df.loc[other_idx, "info_url"],
        })

    return pd.DataFrame(rows), f"Top {len(rows)} similar title(s) for '{selected_title}' (filter: {content_filter})."


def generate_watchlist(movies_df, connections_df, target_title, watched_titles=None, mode="Complete"):
    """Build a curated chronological watchlist and forward connection table."""
    watched_titles = set(watched_titles or [])
    title_map = dict(zip(movies_df["movie_id"], movies_df["title"]))
    type_map = dict(zip(movies_df["movie_id"], movies_df["content_type"]))
    year_map = dict(zip(movies_df["movie_id"], movies_df["release_year"]))
    date_map = dict(zip(movies_df["movie_id"], movies_df["release_date"]))
    url_map = dict(zip(movies_df["movie_id"], movies_df["info_url"]))

    if target_title not in title_map.values():
        return pd.DataFrame(), pd.DataFrame(), f"Title '{target_title}' not found.", False

    target_id = movies_df.loc[movies_df["title"] == target_title, "movie_id"].iloc[0]
    incoming = connections_df[connections_df["target_movie_id"] == target_id].copy()
    outgoing = connections_df[connections_df["source_movie_id"] == target_id].copy()

    if not outgoing.empty:
        outgoing["Title"] = outgoing["target_movie_id"].map(title_map)
        outgoing["Type"] = outgoing["target_movie_id"].map(type_map)
        outgoing["Year"] = outgoing["target_movie_id"].map(year_map)
        outgoing["date"] = outgoing["target_movie_id"].map(date_map)
        outgoing["rank"] = outgoing["importance"].map(IMPORTANCE_ORDER).fillna(9)
        next_df = (
            outgoing.sort_values(["rank", "date"])
            [["Title", "Type", "Year", "importance", "explanation"]]
            .rename(columns={"importance": "Importance", "explanation": "How It Connects"})
            .reset_index(drop=True)
        )
    else:
        next_df = pd.DataFrame()

    is_standalone = not incoming["importance"].isin(["Essential", "Recommended"]).any()
    allowed = {
        "Essential": {"Essential"},
        "Recommended": {"Essential", "Recommended"},
        "Complete": {"Essential", "Recommended", "Optional"},
    }.get(mode, {"Essential", "Recommended", "Optional"})

    filtered = incoming[incoming["importance"].isin(allowed)].copy()
    filtered["Title"] = filtered["source_movie_id"].map(title_map)
    filtered["Type"] = filtered["source_movie_id"].map(type_map)
    filtered["Year"] = filtered["source_movie_id"].map(year_map)
    filtered["date"] = filtered["source_movie_id"].map(date_map)
    filtered["rank"] = filtered["importance"].map(IMPORTANCE_ORDER).fillna(9)
    filtered["More Info"] = filtered["source_movie_id"].map(url_map)
    filtered = filtered[~filtered["Title"].isin(watched_titles | {target_title})]

    if filtered.empty:
        if is_standalone and incoming.empty:
            msg = f"STANDALONE ENTRY POINT: '{target_title}' has no prerequisites — ready to watch!"
        elif is_standalone:
            msg = f"STANDALONE ENTRY POINT: '{target_title}' requires no prior viewing in '{mode}' mode — jump right in!"
        else:
            msg = f"You're all caught up for '{target_title}' in '{mode}' mode!"
        return pd.DataFrame(), next_df, msg, is_standalone

    wl_df = (
        filtered.sort_values(["rank", "date"])
        [["Title", "Type", "Year", "importance", "explanation", "More Info"]]
        .rename(columns={"importance": "Category", "explanation": "Why Watch It"})
        .reset_index(drop=True)
    )
    prefix = "STANDALONE ENTRY POINT (optional background only) — " if is_standalone else ""
    msg = (
        f"{prefix}Watchlist before '{target_title}' ({mode} mode, "
        f"{len(watched_titles)} marked watched): {len(wl_df)} title(s) remaining."
    )
    return wl_df, next_df, msg, is_standalone
