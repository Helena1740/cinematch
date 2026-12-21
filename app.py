"""Streamlit interface for CineMatch."""

from pathlib import Path
from zipfile import BadZipFile

import streamlit as st

from cinematch.recommender import MovieRecommender
from scripts.download_movielens import download_dataset


APP_DIR = Path(__file__).resolve().parent

st.set_page_config(page_title="CineMatch", page_icon="🎬", layout="centered")


@st.cache_resource(show_spinner="Loading the MovieLens catalog…")
def load_catalog() -> MovieRecommender:
    return MovieRecommender.from_directory(download_dataset(APP_DIR / "data"))


def render_hero() -> None:
    styles = (APP_DIR / "styles.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{styles}</style>", unsafe_allow_html=True)
    st.markdown(
        """
        <header class="cine-hero">
            <div class="cine-hero-copy">
                <h1>CineMatch</h1>
                <p>Find your next watch from the movies you already love.</p>
            </div>
            <div class="cine-hero-icon" aria-hidden="true">🎬</div>
        </header>
        """,
        unsafe_allow_html=True,
    )


def render_results(catalog: MovieRecommender, favorite_ids: list[int], limit: int) -> None:
    st.caption("Matched favorites · " + " · ".join(catalog.movies.loc[favorite_ids, "title"]))
    st.header("🍿 Recommended for you")
    for rank, movie in enumerate(catalog.recommend(favorite_ids, limit).itertuples(), start=1):
        with st.container(border=True):
            st.subheader(f"{rank}. {movie.title}")
            if movie.explanation:
                st.caption(f"✨ Why it matches · {movie.explanation}")
            else:
                st.caption("No shared genre or tag keywords with your favorites.")


def main() -> None:
    render_hero()
    try:
        catalog = load_catalog()
    except (OSError, BadZipFile, KeyError, ValueError):
        st.error("MovieLens couldn’t load. Try again or run `uv run python scripts/download_movielens.py` locally.")
        return

    titles = catalog.movies["title"].to_dict()
    with st.form("movie_search", border=True):
        query = st.text_input(
            "Favorite movies",
            placeholder="Inception or I like The Matrix and Jurassic Park",
        )
        st.form_submit_button("🔎 Find matches", type="primary")
        st.caption("Search the September 2018 MovieLens catalog by title or in a sentence.")

    matched, ambiguous = catalog.match_titles(query)
    confirmed = None
    if query.strip() and not matched and not ambiguous:
        suggestions = catalog.suggest_titles(query)
        if suggestions:
            confirmed = st.selectbox(
                "Did you mean one of these movies?",
                options=suggestions,
                index=None,
                format_func=titles.__getitem__,
                key=f"suggestion:{query}",
            )
        else:
            st.warning(
                "No title matched in this MovieLens snapshot. Newer films may be missing. "
                "Try Inception, or search the catalog below."
            )
    if ambiguous:
        st.info(
            f"Multiple movies match {', '.join(ambiguous)}. "
            "Add the release year or pick the exact movie below."
        )

    with st.expander("🎟️ Search the catalog by title"):
        selected = st.multiselect(
            "Pick favorite movies",
            options=sorted(titles, key=lambda movie_id: titles[movie_id].casefold()),
            format_func=titles.__getitem__,
        )
    limit = st.slider("Number of recommendations", 1, 20, 5)

    favorites = [*matched, *selected]
    if confirmed is not None:
        favorites.append(confirmed)
    if favorites:
        render_results(catalog, list(dict.fromkeys(favorites)), limit)

    st.divider()
    st.caption(
        "Data from [MovieLens Latest Small](https://grouplens.org/datasets/movielens/latest/) "
        "by GroupLens Research."
    )


if __name__ == "__main__":
    main()
