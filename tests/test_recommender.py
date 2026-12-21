import pandas as pd
import pytest

from cinematch.recommender import MovieRecommender


@pytest.fixture
def catalog():
    movies = pd.DataFrame(
        [
            (11, "Matrix, The (1999)", "Action|Sci-Fi"),
            (20, "Jurassic Park (1993)", "Adventure|Sci-Fi"),
            (32, "Toy Story (1995)", "Animation|Comedy"),
            (46, "Toy Story 2 (1999)", "Animation|Comedy"),
            (51, "King Kong (1933)", "Adventure"),
            (58, "King Kong (2005)", "Adventure"),
            (72, "Amelie (Fabuleux destin d'Amélie Poulain, Le) (2001)", "Comedy|Romance"),
            (81, "Spider-Man (2002)", "Action"),
        ],
        columns=["movieId", "title", "genres"],
    )
    tags = pd.DataFrame([(11, "simulation"), (20, "dinosaurs")], columns=["movieId", "tag"])
    return MovieRecommender(movies, tags)


def test_matches_natural_titles_and_distinguishes_sequels(catalog):
    assert catalog.match_titles("I like THE MATRIX and Jurassic Park!") == ([11, 20], [])
    assert catalog.match_titles("I like Toy Story 2") == ([46], [])


def test_ambiguous_title_can_be_resolved_with_year(catalog):
    assert catalog.match_titles("I love King Kong") == ([], ["king kong"])
    assert catalog.match_titles("I love King Kong (2005)") == ([58], [])


def test_extracts_titles_with_accents_alternate_names_and_hyphens(catalog):
    assert catalog.match_titles("Amélie") == ([72], [])
    assert catalog.match_titles("Le Fabuleux Destin d’Amélie Poulain") == ([72], [])
    assert catalog.match_titles("Could you suggest movies like Spiderman and The Matrix?") == ([81, 11], [])


def test_suggests_a_misspelled_title_for_confirmation(catalog):
    assert catalog.match_titles("I loved Jurrasic Park") == ([], [])
    assert catalog.suggest_titles("I loved Jurrasic Park")[0] == 20


def test_suggests_completions_for_partial_titles(catalog):
    assert catalog.suggest_titles("Jurassic") == [20]
    assert catalog.suggest_titles("The Matr") == [11]


def test_recommendations_exclude_favorites_respect_limit_and_explain_matches(catalog):
    recommendations = catalog.recommend([32, 51], limit=2)

    assert len(recommendations) == 2
    assert not {32, 51}.intersection(recommendations.index)
    assert recommendations["similarity"].is_monotonic_decreasing
    assert "animation" in recommendations.loc[46, "explanation"]
