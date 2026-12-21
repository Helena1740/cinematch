"""Movie title matching and TF-IDF recommendations."""

import re
import unicodedata
from difflib import get_close_matches
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


REQUEST_PREFIX = re.compile(
    r"^(?:(?:can you |could you |please )?"
    r"(?:recommend|suggest|find)\s+(?:(?:me|some|a|new)\s+)*"
    r"(?:movies|films|something)\s+(?:that are |to watch )?(?:like|similar to)|"
    r"i (?:really )?(?:like|love|liked|loved|enjoy|enjoyed|just watched)|"
    r"my favou?rites are|movies like|films like)\s+"
)


def normalize_title(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    unaccented = "".join(char for char in decomposed if not unicodedata.combining(char))
    unaccented = re.sub(r"(?<=\w)['’](?=\w)", "", unaccented)
    return re.sub(r"[\W_]+", " ", unaccented).strip()


def request_text(sentence: str) -> str:
    text = REQUEST_PREFIX.sub("", normalize_title(sentence))
    return re.sub(r"\s+please$", "", text)


def title_aliases(title: str) -> set[str]:
    year = re.search(r"\s+\((\d{4})\)$", title)
    stem = title[:year.start()] if year else title
    names = {stem}
    alternate_names = re.findall(r"\(([^()]+)\)", stem)
    if alternate_names:
        names.add(re.sub(r"\s*\([^()]*\)", "", stem).strip())
        names.update(re.sub(r"^a\.k\.a\.\s*", "", name, flags=re.I) for name in alternate_names)

    aliases = set()
    for name in names:
        article = re.fullmatch(r"(.+), (The|An|A|Le|La|Les|El|Los|Der|Die|Das)", name)
        variants = {name}
        if article:
            variants.add(f"{article[2]} {article[1]}")

        for variant in variants:
            joined = re.sub(r"(?<=\w)[-‐‑–](?=\w)", "", variant)
            for spelling in {variant, joined}:
                alias = normalize_title(spelling)
                if alias:
                    aliases.add(alias)
                    if year:
                        aliases.add(f"{alias} {year[1]}")
    return aliases


class MovieRecommender:
    def __init__(self, movies: pd.DataFrame, tags: pd.DataFrame):
        self.movies = movies.set_index("movieId")
        tags_by_movie = tags.dropna(subset=["tag"]).groupby("movieId")["tag"].agg(" ".join)
        tag_text = self.movies.index.to_series().map(tags_by_movie).fillna("")
        genre_text = (
            self.movies["genres"]
            .replace("(no genres listed)", "")
            .str.replace("|", " ", regex=False)
        )

        vectorizer = TfidfVectorizer()
        self.vectors = vectorizer.fit_transform(genre_text + " " + tag_text)
        self.terms = vectorizer.get_feature_names_out()

        self.aliases: dict[str, set[int]] = {}
        for movie_id, title in self.movies["title"].items():
            for alias in title_aliases(title):
                self.aliases.setdefault(alias, set()).add(movie_id)

        names = sorted(self.aliases, key=lambda name: (-len(name), name))
        alternatives = "|".join(re.escape(name) for name in names)
        self.title_pattern = re.compile(rf"(?<!\w)(?:{alternatives})(?!\w)")

    @classmethod
    def from_directory(cls, data_dir: Path) -> "MovieRecommender":
        return cls(pd.read_csv(data_dir / "movies.csv"), pd.read_csv(data_dir / "tags.csv"))

    def match_titles(self, sentence: str) -> tuple[list[int], list[str]]:
        text = request_text(sentence)
        # Whole-title matching takes precedence over scanning a longer request.
        names = [text] if text in self.aliases else self.title_pattern.findall(text)
        movie_ids: dict[int, None] = {}
        ambiguous: dict[str, None] = {}
        for name in names:
            options = self.aliases[name]
            if len(options) == 1:
                movie_ids[next(iter(options))] = None
            else:
                ambiguous[name] = None
        return list(movie_ids), list(ambiguous)

    def suggest_titles(self, sentence: str, limit: int = 4) -> list[int]:
        """Offer title completions and possible spellings for confirmation."""
        text = request_text(sentence)
        if len(text) < 4:
            return []

        prefix = re.sub(r"^(?:the|a|an) ", "", text) + " "
        completions = sorted(
            (alias for alias in self.aliases if re.sub(r"^(?:the|a|an) ", "", alias).startswith(prefix)),
            key=lambda alias: (len(alias), alias),
        )
        spellings = get_close_matches(text, self.aliases, n=limit * 2, cutoff=0.80)
        movie_ids = dict.fromkeys(
            movie_id for alias in [*completions, *spellings] for movie_id in sorted(self.aliases[alias])
        )
        return list(movie_ids)[:limit]

    def recommend(self, favorite_ids: list[int], limit: int = 5) -> pd.DataFrame:
        """Return the highest ranked unseen movies and their shared keywords."""
        is_favorite = self.movies.index.isin(favorite_ids)
        catalog = self.movies[["title"]].assign(similarity=0.0)
        if not is_favorite.any():
            return catalog.iloc[:0].assign(explanation="")

        favorite_vectors = self.vectors[is_favorite]
        scores = cosine_similarity(favorite_vectors, self.vectors).mean(axis=0)
        results = (
            catalog.assign(similarity=scores)
            .loc[~is_favorite]
            .sort_values(["similarity", "movieId"], ascending=[False, True])
            .head(limit)
        )

        favorite_profile = favorite_vectors.mean(axis=0)
        explanations = []
        for position in self.movies.index.get_indexer(results.index):
            contributions = self.vectors[position].multiply(favorite_profile).tocsr()
            contributions.eliminate_zeros()
            strongest = contributions.data.argsort()[::-1][:3]
            terms = self.terms[contributions.indices[strongest]]
            explanations.append(", ".join(terms))

        return results.assign(explanation=explanations)
