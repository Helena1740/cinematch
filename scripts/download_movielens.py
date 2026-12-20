"""Download MovieLens Latest Small from GroupLens."""

from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile


DATASET_NAME = "ml-latest-small"
DATASET_URL = f"https://files.grouplens.org/datasets/movielens/{DATASET_NAME}.zip"
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DATASET_FILES = ("README.txt", "links.csv", "movies.csv", "ratings.csv", "tags.csv")


def download_dataset(data_dir: Path = DATA_DIR) -> Path:
    """Download and unpack the official files, or reuse a complete local copy."""
    destination = data_dir / DATASET_NAME
    if all((destination / name).is_file() for name in DATASET_FILES):
        return destination
    if destination.exists():
        raise ValueError(f"Incomplete dataset at {destination}. Move it aside and retry.")

    data_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=data_dir) as temporary_dir:
        staging_dir = Path(temporary_dir)
        archive_path = staging_dir / "dataset.zip"
        with urlopen(DATASET_URL, timeout=30) as response, archive_path.open("wb") as output:
            copyfileobj(response, output)

        extracted = staging_dir / DATASET_NAME
        extracted.mkdir()
        with ZipFile(archive_path) as archive:
            for name in DATASET_FILES:
                with archive.open(f"{DATASET_NAME}/{name}") as source:
                    with (extracted / name).open("wb") as output:
                        copyfileobj(source, output)

        extracted.rename(destination)
    return destination


def main() -> None:
    try:
        destination = download_dataset()
    except (URLError, OSError, BadZipFile, KeyError, ValueError) as error:
        raise SystemExit(f"MovieLens download failed: {error}") from error
    print(f"MovieLens is ready at {destination}")


if __name__ == "__main__":
    main()
