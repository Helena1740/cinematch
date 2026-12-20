from io import BytesIO
from zipfile import ZipFile

import pytest

from scripts import download_movielens as downloader


def make_archive(filenames: tuple[str, ...]) -> BytesIO:
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name in filenames:
            archive.writestr(f"{downloader.DATASET_NAME}/{name}", f"Content of {name}")
    buffer.seek(0)
    return buffer


def test_download_extracts_official_files(tmp_path, monkeypatch):
    def fake_urlopen(url, *, timeout):
        assert url == downloader.DATASET_URL
        return make_archive(downloader.DATASET_FILES + ("extra.txt",))

    monkeypatch.setattr(downloader, "urlopen", fake_urlopen)

    destination = downloader.download_dataset(tmp_path)

    assert {path.name for path in destination.iterdir()} == set(downloader.DATASET_FILES)
    assert (destination / "README.txt").read_text() == "Content of README.txt"


def test_reuses_existing_dataset_without_network(tmp_path, monkeypatch):
    destination = tmp_path / downloader.DATASET_NAME
    destination.mkdir()
    for name in downloader.DATASET_FILES:
        (destination / name).touch()

    def fail_if_called(*args, **kwargs):
        pytest.fail("A complete local dataset should be reused.")

    monkeypatch.setattr(downloader, "urlopen", fail_if_called)

    assert downloader.download_dataset(tmp_path) == destination


def test_incomplete_archive_leaves_no_partial_dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(
        downloader, "urlopen", lambda *args, **kwargs: make_archive(("README.txt",))
    )

    with pytest.raises(KeyError, match="links.csv"):
        downloader.download_dataset(tmp_path)

    assert list(tmp_path.iterdir()) == []
