import csv
import hashlib
import unicodedata
import urllib.request
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parent
RAW_DIR = DATA_DIR / "raw"
SOURCES = {
    "shakespeare": {
        "repository": "https://github.com/karpathy/char-rnn",
        "commit": "6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e",
        "url": (
            "https://raw.githubusercontent.com/karpathy/char-rnn/"
            "6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/"
            "data/tinyshakespeare/input.txt"
        ),
        "file": "raw/input.txt",
        "bytes": 1115394,
        "sha256": (
            "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
        ),
    },
    "nsmc_train": {
        "repository": "https://github.com/e9t/nsmc",
        "commit": "cc0670e872d4ac27bfe36c87456783004b39ef6c",
        "url": (
            "https://raw.githubusercontent.com/e9t/nsmc/"
            "cc0670e872d4ac27bfe36c87456783004b39ef6c/ratings_train.txt"
        ),
        "file": "raw/ratings_train.txt",
        "bytes": 14628807,
        "sha256": (
            "e03b7d14e9e41be8d464a28057cd25d7396c53e67aa7fd5f7e552c59b0ee2940"
        ),
    },
    "nsmc_test": {
        "repository": "https://github.com/e9t/nsmc",
        "commit": "cc0670e872d4ac27bfe36c87456783004b39ef6c",
        "url": (
            "https://raw.githubusercontent.com/e9t/nsmc/"
            "cc0670e872d4ac27bfe36c87456783004b39ef6c/ratings_test.txt"
        ),
        "file": "raw/ratings_test.txt",
        "bytes": 4893335,
        "sha256": (
            "8ac9f64052f11dbf6ae0acb5e038f03d90a76f0eda7820cfb3a92d02edfcebda"
        ),
    },
}


def fetch(url, dest):
    dest = Path(dest)
    expected = next(
        source["sha256"] for source in SOURCES.values() if source["url"] == url
    )
    if dest.exists() and sha256_of(dest) == expected:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, dest)
    actual = sha256_of(dest)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {dest.name}: {actual}")


def read_nsmc(path):
    rows = []
    dropped = 0
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        next(reader)
        for row_id, text, label in reader:
            text = unicodedata.normalize("NFC", text)
            if text.strip():
                rows.append((row_id, text, int(label)))
            else:
                dropped += 1
    return rows, dropped


def sha256_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()



def main():
    for source in SOURCES.values():
        path = DATA_DIR / source["file"]
        fetch(source["url"], path)
        print(f"{path.name}: SHA-256 OK")

    clean_rows, train_dropped = read_nsmc(RAW_DIR / "ratings_train.txt")
    test_rows, test_dropped = read_nsmc(RAW_DIR / "ratings_test.txt")
    for name, rows, dropped in (
        ("ratings_train.txt", clean_rows, train_dropped),
        ("ratings_test.txt", test_rows, test_dropped),
    ):
        print(
            f"{name}: {len(rows) + dropped:,} -> {len(rows):,} rows "
            f"(dropped empty: {dropped})"
        )


if __name__ == "__main__":
    main()
