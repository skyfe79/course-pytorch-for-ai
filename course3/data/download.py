import csv
import hashlib
import json
import random
import unicodedata
import urllib.request
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parent
RAW_DIR = DATA_DIR / "raw"
SEED = 0
SPLIT_RATIO = 0.9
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


def split_by_text(rows, ratio=0.9, seed=0):
    groups = {}
    for row in rows:
        groups.setdefault(row[1], []).append(row)
    keys = list(groups)
    random.Random(seed).shuffle(keys)
    cut = int(len(keys) * ratio)
    train = [row for key in keys[:cut] for row in groups[key]]
    val = [row for key in keys[cut:] for row in groups[key]]
    return train, val


def sha256_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_nsmc(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(
            f,
            delimiter="\t",
            quoting=csv.QUOTE_NONE,
            quotechar=None,
            lineterminator="\n",
        )
        writer.writerow(("id", "document", "label"))
        writer.writerows(rows)


def file_info(path, **counts):
    return {
        "file": path.relative_to(DATA_DIR).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": sha256_of(path),
        **counts,
    }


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

    train_rows, val_rows = split_by_text(clean_rows, SPLIT_RATIO, SEED)
    labels_by_text = {}
    for _, text, label in clean_rows:
        labels_by_text.setdefault(text, set()).add(label)
    duplicate_count = len(clean_rows) - len(labels_by_text)
    both_label_count = sum(
        labels == {0, 1} for labels in labels_by_text.values()
    )
    print(
        f"Text groups: {len(labels_by_text):,}, "
        f"duplicate rows: {duplicate_count:,}, "
        f"both-label texts: {both_label_count:,}"
    )

    manifest_path = DATA_DIR / "MANIFEST.json"
    previous = None
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))

    derived_files = []
    for name, rows in (
        ("nsmc_clean.tsv", clean_rows),
        ("nsmc_train.tsv", train_rows),
        ("nsmc_val.tsv", val_rows),
        ("nsmc_test.tsv", test_rows),
    ):
        path = DATA_DIR / name
        write_nsmc(path, rows)
        derived_files.append(file_info(path, rows=len(rows)))
        print(f"{name}: {len(rows):,} rows")

    with (RAW_DIR / "input.txt").open(encoding="utf-8", newline="") as f:
        text = f.read()
    cut = int(len(text) * SPLIT_RATIO)
    for name, part in (
        ("shakespeare_train.txt", text[:cut]),
        ("shakespeare_val.txt", text[cut:]),
    ):
        path = DATA_DIR / name
        with path.open("w", encoding="utf-8", newline="") as f:
            f.write(part)
        derived_files.append(file_info(path, characters=len(part)))
        print(f"{name}: {len(part):,} characters")

    manifest = {
        "seed": SEED,
        "split_ratio": SPLIT_RATIO,
        "sources": {
            name: {
                **source,
                "bytes": (DATA_DIR / source["file"]).stat().st_size,
                "sha256": sha256_of(DATA_DIR / source["file"]),
            }
            for name, source in SOURCES.items()
        },
        "derived_files": derived_files,
        "row_counts": {
            "nsmc_train": {
                "raw": len(clean_rows) + train_dropped,
                "cleaned": len(clean_rows),
                "train": len(train_rows),
                "val": len(val_rows),
            },
            "nsmc_test": {
                "raw": len(test_rows) + test_dropped,
                "cleaned": len(test_rows),
            },
        },
        "dropped_empty": {
            "nsmc_train": train_dropped,
            "nsmc_test": test_dropped,
        },
        "duplicate_text_count": duplicate_count,
        "both_label_text_count": both_label_count,
        "text_groups": len(labels_by_text),
    }
    if previous is not None:
        old_hashes = {
            item["file"]: item["sha256"] for item in previous["derived_files"]
        }
        new_hashes = {
            item["file"]: item["sha256"] for item in derived_files
        }
        if new_hashes == old_hashes:
            print("Derived hashes match the previous MANIFEST.json")
        else:
            print("Derived hashes differ from the previous MANIFEST.json")
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        f.write(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"Manifest: {manifest_path.relative_to(DATA_DIR.parent)}")


if __name__ == "__main__":
    main()
