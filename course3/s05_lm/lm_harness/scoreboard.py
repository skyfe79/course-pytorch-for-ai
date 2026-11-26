import csv
import math
from pathlib import Path

from s05_lm.lm_harness.bigram import UNITS, BigramModel, train_bigram
from s05_lm.lm_harness.lm_tools import evaluate_bpc
from s05_lm.lm_harness.streams import load_stream


SCOREBOARD = Path("outputs/s05_lm/lm_harness/scoreboard.tsv")
COLUMNS = ("model", "corpus", "unit", "val_bpc")
BLOCK_SIZE = 256
CORPUS = {
    "en_char": "Tiny Shakespeare",
    "ko_syllable": "NSMC",
    "ko_jamo": "NSMC",
}


def load_rows():
    if not SCOREBOARD.exists():
        return []
    with SCOREBOARD.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def add_row(name, corpus, unit, val_bpc):
    rows = [
        row for row in load_rows()
        if not (row["model"] == name and row["unit"] == unit)
    ]
    rows.append({
        "model": name,
        "corpus": corpus,
        "unit": unit,
        "val_bpc": f"{val_bpc:.4f}",
    })
    SCOREBOARD.parent.mkdir(parents=True, exist_ok=True)
    with SCOREBOARD.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def print_table(rows):
    header = (
        f"{COLUMNS[0]:<16} {COLUMNS[1]:<20} "
        f"{COLUMNS[2]:<14} {COLUMNS[3]:>10}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['model']:<16} {row['corpus']:<20} "
            f"{row['unit']:<14} {row['val_bpc']:>10}"
        )


def main():
    for unit in UNITS:
        tok, stream, _ = load_stream(unit, "train")
        log_probs = train_bigram(stream, len(tok))
        model = BigramModel(log_probs)
        tok, val, n_chars = load_stream(unit, "val")
        bpc = evaluate_bpc(
            model, val, BLOCK_SIZE, n_chars,
            bos_id=None if unit == "en_char" else tok.bos_id,
        )
        rows = add_row("bigram", CORPUS[unit], unit, bpc)
        print(f"{unit}: validation BPC = {bpc:.4f}")
    print_table(rows)
    finite = all(math.isfinite(float(row["val_bpc"])) for row in rows)
    print(f"All BPC values are finite: {finite}")
    print(f"Saved: {SCOREBOARD}")


if __name__ == "__main__":
    main()
