import csv
import json


def save_config(run_dir, config):
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))


def append_log(run_dir, row):
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "log.csv"
    write_header = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if write_header:
            writer.writeheader()
        writer.writerow(row)
