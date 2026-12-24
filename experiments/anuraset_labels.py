#!/usr/bin/env python
"""Strong-label table of AnuraSet from the published annotation files (key `labels_all` of configs/paths.yaml).

Input: the folder strong_labels/ of AnuraSet (<site>/<recording>.txt, one event per line: start, end, <species>_<level>)
and the file metadata.csv of the 3-s snippets, which gives the train / test subset of every recording.
Output: one row per event, recordings ordered by site and name, events in file order; columns file_name, file_path, start_second,
end_second, label, level, subset. Python standard library only.

  python experiments/anuraset_labels.py --strong-labels <AnuraSet>/strong_labels --metadata <AnuraSet>/anuraset/metadata.csv \\
      --out <data_root>/ref_import/meta/all_labels_combined_converted.csv
"""
import argparse
import csv
from pathlib import Path

LEVELS = {"L": "Low", "M": "Medium", "H": "High"}         # any other suffix is kept as written


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strong-labels", type=Path, required=True)
    ap.add_argument("--metadata", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    with open(a.metadata, newline="", encoding="utf-8") as fh:
        subset = {r["fname"]: r["subset"] for r in csv.DictReader(fh)}
    files = sorted(a.strong_labels.glob("INCT*/*.txt"), key=lambda p: (p.parent.name, p.name))
    if not files:
        ap.error(f"no annotation files below {a.strong_labels}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["file_name", "file_path", "start_second", "end_second", "label", "level", "subset"])
        for p in files:
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                start, end, tag = line.split("\t")[:3]
                label, level = tag.strip().rsplit("_", 1)
                w.writerow([p.name, p.as_posix(), float(start), float(end), label, LEVELS.get(level, level), subset[p.stem]])
                n += 1
    print(f"{a.out}: {n} events, {len(files)} annotation files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
