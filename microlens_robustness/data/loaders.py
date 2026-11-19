import csv


def load_pairs(path: str) -> list[list[int]]:
    """One list of item ids per user, in file order (time order within a user)."""
    out = []
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            _, _, items = line.partition("\t")
            out.append([int(x) for x in items.split()])
    return out


def load_titles(path: str) -> dict[int, str]:
    with open(path, newline="") as f:
        rows = csv.reader(f)
        next(rows)
        return {int(r[0]): r[1] for r in rows}


def load_views(path: str) -> dict[int, tuple[int, int]]:
    out = {}
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) == 3:
                out[int(parts[0])] = (int(parts[1]), int(parts[2]))
    return out


def build_index(titles: dict) -> tuple[list[int], dict[int, int]]:
    ids = sorted(titles)
    return ids, {i: r for r, i in enumerate(ids)}
