"""Split item titles into body text and '#' hashtags."""
from collections import Counter
from dataclasses import dataclass

MAX_TAG_WORDS = 6


@dataclass(frozen=True)
class Title:
    body: str
    tags: tuple[str, ...]


def parse_title(text: str) -> Title:
    """Text before the first '#' is body; so is any later segment over MAX_TAG_WORDS words."""
    first, *segments = text.split("#")
    body, tags = [first.strip()], []
    for segment in (s.strip() for s in segments):
        (tags if len(segment.split()) <= MAX_TAG_WORDS else body).append(segment)
    return Title(" ".join(filter(None, body)), tuple(filter(None, tags)))


def join_title(body: str, tags) -> str:
    return " ".join(filter(None, [body, *(f"# {t}" for t in tags)]))


def tag_key(tag: str) -> str:
    return "".join(tag.split()).lower()


def ranked_tags(titles_by_row: dict[int, str], rows) -> list[str]:
    """Most frequent spelling of each tag key, by descending count, then by key."""
    spellings: dict[str, Counter] = {}
    for row in rows:
        for tag in parse_title(titles_by_row[row]).tags:
            spellings.setdefault(tag_key(tag), Counter())[tag] += 1
    keys = sorted(spellings, key=lambda k: (-spellings[k].total(), k))
    return [spellings[k].most_common(1)[0][0] for k in keys]
