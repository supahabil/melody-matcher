"""Heuristics to detect and filter covers, remixes, and alternate versions of the same song.

When searching for *different* songs that share a melodic motif (e.g., inspiration,
sampling, or accidental similarity), users typically want to exclude covers, piano
arrangements, remasters, live recordings, and acoustic versions of the query song itself.
"""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

# Parenthetical or bracketed qualifiers commonly appended to track titles
_BRACKET_RE = re.compile(r"[\(\[\{][^\)\]\}]*[\)\]\}]")

# Trailing arrangement/attribution clauses like ", arr. Scott D. Davis" or " feat. ..."
_TRAILING_CLAUSE_RE = re.compile(
    r"(?:,\s*|\s+)(?:arr\.?|arranged\s+by|feat\.?|ft\.?|featuring|by|covered\s+by|performed\s+by)\b.*$",
    flags=re.IGNORECASE,
)

# Common edition, cover, instrument, and media noise words
_NOISE_WORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "of",
        "official",
        "audio",
        "video",
        "music",
        "lyric",
        "lyrics",
        "hd",
        "hq",
        "remaster",
        "remastered",
        "remix",
        "mix",
        "edit",
        "version",
        "ver",
        "live",
        "unplugged",
        "session",
        "demo",
        "radio",
        "cover",
        "covered",
        "tribute",
        "karaoke",
        "instrumental",
        "backing",
        "track",
        "piano",
        "acoustic",
        "guitar",
        "electric",
        "violin",
        "cello",
        "orchestral",
        "orchestra",
        "symphonic",
        "strings",
        "flute",
        "sax",
        "saxophone",
        "harp",
        "drums",
        "vocal",
        "vocals",
        "acapella",
        "fingerstyle",
        "solo",
        "lofi",
        "midi",
        "8bit",
        "special",
        "arr",
        "arranged",
        "original",
        "full",
        "song",
        "clip",
    }
)

_YEAR_RE = re.compile(r"^(?:19|20)\d{2}$")


def _strip_accents(text: str) -> str:
    norm = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in norm if not unicodedata.combining(ch))


def _tokenize_plain(text: str) -> list[str]:
    clean = _strip_accents(text).lower()
    clean = re.sub(r"[_\-/]+", " ", clean)
    clean = re.sub(r"[^a-z0-9\s]+", " ", clean)
    return [tok for tok in clean.split() if tok]


def canonicalize_title(title: str, *, artist: str | None = None) -> tuple[str, set[str]]:
    """Normalize a track title or filename stem into `(canonical_str, core_tokens)`.

    Handles:
      - Parenthetical/bracketed tags: `(Remastered)`, `[Halloween special]`
      - Arrangement clauses: `, arr. Scott D. Davis`
      - `Artist - Title` formatting (keeps title side when artist matches or dash-separated)
      - Filename slugs: `enter_sandman_piano_cover` -> `("enter sandman", {"enter", "sandman"})`
    """
    text = title.strip()
    if not text:
        return "", set()

    # Remove bracketed/parenthetical tags first
    text = _BRACKET_RE.sub(" ", text)

    # Remove trailing arrangement/featuring clauses
    text = _TRAILING_CLAUSE_RE.sub("", text)

    # If formatted as "Artist - Song Title", keep the title side when unambiguous
    if " - " in text:
        _, right = text.split(" - ", 1)
        if right.strip():
            text = right.strip()

    tokens = _tokenize_plain(text)

    artist_tokens: set[str] = set()
    if artist and artist.strip().lower() not in {"unknown", "various", "various artists"}:
        artist_tokens = set(_tokenize_plain(artist))

    core: list[str] = []
    for tok in tokens:
        if tok in _NOISE_WORDS or _YEAR_RE.match(tok):
            continue
        if artist_tokens and tok in artist_tokens:
            continue
        core.append(tok)

    # Preserve order for canonical string, set for token overlap checks
    canonical = " ".join(core)
    return canonical, set(core)


def is_same_song_or_cover(
    *,
    query_title: str | None,
    candidate_title: str,
    query_artist: str | None = None,
    candidate_artist: str | None = None,
    query_work_id: str | None = None,
    candidate_work_id: str | None = None,
) -> bool:
    """Return True if `candidate` appears to be the same song, a remaster, or a cover of `query`.

    Designed to avoid false positives on *different* songs by the same artist
    (e.g., "Metallica - Enter Sandman" vs "Metallica - Master of Puppets").
    """
    # 1. Exact canonical musical work ID match (e.g. MusicBrainz Work ID / ISWC)
    if query_work_id and candidate_work_id and query_work_id == candidate_work_id:
        return True

    if not query_title or not candidate_title:
        return False

    q_canon, q_tokens = canonicalize_title(query_title, artist=query_artist)
    c_canon, c_tokens = canonicalize_title(candidate_title, artist=candidate_artist)

    if not q_tokens or not c_tokens:
        return False

    # 2. Exact canonical title match (covers single-word titles like "Yesterday")
    if q_canon == c_canon:
        return True

    # 3. High string similarity on normalized titles (catches minor typos / plurals)
    if len(q_canon) >= 6 and len(c_canon) >= 6:
        ratio = SequenceMatcher(None, q_canon, c_canon).ratio()
        if ratio >= 0.88:
            return True

    # 4. Token containment / overlap for slugs that embed artist + song name
    #    e.g. "metallica_enter_sandman" vs "enter_sandman_piano_cover"
    #    Requires >= 2 shared core tokens so sharing ONLY an artist name
    #    (e.g. "metallica" in Enter Sandman vs Master of Puppets) is NOT filtered.
    shared = q_tokens & c_tokens
    min_len = min(len(q_tokens), len(c_tokens))
    if len(shared) >= 2 and (len(shared) / min_len) >= 0.65:
        return True

    # 5. Substring containment of a multi-word canonical title (>= 2 words, >= 8 chars)
    shorter, longer = (q_canon, c_canon) if len(q_canon) <= len(c_canon) else (c_canon, q_canon)
    return len(shorter.split()) >= 2 and len(shorter) >= 8 and shorter in longer
