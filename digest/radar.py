"""Radar Watch: a highlighted block of 0 to 2 mid-tier radar articles.

Runs after the main digest is final. Any function here may raise: the call
site in __main__ wraps import, fetch, select and render in one try/except, so
the worst radar outcome is an email without this section. Radar feeds are
fetched in their own ingest call, so their failures never count toward the
main feed-failure check.

Nothing here mutates the main pipeline's objects. Entries borrowed from the
main run are copied before any field is filled in.

Flow:
  radar.yaml feeds (existing ingest.ingest) + today's main entries
  -> dated, within lookback_hours -> keyword filter (idioms ignored)
  -> URL cleanup (existing dedupe helpers)
  -> drop today's digest, seen history, past radar picks, in-list duplicates
     (URL hash, then title similarity at the main dedupe threshold)
  -> top 12 by keyword hits x feed weight x recency
  -> one LLM call (existing client and model) -> top picks >= min_score
"""

from __future__ import annotations

import asyncio
import html as html_lib
import json
import logging
import re
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import anthropic
import numpy as np
import yaml
from jinja2 import Environment, FileSystemLoader, StrictUndefined
from pydantic import BaseModel, Field

from . import dedupe, embeddings, ingest, render, summarize
from .config import ROOT, Settings
from .models import DigestResponse, Entry, Feed, Story

log = logging.getLogger(__name__)

CONFIG_PATH = ROOT / "config" / "radar.yaml"

# Time budget: about 60s on top of the main run.
FEEDS_BUDGET = 20.0  # all radar feeds together (each request also has ingest's 15s timeout)
REDIRECT_BUDGET = 8.0  # HEAD requests for URL cleanup; unresolved items fall back offline
LLM_TIMEOUT = 30.0
LLM_MAX_TOKENS = 2000

MAX_CANDIDATES = 12
# Title similarity against seen history looks back this far (URL hashes: all of it).
# Candidates are at most lookback_hours old, so older near-duplicates are moot,
# and embedding the full 30-day table costs ~15s of CPU.
SEEN_TITLE_DAYS = 14
SNIPPET_WORDS = 120
TYPES = ("Business", "Technical")

# The main template marks each section with this comment; Radar Watch goes
# directly above the first one.
HTML_ANCHOR = "<!-- ============ SECTION:"

RADAR_SCHEMA = """
CREATE TABLE IF NOT EXISTS radar_sent (
    url_hash TEXT PRIMARY KEY,
    canonical_url TEXT,
    title TEXT,
    source TEXT,
    type TEXT,
    score INTEGER,
    run_date TEXT,
    sent_at TIMESTAMP
);
"""


class RadarError(Exception):
    pass


class RadarConfig(BaseModel):
    enabled: bool = True
    max_items: int = 2
    lookback_hours: int = 72
    min_score: int = 7
    feeds: list[Feed] = Field(default_factory=list)


class Candidate(BaseModel):
    id: int
    entry: Entry
    hits: int
    rank_score: float
    text: str


class RadarJudgment(BaseModel):
    id: int
    score: int
    type: str
    summary: str
    why_it_matters: str


class RadarJudgments(BaseModel):
    items: list[RadarJudgment]


class RadarPick(BaseModel):
    """Title, source and url come from the feed entry, never from the LLM."""

    title: str
    url: str
    source: str
    type: str
    score: int
    summary: str
    why_it_matters: str
    url_hash: str
    canonical_url: str


def load_config(path: Path | None = None) -> RadarConfig:
    path = path or CONFIG_PATH
    return RadarConfig(**(yaml.safe_load(path.read_text()) or {}))


# ---------------------------------------------------------------- keywords

COMPANIES = (
    "Echodyne",
    "MatrixSpace",
    "Robin Radar",
    "Fortem",
    "Chaos Industries",
    "Spotter Global",
    "Navtech Radar",
    "Blighter",
    "Numerica",
    "Weibel",
    "Hensoldt",
    "Spexer",
    "Gallium Defense",
)

_KEYWORD_RE = re.compile(
    r"\b(?:radars?|aesa|phased[- ]arrays?|beam[- ]?form(?:er|ers|ing)|micro[- ]doppler|"
    + "|".join(r"\s+".join(map(re.escape, c.split())) for c in COMPANIES)
    + r")\b",
    re.IGNORECASE,
)

# Figures of speech: "under the radar", "flew below the radar", "on investors' radar",
# "off the radar screen". Removed before keyword counting.
_DET = r"(?:the|my|our|your|their|his|her|its|[\w-]+['’]s?)"
_IDIOM_RE = re.compile(
    rf"\b(?:(?:under|below|beneath)\s+(?:{_DET}\s+)?|(?:on|off)\s+{_DET}\s+)radar(?:\s+screens?)?\b",
    re.IGNORECASE,
)

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


def plain(text: str, max_words: int | None = None) -> str:
    """Strip tags and entities, collapse whitespace, optionally cap words."""
    text = _WS_RE.sub(" ", html_lib.unescape(_TAG_RE.sub(" ", text or ""))).strip()
    if max_words is not None:
        text = " ".join(text.split()[:max_words])
    return text


def keyword_hits(text: str) -> int:
    return len(_KEYWORD_RE.findall(_IDIOM_RE.sub(" ", text)))


# ---------------------------------------------------------------- fetch + select


def fetch(cfg: RadarConfig) -> list[Entry]:
    """Radar feeds via the existing fetcher. Never raises the main failure check."""
    if not cfg.feeds:
        return []
    try:
        entries, failed = asyncio.run(
            asyncio.wait_for(
                ingest.ingest(cfg.feeds, window_hours=cfg.lookback_hours, max_failure_ratio=1.0),
                FEEDS_BUDGET,
            )
        )
    except TimeoutError:
        log.warning("stage=radar_ingest timed out after %.0fs; no radar feed items", FEEDS_BUDGET)
        return []
    log.info(
        "stage=radar_ingest feeds=%d feeds_failed=%d entries=%d",
        len(cfg.feeds),
        failed,
        len(entries),
    )
    return entries


def _clean_urls(entries: list[Entry]) -> None:
    """Existing URL cleanup; offline canonicalization for anything unresolved."""
    todo = [e for e in entries if not e.url_hash]
    if not todo:
        return
    try:
        asyncio.run(
            asyncio.wait_for(dedupe.resolve_redirects(todo, ingest.USER_AGENT), REDIRECT_BUDGET)
        )
    except TimeoutError:
        log.warning("stage=radar redirect resolution timed out; using raw URLs")
    dedupe.finalize_urls([e for e in todo if not e.url_hash])


def _digest_refs(digest: DigestResponse, kept: list[Story]) -> tuple[set[str], list[str]]:
    """URL hashes and titles of everything in today's main digest."""
    urls: set[str] = set()
    titles: list[str] = []
    for section in digest.sections:
        for story in section.stories:
            urls.add(story.url)
            urls.update(story.related_urls)
            titles.append(story.headline)
    hashes = {dedupe.url_hash(dedupe.canonicalize(u)) for u in urls}
    for story in kept:
        members = [story.entry, *story.related]
        if any(e.url_hash in hashes or (e.canonical_url or e.raw_url) in urls for e in members):
            for e in members:
                if e.url_hash:
                    hashes.add(e.url_hash)
                titles.append(e.title)
    return hashes, titles


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)
    ).fetchone()
    return row is not None


def _past_picks(conn: sqlite3.Connection) -> tuple[set[str], list[str]]:
    if not _table_exists(conn, "radar_sent"):
        return set(), []
    rows = conn.execute("SELECT url_hash, title FROM radar_sent").fetchall()
    return {r[0] for r in rows}, [r[1] for r in rows if r[1]]


def _seen_titles(conn: sqlite3.Connection, now: datetime) -> list[str]:
    if not _table_exists(conn, "seen"):
        return []
    since = (now - timedelta(days=SEEN_TITLE_DAYS)).isoformat()
    rows = conn.execute("SELECT title FROM seen WHERE title <> '' AND first_seen >= ?", (since,))
    return [r[0] for r in rows if r[0]]


def _similar_to_any(vecs: np.ndarray, ref_titles: list[str], threshold: float) -> np.ndarray:
    """Same rule as dedupe.cluster: cosine (dot of normalized vectors) >= threshold."""
    if not ref_titles:
        return np.zeros(len(vecs), dtype=bool)
    ref_vecs = embeddings.embed(ref_titles)
    return (np.asarray(vecs) @ np.asarray(ref_vecs).T >= threshold).any(axis=1)


def _rank_score(entry: Entry, hits: int, now: datetime, lookback_hours: int) -> float:
    age_h = max(0.0, (now - entry.published).total_seconds() / 3600)
    recency = 1.0 - 0.5 * min(age_h / lookback_hours, 1.0)
    return min(hits, 5) * entry.weight * recency


def _entry_text(entry: Entry) -> str:
    return f"{plain(entry.title)}. {plain(entry.feed_summary)}"


def select_candidates(
    pool: list[Entry],
    cfg: RadarConfig,
    conn: sqlite3.Connection,
    digest: DigestResponse,
    kept: list[Story],
    threshold: float,
    now: datetime,
) -> list[Candidate]:
    cutoff = now - timedelta(hours=cfg.lookback_hours)
    dated = [
        e
        for e in pool
        if e.published is not None
        and e.published >= cutoff
        and e.raw_url.lower().startswith(("http://", "https://"))
    ]
    matched = [e for e in dated if keyword_hits(_entry_text(e))]
    log.info("stage=radar_filter pool=%d dated=%d keyword=%d", len(pool), len(dated), len(matched))
    if not matched:
        return []

    _clean_urls(matched)
    digest_hashes, digest_titles = _digest_refs(digest, kept)
    past_hashes, past_titles = _past_picks(conn)

    # URL level: in-list duplicates and seen history (existing filter_new), then
    # today's digest and past radar picks.
    fresh = [
        e
        for e in dedupe.filter_new(matched, conn)
        if e.url_hash not in digest_hashes and e.url_hash not in past_hashes
    ]
    if not fresh:
        log.info("stage=radar_dedupe candidates=0")
        return []

    # Title level, at the main dedupe threshold.
    vecs = embeddings.embed([e.title for e in fresh])
    refs = digest_titles + past_titles + _seen_titles(conn, now)
    blocked = _similar_to_any(vecs, refs, threshold)
    keep = [i for i in range(len(fresh)) if not blocked[i]]
    fresh, vecs = [fresh[i] for i in keep], np.asarray(vecs)[keep]
    reps = [s.entry for s in dedupe.cluster(fresh, vecs, threshold=threshold)] if fresh else []
    log.info(
        "stage=radar_dedupe url_ok=%d title_blocked=%d candidates=%d",
        len(blocked),
        int(np.sum(blocked)),
        len(reps),
    )

    scored = []
    for e in reps:
        hits = keyword_hits(_entry_text(e))
        scored.append((_rank_score(e, hits, now, cfg.lookback_hours), hits, e))
    scored.sort(key=lambda t: (-t[0], t[2].title))
    return [
        Candidate(
            id=i + 1,
            entry=e,
            hits=hits,
            rank_score=score,
            text=plain(e.feed_summary, SNIPPET_WORDS),
        )
        for i, (score, hits, e) in enumerate(scored[:MAX_CANDIDATES])
    ]


# ---------------------------------------------------------------- LLM

SYSTEM_PROMPT = """\
You score candidate articles for "Radar Watch", a short highlighted section of an
email digest. Candidates are provided as JSON in the user message.

Relevance brief:

Readers are RF and analog chip engineers following mid-tier radar: compact,
electronically scanned radar that sits between automotive chips and large
military systems. It typically detects drones, birds, people, vehicles or small
boats at about 1 to 10 km, often in X, Ku or K band.

Score 9 to 10: directly about a mid-tier radar product, company, price,
contract, funding round or acquisition; or a technical advance that clearly
applies to one.

Score 7 to 8: enabling technology or market rules. Beamformer chips, GaN or GaAs
front ends for radar, low-cost phased arrays, digital beamforming, drone versus
bird classification, radar signal processing on FPGA or RFSoC, spectrum or
counter-drone rules affecting radar, counter-drone contracts that include radar.

Score 0 to 4: automotive-only radar, weather radar, satellite or SAR imaging,
fighter or missile defense radar, jammers, lasers or interceptors with no radar
angle, general drone or war news, "market to reach $X billion" press releases,
sponsored posts, and any use of "radar" as a figure of speech.

Companies to watch: Echodyne, MatrixSpace, Robin Radar, Fortem, Chaos Industries,
Spotter Global, Navtech Radar, Blighter, Numerica, Weibel, Hensoldt Spexer,
Gallium Defense. Qorvo, Analog Devices and Renesas count only for radar or
phased array parts.

Use only facts in the candidate text. Plain language, no hype, no emojis,
no em dashes.

Output rules:
- Return exactly one item per candidate, with the candidate's id.
- score: an integer from 0 to 10, following the brief.
- type: "Business" (products, companies, prices, contracts, funding, acquisitions,
  rules) or "Technical" (engineering advances, research, design techniques).
- summary: one sentence on what happened, in your own words.
- why_it_matters: one sentence on why it matters to an RF or analog chip engineer
  following mid-tier radar.
- Never reproduce article text. Any direct quotation must be under 15 words.
"""


def build_user_prompt(candidates: list[Candidate]) -> str:
    payload = [
        {
            "id": c.id,
            "title": plain(c.entry.title),
            "source": c.entry.source,
            "published": c.entry.published.isoformat() if c.entry.published else None,
            "text": c.text,
        }
        for c in candidates
    ]
    return f"Candidates (JSON):\n{json.dumps(payload, indent=1)}"


def judge(candidates: list[Candidate], api_key: str) -> list[RadarJudgment]:
    """One call with the existing client and model; no retry (time budget).
    Anything malformed raises, which means no radar section."""
    client = anthropic.Anthropic(api_key=api_key, timeout=LLM_TIMEOUT, max_retries=0)
    response = client.messages.parse(
        model=summarize.MODEL,
        max_tokens=LLM_MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": build_user_prompt(candidates)}],
        output_format=RadarJudgments,
    )
    if response.stop_reason == "refusal":
        raise RadarError("model refused the request")
    if response.parsed_output is None:
        raise RadarError(f"no parsed output (stop_reason={response.stop_reason})")
    log.info(
        "stage=radar_llm ok input_tokens=%s output_tokens=%s",
        response.usage.input_tokens,
        response.usage.output_tokens,
    )
    return response.parsed_output.items


def choose(
    candidates: list[Candidate],
    judgments: list[RadarJudgment],
    max_items: int = 2,
    min_score: int = 7,
) -> list[RadarPick]:
    """Top scorers >= min_score, preferring a Business/Technical mix. Never pads."""
    by_id = {c.id: c for c in candidates}
    valid: list[tuple[RadarJudgment, str]] = []
    used: set[int] = set()
    for j in judgments:
        kind = j.type.strip().capitalize()
        if j.id not in by_id or j.id in used or kind not in TYPES or not 0 <= j.score <= 10:
            continue
        if not j.summary.strip() or not j.why_it_matters.strip():
            continue
        used.add(j.id)
        valid.append((j, kind))

    qualified = sorted(
        (jk for jk in valid if jk[0].score >= min_score), key=lambda jk: (-jk[0].score, jk[0].id)
    )
    chosen: list[tuple[RadarJudgment, str]] = []
    while qualified and len(chosen) < max_items:
        kinds = {k for _, k in chosen}
        nxt = next((jk for jk in qualified if jk[1] not in kinds), qualified[0])
        chosen.append(nxt)
        qualified.remove(nxt)

    picks = []
    for j, kind in chosen:
        e = by_id[j.id].entry
        picks.append(
            RadarPick(
                title=render.scrub(plain(e.title)),
                url=e.canonical_url or e.raw_url,
                source=e.source,
                type=kind,
                score=j.score,
                summary=render.scrub(plain(j.summary)),
                why_it_matters=render.scrub(plain(j.why_it_matters)),
                url_hash=e.url_hash,
                canonical_url=e.canonical_url,
            )
        )
    return picks


# ---------------------------------------------------------------- orchestration


def run(
    *,
    settings: Settings,
    conn: sqlite3.Connection,
    fresh: list[Entry],
    kept: list[Story],
    digest: DigestResponse,
    use_llm: bool = True,
    config_path: Path | None = None,
    now: datetime | None = None,
) -> list[RadarPick]:
    """Select 0 to max_items picks. Reads main pipeline data, never mutates it."""
    now = now or datetime.now(UTC)
    cfg = load_config(config_path)
    if not cfg.enabled or cfg.max_items < 1:
        log.info("stage=radar disabled in config")
        return []

    pool = fetch(cfg) + [e.model_copy() for e in fresh]
    candidates = select_candidates(pool, cfg, conn, digest, kept, settings.dedupe_threshold, now)
    for c in candidates:
        log.info(
            "radar candidate id=%d hits=%d rank=%.2f source=%r title=%r",
            c.id,
            c.hits,
            c.rank_score,
            c.entry.source,
            c.entry.title,
        )
    if not candidates:
        return []
    if not use_llm:
        log.info("stage=radar_llm skipped (--no-llm)")
        return []
    if not settings.anthropic_api_key:
        log.info("stage=radar_llm skipped (ANTHROPIC_API_KEY unset)")
        return []

    judgments = judge(candidates, settings.anthropic_api_key)
    for j in judgments:
        log.info("radar judgment id=%d score=%d type=%s", j.id, j.score, j.type)
    picks = choose(candidates, judgments, cfg.max_items, cfg.min_score)
    for p in picks:
        log.info(
            "radar pick score=%d type=%s source=%r title=%r", p.score, p.type, p.source, p.title
        )
    return picks


# ---------------------------------------------------------------- render

_env = Environment(
    loader=FileSystemLoader(render.TEMPLATE_DIR),
    autoescape=lambda name: bool(name) and name.endswith("html.j2"),
    trim_blocks=True,
    lstrip_blocks=True,
    undefined=StrictUndefined,
)


def render_block(picks: list[RadarPick]) -> tuple[str, str]:
    """Finished, escaped HTML and plain text for the Radar Watch block."""
    return (
        _env.get_template("radar.html.j2").render(picks=picks),
        _env.get_template("radar.txt.j2").render(picks=picks),
    )


def apply(html: str, text: str, picks: list[RadarPick], digest: DigestResponse) -> tuple[str, str]:
    """Insert the block above the first main section. No picks: inputs returned as is."""
    if not picks:
        return html, text
    block_html, block_text = render_block(picks)

    i = html.find(HTML_ANCHOR)
    if i < 0:
        raise RadarError("first section marker not found in HTML")
    line_start = html.rfind("\n", 0, i) + 1

    lede = render.clean_digest(digest).lede
    j = text.find(lede + "\n\n") if lede else -1
    if j < 0:
        raise RadarError("lede not found in plain text")
    k = j + len(lede) + 2

    return (
        html[:line_start] + block_html + html[line_start:],
        text[:k] + block_text + text[k:],
    )


# ---------------------------------------------------------------- history


def record_sent(conn: sqlite3.Connection, picks: list[RadarPick], run_date: str) -> None:
    """Call only after a real send succeeded and main state writes finished."""
    conn.executescript(RADAR_SCHEMA)
    now = datetime.now(UTC).isoformat()
    conn.executemany(
        "INSERT OR IGNORE INTO radar_sent"
        " (url_hash, canonical_url, title, source, type, score, run_date, sent_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (p.url_hash, p.canonical_url, p.title, p.source, p.type, p.score, run_date, now)
            for p in picks
        ],
    )
    conn.commit()
