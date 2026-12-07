"""Radar Watch: the digest must behave exactly as before, with or without radar.

Network, embeddings and both LLM calls are mocked. Baselines in
tests/fixtures/baseline/ were rendered by the pipeline BEFORE radar existed
(fixture LLM response, run_date 2026-08-10), so byte-for-byte comparisons
prove an empty radar leaves the email untouched.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import sys
import time
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path
from types import SimpleNamespace
from xml.sax.saxutils import escape

import httpx
import pytest
from jinja2 import DictLoader, Environment, StrictUndefined

import digest as digest_pkg
import digest.__main__ as cli
from digest import dedupe, radar, state
from digest.config import Settings
from digest.models import Entry, Feed, Story
from digest.summarize import load_fixture_response
from tests.test_e2e import E2E_FEED_URL, fake_embed
from tests.test_e2e import handler as e2e_handler

FIXTURES = Path(__file__).parent / "fixtures"
BASELINE = FIXTURES / "baseline"
RADAR_FEED_URL = "https://radar.test/feed"
RADAR_FEED_2_URL = "https://radar.test/feed2"
RUN_DATE = "2026-08-10"
DIGEST = load_fixture_response(FIXTURES / "llm_response.json")


class FixedDatetime(datetime):
    @classmethod
    def now(cls, tz=None):
        return datetime(2026, 8, 10, 12, 0, tzinfo=UTC)


# ------------------------------------------------------------------ fakes


def rss(items) -> bytes:
    """items: (title, link, summary, hours_ago or None)."""
    now = datetime.now(UTC)
    parts = []
    for title, link, summary, hours_ago in items:
        date = (
            f"<pubDate>{format_datetime(now - timedelta(hours=hours_ago))}</pubDate>"
            if hours_ago is not None
            else ""
        )
        parts.append(
            f"<item><title>{escape(title)}</title><link>{escape(link)}</link>"
            f"<description>{escape(summary)}</description>{date}</item>"
        )
    return (
        '<?xml version="1.0"?><rss version="2.0"><channel><title>Radar</title>'
        f"<link>https://radar.test</link>{''.join(parts)}</channel></rss>"
    ).encode()


STRONG = [
    ("Echodyne wins Army contract for counter-drone radar", "https://radar.test/a/1", 2),
    ("MatrixSpace raises Series B for compact radar nodes", "https://radar.test/a/2", 3),
    ("Robin Radar ships new bird and drone tracker", "https://radar.test/a/3", 4),
    ("Fortem adds AESA panel to DroneHunter", "https://radar.test/a/4", 5),
    ("GaN beamformer chip targets low-cost phased array radar", "https://radar.test/a/5", 6),
]


def strong_items():
    return [(t, u, f"{t}. Details about the radar.", h) for t, u, h in STRONG]


class FakeLLM:
    """Stands in for anthropic.Anthropic in radar.judge.

    verdicts maps candidate title -> (score, type). Titles not listed score 2.
    Set .error to raise, .parsed_none to return no parsed output.
    """

    def __init__(self, verdicts=None, error=None, parsed_none=False):
        self.verdicts = verdicts or {}
        self.error = error
        self.parsed_none = parsed_none
        self.init_kwargs = []
        self.prompts = []
        self.messages = SimpleNamespace(parse=self._parse)

    def factory(self, **kwargs):
        self.init_kwargs.append(kwargs)
        return self

    def candidate_titles(self) -> list[str]:
        return [c["title"] for c in self._candidates(self.prompts[-1])] if self.prompts else []

    @staticmethod
    def _candidates(prompt: str) -> list[dict]:
        return json.loads(prompt.split("\n", 1)[1])

    def _parse(self, **kwargs):
        prompt = kwargs["messages"][0]["content"]
        self.prompts.append(prompt)
        if self.error:
            raise self.error
        items = []
        for c in self._candidates(prompt):
            score, kind = self.verdicts.get(c["title"], (2, "Business"))
            items.append(
                radar.RadarJudgment(
                    id=c["id"],
                    score=score,
                    type=kind,
                    summary=f"LLM summary for {c['id']}.",
                    why_it_matters=f"LLM why for {c['id']}.",
                )
            )
        return SimpleNamespace(
            parsed_output=None if self.parsed_none else radar.RadarJudgments(items=items),
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=1, output_tokens=1),
        )


# ------------------------------------------------------------------ harness


class Harness:
    def __init__(self, tmp_path: Path, monkeypatch):
        self.tmp = tmp_path
        self.mp = monkeypatch
        self.radar_items = strong_items()
        self.radar_status = 200
        self.radar_delay = 0.0
        self.requested: list[str] = []
        self.llm = FakeLLM()
        self.sent: list[dict] = []
        self.config = {"enabled": True, "max_items": 2, "lookback_hours": 72, "min_score": 7}
        self.feeds = [{"name": "Radar Test Feed", "url": RADAR_FEED_URL, "weight": 1.2}]

        real_client = httpx.AsyncClient

        async def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            self.requested.append(url)
            if request.url.host == "radar.test" and request.method == "GET":
                if self.radar_delay:
                    await asyncio.sleep(self.radar_delay)
                if self.radar_status != 200:
                    return httpx.Response(self.radar_status)
                if url in (RADAR_FEED_URL, RADAR_FEED_2_URL):
                    return httpx.Response(200, content=rss(self.radar_items))
                return httpx.Response(404)
            return e2e_handler(request)

        monkeypatch.setattr(
            httpx,
            "AsyncClient",
            lambda **kw: real_client(**{**kw, "transport": httpx.MockTransport(handler)}),
        )
        monkeypatch.setattr("digest.embeddings.embed", fake_embed)
        monkeypatch.setattr(cli, "OUT_DIR", tmp_path / "out")
        monkeypatch.setattr(cli, "datetime", FixedDatetime)
        monkeypatch.setattr(cli.feedback, "fetch_feedback", lambda *a, **k: {})
        # Main LLM: the canned fixture (so radar's own LLM path still runs).
        monkeypatch.setattr(
            cli.summarize, "summarize", lambda *a, **k: DIGEST.model_copy(deep=True)
        )
        monkeypatch.setattr(radar.anthropic, "Anthropic", lambda **kw: self.llm.factory(**kw))
        monkeypatch.setattr(cli.send, "send_digest", lambda **kw: self.sent.append(kw))
        self.config_path = tmp_path / "radar.yaml"
        monkeypatch.setattr(radar, "CONFIG_PATH", self.config_path)
        self.db_path = tmp_path / "digest.db"

    def settings(self, feedback=False, send=False) -> Settings:
        extra: dict = {"recipients": []}
        if feedback:
            extra.update(feedback_worker_url="https://fb.test", feedback_hmac_secret="s3cret")
        if send:
            extra.update(resend_api_key="rk", recipients=["a@example.com"])
        return Settings(
            feeds=[Feed(url=E2E_FEED_URL, name="E2E Chip Feed", weight=1.0)],
            interests="semiconductors, analog design, AI hardware, EDA",
            db_path=self.db_path,
            anthropic_api_key="k",
            **extra,
        )

    def run(self, argv=(), feedback=False, send=False) -> int:
        import yaml

        self.config_path.write_text(yaml.safe_dump({**self.config, "feeds": self.feeds}))
        settings = self.settings(feedback=feedback, send=send)
        self.mp.setattr(cli, "load_settings", lambda: settings)
        return cli.main(list(argv))

    def output(self, send=False) -> tuple[str, str]:
        if send:
            return self.sent[-1]["html"], self.sent[-1]["text"]
        out = self.tmp / "out"
        return (out / "preview.html").read_text(), (out / "preview.txt").read_text()

    def conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)


@pytest.fixture
def h(tmp_path, monkeypatch) -> Harness:
    return Harness(tmp_path, monkeypatch)


def baseline(feedback=False) -> tuple[str, str]:
    name = "digest_feedback" if feedback else "digest"
    return (BASELINE / f"{name}.html").read_text(), (BASELINE / f"{name}.txt").read_text()


def strip_radar(html: str, text: str) -> tuple[str, str]:
    """Remove the inserted block, to compare the rest against the baseline."""
    hs = html.index("        <!-- ============ RADAR WATCH")
    he = html.index("        <!-- ============ SECTION:")
    ts = text.index("RADAR WATCH\n")
    te = text.index(DIGEST.sections[0].title.upper() + "\n")
    return html[:hs] + html[he:], text[:ts] + text[te:]


# ------------------------------------------------------------------ 1. byte-for-byte


@pytest.mark.parametrize("feedback", [False, True])
@pytest.mark.parametrize("scenario", ["disabled", "feeds_down", "all_weak", "no_llm_flag"])
def test_empty_radar_is_byte_identical_to_baseline(h, feedback, scenario):
    argv = ()
    if scenario == "disabled":
        h.config["enabled"] = False
    elif scenario == "feeds_down":
        h.radar_status = 503
    elif scenario == "all_weak":
        h.llm.verdicts = {t: (6, "Business") for t, _, _ in STRONG}
    elif scenario == "no_llm_flag":
        argv = ("--no-llm",)

    assert h.run(argv, feedback=feedback) == cli.EXIT_OK
    html, text = h.output()
    base_html, base_text = baseline(feedback)
    assert html.encode() == base_html.encode()
    assert text.encode() == base_text.encode()
    assert "Radar Watch" not in html


def test_baseline_still_matches_plain_render():
    """Guards the baseline itself: same fixture, same date, current render()."""
    from digest.render import render

    html, text = render(DIGEST, RUN_DATE)
    assert (html, text) == baseline(False)


# ------------------------------------------------------------------ 2. main stories untouched


def test_main_stories_identical_with_radar_on_and_off(h, monkeypatch):
    captured: dict[str, list] = {}
    real_enrich = cli.enrich.enrich
    real_render = cli.render.render

    async def spy_enrich(stories, *a, **k):
        captured.setdefault("kept", []).append([(s.entry.title, s.score) for s in stories])
        return await real_enrich(stories, *a, **k)

    def spy_render(digest, *a, **k):
        captured.setdefault("digest", []).append(digest.model_dump())
        return real_render(digest, *a, **k)

    monkeypatch.setattr(cli.enrich, "enrich", spy_enrich)
    monkeypatch.setattr(cli.render, "render", spy_render)

    h.config["enabled"] = False
    assert h.run() == cli.EXIT_OK
    off_html, off_text = h.output()

    h.config["enabled"] = True
    h.llm.verdicts = {STRONG[0][0]: (9, "Business"), STRONG[4][0]: (8, "Technical")}
    assert h.run() == cli.EXIT_OK
    on_html, on_text = h.output()

    assert captured["kept"][0] == captured["kept"][1]
    assert captured["digest"][0] == captured["digest"][1]
    assert "Radar Watch" in on_html and "RADAR WATCH" in on_text
    assert strip_radar(on_html, on_text) == (off_html, off_text)
    # Radar sits directly above the first existing section.
    assert on_html.index("RADAR WATCH") < on_html.index("SECTION: " + DIGEST.sections[0].title)
    assert on_html.index("Today in brief") < on_html.index("RADAR WATCH")


def test_main_entries_not_mutated_and_seen_unchanged(h, monkeypatch):
    """fresh entries handed to mark_seen are exactly what dedupe produced."""
    snapshots: list[list[dict]] = []
    real_filter_new = dedupe.filter_new
    marked: list[list[dict]] = []

    def spy_filter_new(entries, conn):
        out = real_filter_new(entries, conn)
        if not snapshots:  # first call is the main pipeline's
            snapshots.append([e.model_dump() for e in out])
        return out

    real_mark_seen = state.mark_seen

    def spy_mark_seen(conn, entries):
        marked.append([e.model_dump() for e in entries])
        return real_mark_seen(conn, entries)

    monkeypatch.setattr(dedupe, "filter_new", spy_filter_new)
    monkeypatch.setattr(cli.state, "mark_seen", spy_mark_seen)
    h.llm.verdicts = {STRONG[0][0]: (9, "Business")}
    assert h.run(send=True) == cli.EXIT_OK
    assert marked == snapshots
    # Radar feed items are not main items: they never enter the seen table.
    seen_urls = {r[0] for r in h.conn().execute("SELECT canonical_url FROM seen")}
    assert not any("radar.test" in u for u in seen_urls)


# ------------------------------------------------------- 3. failures never break the digest


def _break_import(h):
    h.mp.delattr(digest_pkg, "radar", raising=False)
    h.mp.setitem(sys.modules, "digest.radar", None)


def _break_config(h):
    h.mp.setattr(radar, "load_config", lambda *a, **k: (_ for _ in ()).throw(ValueError("bad")))


def _break_fetch(h):
    h.mp.setattr(radar, "fetch", lambda cfg: (_ for _ in ()).throw(RuntimeError("fetch boom")))


def _break_select(h):
    h.mp.setattr(radar, "select_candidates", lambda *a, **k: (_ for _ in ()).throw(KeyError("x")))


def _break_embed(h):
    calls = {"n": 0}

    def flaky(texts):  # main pipeline embeds 3 times first; radar's calls then fail
        calls["n"] += 1
        if calls["n"] > 3:
            raise OSError("model gone")
        return fake_embed(texts)

    h.mp.setattr("digest.embeddings.embed", flaky)


def _break_llm_error(h):
    h.llm.error = RuntimeError("API down")


def _break_llm_timeout(h):
    h.llm.error = httpx.ReadTimeout("timed out")


def _break_llm_invalid_json(h):
    h.llm.error = ValueError("Invalid JSON: expected value at line 1 column 1")


def _break_llm_parsed_none(h):
    h.llm.parsed_none = True


def _break_render(h):
    h.mp.setattr(radar, "render_block", lambda picks: (_ for _ in ()).throw(RuntimeError("tpl")))


def _break_template(h):
    h.mp.setattr(
        radar,
        "_env",
        Environment(
            loader=DictLoader({"radar.html.j2": "{{ picks.nope.deeper }}", "radar.txt.j2": ""}),
            undefined=StrictUndefined,
        ),
    )


def _break_anchor(h):
    h.mp.setattr(radar, "HTML_ANCHOR", "<!-- not in the template -->")


@pytest.mark.parametrize(
    "breaker",
    [
        _break_import,
        _break_config,
        _break_fetch,
        _break_select,
        _break_embed,
        _break_llm_error,
        _break_llm_timeout,
        _break_llm_invalid_json,
        _break_llm_parsed_none,
        _break_render,
        _break_template,
        _break_anchor,
    ],
)
def test_radar_errors_never_break_the_digest(h, breaker):
    h.llm.verdicts = {t: (9, "Business") for t, _, _ in STRONG}
    breaker(h)
    assert h.run() == cli.EXIT_OK
    html, text = h.output()
    assert (html, text) == baseline(False)


def test_history_error_never_breaks_a_real_send(h):
    h.llm.verdicts = {STRONG[0][0]: (9, "Business")}
    h.mp.setattr(
        radar, "record_sent", lambda *a, **k: (_ for _ in ()).throw(sqlite3.OperationalError("x"))
    )
    assert h.run(send=True) == cli.EXIT_OK
    assert len(h.sent) == 1 and "Radar Watch" in h.sent[0]["html"]
    conn = h.conn()
    assert conn.execute("SELECT status FROM runs").fetchone()[0] == "sent"
    assert conn.execute("SELECT COUNT(*) FROM seen").fetchone()[0] > 0


def test_radar_feed_failures_do_not_count_toward_main_feed_check(h):
    # Three radar feeds all failing would push the main ratio over 40% if counted.
    h.feeds = [
        {"name": f"Radar {i}", "url": f"https://radar.test/missing{i}", "weight": 1.0}
        for i in range(3)
    ]
    assert h.run() == cli.EXIT_OK


def test_slow_radar_feeds_hit_the_time_budget(h):
    h.mp.setattr(radar, "FEEDS_BUDGET", 0.3)
    h.radar_delay = 5.0
    start = time.monotonic()
    assert h.run() == cli.EXIT_OK
    assert time.monotonic() - start < 4.0
    assert h.output() == baseline(False)


def test_llm_client_has_timeout_and_no_retries(h):
    h.llm.verdicts = {STRONG[0][0]: (9, "Business")}
    assert h.run() == cli.EXIT_OK
    kwargs = h.llm.init_kwargs[0]
    assert kwargs["timeout"] == radar.LLM_TIMEOUT <= 30
    assert kwargs["max_retries"] == 0
    assert radar.FEEDS_BUDGET + radar.REDIRECT_BUDGET + radar.LLM_TIMEOUT <= 60


# ------------------------------------------------------------------ 4. no section


def test_all_radar_feeds_down_gives_no_section(h):
    h.feeds = [
        {"name": "A", "url": RADAR_FEED_URL, "weight": 1.0},
        {"name": "B", "url": RADAR_FEED_2_URL, "weight": 1.0},
    ]
    h.radar_status = 500
    assert h.run() == cli.EXIT_OK
    assert h.output() == baseline(False)
    assert h.llm.prompts == []  # nothing worth asking about


def test_disabled_gives_no_section_and_no_fetch(h):
    h.config["enabled"] = False
    assert h.run() == cli.EXIT_OK
    assert h.output() == baseline(False)
    assert not any("radar.test" in u for u in h.requested)
    assert h.llm.prompts == []


# ------------------------------------------------------------------ 5. selection


def test_five_strong_candidates_give_exactly_two(h):
    h.llm.verdicts = {
        STRONG[0][0]: (10, "Business"),
        STRONG[1][0]: (9, "Business"),
        STRONG[2][0]: (9, "Business"),
        STRONG[3][0]: (8, "Business"),
        STRONG[4][0]: (7, "Technical"),
    }
    assert h.run() == cli.EXIT_OK
    html, text = h.output()
    assert html.count("Why it matters") == sum(len(s.stories) for s in DIGEST.sections) + 2
    # Best overall, plus the best of the other type (mix preferred over a second 9).
    assert STRONG[0][0] in html and STRONG[4][0] in html
    assert STRONG[1][0] not in html
    assert "Business" in text and "Technical" in text


def test_no_strong_candidates_gives_no_section(h):
    h.llm.verdicts = {t: (6, "Technical") for t, _, _ in STRONG}
    assert h.run() == cli.EXIT_OK
    assert h.output() == baseline(False)


def test_one_qualifier_shows_one_never_pads(h):
    h.llm.verdicts = {STRONG[2][0]: (7, "Business")}
    assert h.run() == cli.EXIT_OK
    html, _ = h.output()
    assert "Radar Watch" in html
    assert STRONG[2][0] in html
    assert sum(t in html for t, _, _ in STRONG) == 1


def test_title_source_link_come_from_feed_not_llm(h):
    h.llm.verdicts = {STRONG[0][0]: (9, "Business")}
    assert h.run() == cli.EXIT_OK
    html, text = h.output()
    assert STRONG[0][0] in html
    assert 'href="https://radar.test/a/1"' in html
    assert "Radar Test Feed" in html
    assert "Read at Radar Test Feed: https://radar.test/a/1" in text
    assert "LLM summary for" in html  # summary and why come from the LLM


def test_at_most_twelve_candidates_reach_the_llm(h):
    h.radar_items = [
        (f"Radar item number {i}", f"https://radar.test/many/{i}", "radar", 1) for i in range(20)
    ]
    assert h.run() == cli.EXIT_OK
    assert len(h.llm.candidate_titles()) == 12


def test_choose_rules():
    def cand(i):
        return radar.Candidate(
            id=i,
            entry=Entry(title=f"T{i}", raw_url=f"https://x.test/{i}", source="S"),
            hits=1,
            rank_score=1.0,
            text="",
        )

    def j(i, score, kind="Business"):
        return radar.RadarJudgment(id=i, score=score, type=kind, summary="s", why_it_matters="w")

    cands = [cand(i) for i in range(1, 6)]
    # Unknown ids, duplicates, bad types and out-of-range scores are ignored.
    picks = radar.choose(
        cands,
        [j(99, 10), j(1, 11), j(2, 9, "Opinion"), j(3, 8), j(3, 10), j(4, 7, "technical")],
    )
    assert [(p.title, p.type) for p in picks] == [("T3", "Business"), ("T4", "Technical")]
    assert radar.choose(cands, [j(1, 6), j(2, 0)]) == []
    assert len(radar.choose(cands, [j(i, 9) for i in range(1, 6)])) == 2


# ------------------------------------------------------------------ 6. never repeat


def test_digest_seen_and_past_picks_never_appear(h):
    digest_story = DIGEST.sections[0].stories[0]
    h.radar_items = [
        # Same URL as a story in today's digest (tracking param stripped by cleanup).
        ("Radar angle on the TSMC node", digest_story.url + "?utm_source=rss", "radar", 1),
        # Same headline as today's digest, different URL: caught by similarity.
        (digest_story.headline, "https://radar.test/dup-title", "phased array radar", 1),
        # URL already in the main seen history.
        ("Old radar story", "https://radar.test/seen-url", "radar", 1),
        # Title already in seen history, different URL.
        ("Previously considered radar headline", "https://radar.test/new-url", "radar", 1),
        # Past radar pick.
        ("Echodyne radar we already sent", "https://radar.test/past-pick", "radar", 1),
        # In-list duplicates: same URL twice, same title twice.
        ("Navtech Radar unveils new unit", "https://radar.test/ok-1", "radar", 1),
        ("Navtech Radar unveils new unit (copy)", "https://radar.test/ok-1/", "radar", 1),
        ("Blighter radar contract", "https://radar.test/ok-2", "radar", 1),
        ("Blighter radar contract", "https://radar.test/ok-2-mirror", "radar", 2),
    ]
    conn = state.connect(h.db_path)
    seen = [
        Entry(title="x", raw_url="https://radar.test/seen-url", source="Old"),
        Entry(
            title="Previously considered radar headline",
            raw_url="https://elsewhere.test/1",
            source="Old",
        ),
    ]
    dedupe.finalize_urls(seen)
    state.mark_seen(conn, seen)
    past = Entry(title="unrelated", raw_url="https://radar.test/past-pick", source="R")
    dedupe.finalize_urls([past])
    radar.record_sent(
        conn,
        [
            radar.RadarPick(
                title=past.title,
                url=past.canonical_url,
                source="R",
                type="Business",
                score=9,
                summary="s",
                why_it_matters="w",
                url_hash=past.url_hash,
                canonical_url=past.canonical_url,
            )
        ],
        "2026-08-06",
    )
    conn.close()

    h.llm.verdicts = {t: (10, "Business") for t, *_ in h.radar_items}
    assert h.run() == cli.EXIT_OK
    assert sorted(h.llm.candidate_titles()) == [
        "Blighter radar contract",
        "Navtech Radar unveils new unit",
    ]


def test_sent_picks_are_recorded_and_not_repeated(h):
    h.llm.verdicts = {STRONG[0][0]: (9, "Business")}
    assert h.run(send=True) == cli.EXIT_OK
    rows = h.conn().execute("SELECT title, source, type, run_date FROM radar_sent").fetchall()
    assert rows == [(STRONG[0][0], "Radar Test Feed", "Business", RUN_DATE)]

    # Next run (forced, same day) must not offer it again. Clear the main seen
    # table so the main digest has stories again; radar_sent alone must block it.
    conn = h.conn()
    conn.execute("DELETE FROM seen")
    conn.commit()
    conn.close()
    assert h.run(["--force"], send=True) == cli.EXIT_OK
    assert h.llm.candidate_titles()  # radar did run
    assert STRONG[0][0] not in h.llm.candidate_titles()
    assert STRONG[0][0] not in h.sent[-1]["html"]


def test_dry_run_records_nothing(h):
    h.llm.verdicts = {STRONG[0][0]: (9, "Business")}
    assert h.run() == cli.EXIT_OK
    assert "Radar Watch" in h.output()[0]
    tables = {r[0] for r in h.conn().execute("SELECT name FROM sqlite_master")}
    assert "radar_sent" not in tables


def test_digest_refs_cover_cluster_members():
    story_url = DIGEST.sections[0].stories[0].url
    rep = Entry(title="Rep title", raw_url=story_url, source="A")
    rel = Entry(title="Related outlet title", raw_url="https://other.test/x", source="B")
    dedupe.finalize_urls([rep, rel])
    hashes, titles = radar._digest_refs(DIGEST, [Story(entry=rep, related=[rel])])
    assert rel.url_hash in hashes
    assert {"Rep title", "Related outlet title"} <= set(titles)


# ------------------------------------------------------------------ 7. keywords


@pytest.mark.parametrize(
    "text",
    [
        "Startup flies under the radar with new GPU",
        "Chiplets are on everyone's radar this year",
        "Why RISC-V is on investors' radar",
        "Small fab slipped below the radar",
        "Analog design off the radar screen",
    ],
)
def test_radar_idioms_do_not_count(text):
    assert radar.keyword_hits(text) == 0


@pytest.mark.parametrize(
    "text",
    [
        "Compact X-band radar detects drones at 3 km",
        "New AESA panel for counter-UAS",
        "Low-cost phased-array tile",
        "Beamformer IC from Analog Devices",
        "Digital beamforming on RFSoC",
        "Micro-Doppler drone versus bird classification",
        "Echodyne raises funding",
        "Chaos Industries expands",
        "Drone shows up on X-band radar under test",
    ],
)
def test_radar_keywords_match(text):
    assert radar.keyword_hits(text) >= 1


def test_under_the_radar_headline_filtered_in_pipeline(h):
    h.radar_items = [
        ("Startup flies under the radar with new GPU", "https://radar.test/idiom", "GPUs.", 1),
        ("Robin Radar ships bird tracker", "https://radar.test/real", "Robin Radar news.", 1),
    ]
    assert h.run() == cli.EXIT_OK
    assert h.llm.candidate_titles() == ["Robin Radar ships bird tracker"]


def test_undated_and_old_items_dropped(h):
    h.radar_items = [
        ("Undated radar item", "https://radar.test/undated", "radar", None),
        ("Old radar item", "https://radar.test/old", "radar", 80),
        ("Fresh radar item", "https://radar.test/fresh", "radar", 1),
    ]
    assert h.run() == cli.EXIT_OK
    assert h.llm.candidate_titles() == ["Fresh radar item"]


def test_real_config_parses():
    cfg = radar.load_config(radar.ROOT / "config" / "radar.yaml")
    assert cfg.enabled and cfg.max_items == 2 and cfg.lookback_hours == 72 and cfg.min_score == 7
    assert len(cfg.feeds) == 7


def test_schema_accepted_by_sdk_transform():
    """The structured-output schema must survive the SDK's transform."""
    from anthropic.lib._parse._transform import transform_schema

    schema = transform_schema(radar.RadarJudgments.model_json_schema())
    assert "items" in json.dumps(schema)
