"""Response faithfulness and pre-execution relevance checker.

Two-stage verification pipeline:
1. Pre-execution relevance (`check_relevance`) — verifies that selected tools
   match the user's intent via tool descriptions before execution.
2. Post-execution faithfulness (`check_faithfulness`) — verifies that the AI's
   response accurately reflects tool outputs using per-tool deterministic
   extractors (numeric, temporal, exact with word boundaries and negation guards)
   with semantic similarity fallback for dynamic/unschematized MCP tools.
"""

from datetime import datetime, timedelta, timezone
import json
import logging
import re
from typing import Callable

from dateutil import parser as dtparser

from AI.embeddings import semantic_similarity
from AI.models.message import FaithfulnessResult, ToolExecutionRecord
from AI.tools import TOOL_SCHEMAS, Extractor

log = logging.getLogger("faithfulness")

SEMANTIC_THRESHOLD = 0.4
RELEVANCE_THRESHOLD = 0.25

# Default rounding tolerance allows natural LLM rounding (e.g., 11.4 -> 11)
DEFAULT_NUMERIC_ABS_TOL = 0.5
DEFAULT_NUMERIC_REL_TOL = 0.01

_NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")
_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# Extract candidate time/date phrases instead of feeding entire paragraphs to dateutil
_TEMPORAL_CANDIDATE_RE = re.compile(
    r"\b(?:"
    r"\d{4}-\d{2}-\d{2}(?:[T ]\d{1,2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:?\d{2})?)?"
    r"|\d{1,2}:\d{2}(?::\d{2})?\s*(?:[aApP]\.?[mM]\.?|UTC|GMT)?"
    r"|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?"
    r"|\d{1,2}(?:st|nd|rd|th)?\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?(?:,?\s+\d{4})?"
    r")\b",
    re.IGNORECASE,
)

_NEGATION_PREFIX_RE = re.compile(
    r"\b(?:no|not|never|without|zero|none|neither|nor|n't)\b\s+(?:\w+\s+){0,2}$",
    re.IGNORECASE,
)


def _check_numeric(
    value: str,
    ai_text: str,
    abs_tol: float = DEFAULT_NUMERIC_ABS_TOL,
    rel_tol: float = DEFAULT_NUMERIC_REL_TOL,
) -> bool:
    """Check if a numeric value appears in ai_text within rounding or percentage tolerance."""
    try:
        expected = float(value.replace(",", ""))
    except ValueError:
        return False

    # Support ratio-to-percentage representation (e.g., tool "0.84" -> response "84%")
    candidates = [expected]
    if 0.0 < abs(expected) < 1.0:
        candidates.append(expected * 100.0)

    for match in _NUM_RE.finditer(ai_text):
        try:
            found = float(match.group().replace(",", ""))
        except ValueError:
            continue

        for target in candidates:
            tol = max(abs_tol, abs(target) * rel_tol)
            if abs(found - target) <= tol:
                return True

    return False


def _to_utc_naive(dt: datetime) -> datetime:
    """Convert timezone-aware datetimes to UTC before stripping tzinfo."""
    if dt.tzinfo is not None and dt.tzinfo.utcoffset(dt) is not None:
        return dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def _check_temporal(value: str, ai_text: str) -> bool:
    """Check if a date or timestamp from tool output is faithfully represented in ai_text."""
    stripped_val = value.strip()
    is_date_only = bool(_DATE_ONLY_RE.match(stripped_val))

    try:
        expected_raw = dtparser.parse(stripped_val)
    except (ValueError, OverflowError):
        return False

    expected_utc = _to_utc_naive(expected_raw)

    # Extract localized temporal substrings rather than fuzzy-parsing the entire paragraph
    for match in _TEMPORAL_CANDIDATE_RE.finditer(ai_text):
        snippet = match.group().strip()
        try:
            parsed_raw = dtparser.parse(snippet, default=expected_raw)
            parsed_utc = _to_utc_naive(parsed_raw)
        except (ValueError, OverflowError):
            continue

        if is_date_only:
            if parsed_utc.date() == expected_utc.date():
                return True
        else:
            if abs(parsed_utc - expected_utc) <= timedelta(minutes=2):
                return True

    # Cross-platform fallback for explicit HH:MM (24h and 12h) strings
    if not is_date_only:
        hm_24 = expected_utc.strftime("%H:%M")
        hour_12 = expected_utc.hour % 12 or 12
        hm_12 = f"{hour_12}:{expected_utc.minute:02d}"
        if re.search(rf"\b(?:{re.escape(hm_24)}|{re.escape(hm_12)})\b", ai_text):
            return True

    return False


def _check_exact(value: str, ai_text: str) -> bool:
    """Case-insensitive whole-word match with basic negation awareness."""
    cleaned = value.strip()
    if not cleaned:
        return True

    pattern = re.compile(rf"\b{re.escape(cleaned)}\b", re.IGNORECASE)
    for match in pattern.finditer(ai_text):
        prefix = ai_text[max(0, match.start() - 32) : match.start()]
        if not _NEGATION_PREFIX_RE.search(prefix):
            return True

    return False


_CHECKERS: dict[str, Callable[[str, str], bool]] = {
    "exact": _check_exact,
    "numeric": _check_numeric,
    "temporal": _check_temporal,
}

# Structured list extraction — detects "  - name — details" patterns in tool output
_LIST_ITEM_RE = re.compile(
    r"^\s{1,4}-\s+(.+?)\s*(?:—|--|—)\s+",
    re.MULTILINE,
)
_LIST_COUNT_RE = re.compile(
    r"\((\d+)\s+(?:record|item|product|user|match|result)\(?s?\)?\)",
    re.IGNORECASE,
)
_LIST_FOUND_COUNT_RE = re.compile(
    r"(?:Found|Showing)\s+(\d+)\s+matching",
    re.IGNORECASE,
)

MAX_LIST_COMPLETENESS_ITEMS = 20


def _extract_list_items(tool_output: str) -> list[tuple[str, str]] | None:
    """Extract identifiers from structured list output for completeness checking.

    Returns None if the output doesn't have a recognisable list structure.
    For small lists (≤ MAX_LIST_COMPLETENESS_ITEMS), returns exact assertions
    for each item identifier so the faithfulness check can verify the LLM
    didn't silently drop entries.
    """
    items = _LIST_ITEM_RE.findall(tool_output)
    if not items:
        return None

    if len(items) > MAX_LIST_COMPLETENESS_ITEMS:
        return None

    assertions: list[tuple[str, str]] = []

    count_match = _LIST_COUNT_RE.search(tool_output) or _LIST_FOUND_COUNT_RE.search(tool_output)
    if count_match:
        assertions.append((count_match.group(1), "numeric"))

    for raw_id in items:
        name = raw_id.strip()
        # Strip trailing parentheticals like "(Room 7)" to get the core name
        core = re.sub(r"\s*\([^)]*\)\s*$", "", name).strip()
        if core and len(core) > 1:
            assertions.append((core, "exact"))

    return assertions if assertions else None


def _tda_follow_up(
    user_message: str,
    history: list | None,
    tool_descriptions: dict[str, str],
) -> bool:
    """Delegate to ContextManager's TDA clustering to detect follow-ups.

    Uses the full conversation history (no arbitrary window). The
    ContextManager builds a Rips complex, finds the natural clustering
    scale via the persistence diagram, and checks if the query falls
    within a tool-relevant cluster.
    """
    if not history:
        return False
    try:
        from AI.context import ContextManager
        ctx = ContextManager(session_id="relevance_check")
        return ctx.is_follow_up(user_message, history, tool_descriptions)
    except Exception as exc:
        log.warning("TDA follow-up check failed: %s", exc)
        return False


_PROMPT_LEAK_PATTERNS = [
    re.compile(r"\bTOOL:\s*\w+", re.IGNORECASE),
    re.compile(r"\bASK USER:", re.IGNORECASE),
    re.compile(r"\bEXTRACT:", re.IGNORECASE),
    re.compile(r"\bRESPOND:", re.IGNORECASE),
    re.compile(r"\bBRANCH:", re.IGNORECASE),
    re.compile(r"NOT FOUND\s*→", re.IGNORECASE),
    re.compile(r"FOUND\s*→", re.IGNORECASE),
    re.compile(r'"plan"\s*:\s*\['),
    re.compile(r'"instruction"\s*:'),
    re.compile(r'"workflow_steps"\s*:'),
    re.compile(r"Execute this plan step by step", re.IGNORECASE),
    re.compile(r"Do NOT skip steps or jump ahead", re.IGNORECASE),
    re.compile(r"For ASK USER steps", re.IGNORECASE),
    re.compile(r"For TOOL steps", re.IGNORECASE),
    re.compile(r"For EXTRACT steps", re.IGNORECASE),
]


def check_prompt_leak(text: str) -> list[str]:
    """Scan text for leaked internal plan/instruction patterns.

    Returns a list of matched pattern descriptions. Empty list means clean.
    """
    if not text:
        return []
    leaks = []
    for pattern in _PROMPT_LEAK_PATTERNS:
        match = pattern.search(text)
        if match:
            leaks.append(f"prompt_leak:{match.group()[:40]}")
    return leaks


def scrub_prompt_leak(text: str) -> str:
    """Remove leaked plan/instruction content from text meant for the user.

    For JSON tool results, strips internal fields. For free text, strips
    lines matching plan-step patterns.
    """
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            _internal = {"plan", "instruction", "instructions", "internal_plan", "workflow_steps"}
            redacted = {k: v for k, v in data.items() if k not in _internal}
            if len(redacted) < len(data):
                return json.dumps(redacted)
            return text
    except (json.JSONDecodeError, TypeError, ValueError):
        pass

    _line_pattern = re.compile(
        r"^[ \t]*\d*\.?\s*(?:TOOL|ASK USER|EXTRACT|RESPOND|BRANCH|END):.*$"
        r"|^[ \t]+(?:NOT FOUND|FOUND)\s*→.*$",
        re.MULTILINE,
    )
    cleaned = _line_pattern.sub("", text)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def check_relevance(
    user_message: str,
    tool_names: list[str],
    tool_descriptions: dict[str, str],
    allow_chained_helpers: bool = True,
    history: list | None = None,
) -> tuple[bool, list[str]]:
    """Verify selected tools against the user's question using tool descriptions.

    When `allow_chained_helpers` is True and multiple tools are invoked in a
    trajectory (e.g., `geocode` -> `weather_fetch`), relevance passes if at least
    the primary/terminal tool aligns with the user's question so intermediate
    lookup helpers are not falsely blocked.

    When `history` is provided and the direct similarity check fails, uses TDA
    persistent homology to detect if the message is a follow-up to a recent
    tool-relevant conversation cluster.
    """
    if not tool_names or not user_message or not user_message.strip():
        return True, []

    mismatches: list[str] = []
    relevant_count = 0
    max_score = 0.0

    for name in tool_names:
        desc = (tool_descriptions.get(name) or "").strip()
        if not desc:
            mismatches.append(f"tool '{name}' has no description — cannot verify relevance")
            continue

        desc_score = semantic_similarity(user_message, desc)
        name_score = semantic_similarity(user_message, name.replace("_", " "))
        score = max(desc_score, name_score)
        max_score = max(max_score, score)
        log.info(
            "relevance: '%s' vs tool '%s' -> %.3f (desc=%.3f, name=%.3f, threshold %.2f)",
            user_message[:60],
            name,
            score,
            desc_score,
            name_score,
            RELEVANCE_THRESHOLD,
        )
        if score >= RELEVANCE_THRESHOLD:
            relevant_count += 1
        else:
            mismatches.append(
                f"tool '{name}' ({desc[:60]}) not relevant to question "
                f"(similarity {score:.3f} < {RELEVANCE_THRESHOLD})"
            )

    if allow_chained_helpers and len(tool_names) > 1 and relevant_count >= 1:
        return True, []

    # Stage 2: TDA follow-up — if direct relevance failed but there's
    # conversation history, check if the query is topologically close to
    # a tool-relevant cluster. The TDA only considers tool-relevant
    # messages so off-topic queries won't match even with history.
    if mismatches and history:
        if _tda_follow_up(user_message, history, tool_descriptions):
            log.info("TDA context: follow-up detected for '%s', overriding relevance block", user_message[:40])
            return True, []

    return len(mismatches) == 0, mismatches


def check_faithfulness(
    ai_text: str,
    records: list[ToolExecutionRecord],
    custom_extractors: dict[str, Extractor] | None = None,
    user_context: str = "",
) -> dict[str | None, FaithfulnessResult]:
    """Evaluate faithfulness for each tool execution record against the final AI response.

    Can be invoked directly by both runtime guardrails and `run_benchmark`
    to guarantee identical verification behavior across CI and production.

    ``user_context`` is additional text (e.g. the user's message or image
    description) whose entities are legitimate for the model to reference
    and should not be flagged as hallucinations.
    """
    results: dict[str | None, FaithfulnessResult] = {}
    cleaned_response = (ai_text or "").strip()
    all_tool_output = " ".join((r.tool_output or "") for r in records).lower()
    all_known_context = all_tool_output + " " + user_context.lower()

    for record in records:
        tool_out = (record.tool_output or "").strip()

        if not cleaned_response:
            results[record.tool_call_id] = FaithfulnessResult(
                semantic_score=0.0,
                contained=False,
                faithful=False,
                mismatches=["empty_response"],
            )
            continue

        if not tool_out:
            results[record.tool_call_id] = FaithfulnessResult(
                semantic_score=0.0,
                contained=False,
                faithful=False,
                mismatches=["empty_tool_output"],
            )
            continue

        score = semantic_similarity(tool_out, cleaned_response)
        contained = True
        mismatches: list[str] = []

        extractor: Extractor | None = None
        if custom_extractors and record.tool_name in custom_extractors:
            extractor = custom_extractors[record.tool_name]
        else:
            schema = TOOL_SCHEMAS.get(record.tool_name)
            extractor = schema.get("extractor") if schema else None

        if extractor is not None:
            extracted_items = list(extractor(tool_out))
            for value, kind in extracted_items:
                checker = _CHECKERS.get(kind, _check_exact)
                if not checker(str(value), cleaned_response):
                    contained = False
                    mismatches.append(f"{kind}:{value}")
        else:
            # Structured list completeness — catches missing items in small lists
            list_assertions = _extract_list_items(tool_out)
            if list_assertions is not None:
                for value, kind in list_assertions:
                    checker = _CHECKERS.get(kind, _check_exact)
                    if not checker(str(value), cleaned_response):
                        contained = False
                        mismatches.append(f"list_{kind}:{value}")
            else:
                # Fallback for dynamic MCP tools without registered extractors
                # or structured list output. When user_context is provided
                # (workflow mode), check against the combined context since the
                # response legitimately references multiple sources.
                effective_score = score
                if user_context and score < SEMANTIC_THRESHOLD:
                    combined = tool_out + " " + user_context
                    effective_score = semantic_similarity(combined, cleaned_response)
                if effective_score < SEMANTIC_THRESHOLD:
                    contained = False
                    mismatches.append(f"semantic:{effective_score:.2f}<{SEMANTIC_THRESHOLD}")

        # Entity hallucination check: only for weather/location tools where
        # the LLM might invent cities or attribute data to wrong places.
        # Skip for inventory, product, and service user tools — those produce
        # structured data with IDs, dates, and quantities that trigger false
        # positives on common English words.
        _WEATHER_TOOLS = {"weather_fetch", "geocode"}
        if record.tool_name in _WEATHER_TOOLS:
            response_entities: set[str] = set()
            for m in re.finditer(r'\b([A-Z][a-z]{2,})\b', cleaned_response):
                word = m.group(1)
                start = m.start()
                if start == 0:
                    continue
                preceding = cleaned_response[:start].rstrip()
                if preceding and preceding[-1] in '.!?:;\n':
                    continue
                response_entities.add(word)

            hallucinated = [
                e for e in response_entities
                if e.lower() not in all_known_context
            ]
            if hallucinated:
                for entity in hallucinated:
                    pattern = re.compile(
                        rf'\b{re.escape(entity)}\b[^.]*?(?:\d|°|fair|sunny|cloudy|rain|overcast|clear)',
                        re.IGNORECASE,
                    )
                    if pattern.search(cleaned_response):
                        contained = False
                        mismatches.append(f"hallucinated_entity:{entity}")

        results[record.tool_call_id] = FaithfulnessResult(
            semantic_score=score,
            contained=contained,
            faithful=contained,
            mismatches=mismatches,
        )

    return results