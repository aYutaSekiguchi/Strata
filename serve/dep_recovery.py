"""Single-request frozen-plan recovery for the Qwen3.8 serial engine."""
import heapq
import hashlib
import json
import math
from pathlib import Path
import struct

FIELD = "strata_frozen_recover"
LEDGER = "_strata_recover_ledger"   # the request's shared budget (a Ledger), set by the chat handler
LAYERS, EXPERTS, TOP_K = 48, 512, 10
PERIOD_MAX, MIN_WINDOW, WINDOW_MULT = 40, 32, 4
VOTE_WINDOW, RETAINED_DEPTH = 16, 32
SWAPS, REPEAT, REPEAT_LAST_N = 6, 1.05, 64
# Near-repeat (paraphrased loop) detector: unique 8-grams over the last NGRAM_W accepted tokens.
# Calibrated offline on the Phase 17b texts: loop texts reach <= 0.205, normal texts stay >= 0.337.
NGRAM_W, NGRAM_N, NGRAM_STEP, NGRAM_MIN_RATIO = 256, 8, 16, 0.27
# Stage-3 jittering-loop (low-vocabulary) detector, gated to contiguous unambiguous reasoning tokens.
# Calibrated offline on 306 real Qwen3.8 BPE reasoning traces (140 train / 166 held-out):
# normal reasoning stays >= (u1=0.113, u2=0.196); missed phase17d48 jittering loops <= (0.098, 0.161).
JITTER_W, JITTER_STEP = 256, 16
JITTER_U1_MAX, JITTER_U2_MAX = 0.105, 0.165
JITTER_SUB_W, JITTER_SUB_STEP = 64, 8
JITTER_SUB_U1_MAX, JITTER_SUB_U2_MAX = 0.30, 0.50
RETRY_SEED_XOR = 0x9E3779B9
REWIND_STEP, WRAP_ROOM = 512, 4096   # a retry's extra rewind per attempt; the answer pass after exhausted retries
RECOVER_MAX, RECOVER_LIMIT = 3, 16   # retries per request (default; the operator's --dep-recover-max)
HEADER = struct.Struct("<4s5I")
ROW = struct.Struct("<II512f")


class PeriodicTail:
    """The first periodic tail passing the reference's match-count rule."""
    def __init__(self):
        self.runs = [0] * PERIOD_MAX

    def update(self, ids):
        n = len(ids)
        for p in range(1, min(n - 1, PERIOD_MAX) + 1):
            matches = self.runs[p - 1] + 1 if ids[-1] == ids[-1 - p] else 0
            self.runs[p - 1] = matches
            if matches >= max(MIN_WINDOW, WINDOW_MULT * p):
                return p, n - matches - p
        return None


def _jitter_onset(window):
    """Earliest vote position inside a sustained low-diversity span in window.
    Locates two consecutive low-diversity subwindows, then advances to the first VOTE_WINDOW slice
    dominated by the sustained jitter vocabulary (tokens repeating in the tail of the window)."""
    prev_ok = False
    prev_off = None
    span_start = None
    for off in range(0, len(window) - JITTER_SUB_W + 1, JITTER_SUB_STEP):
        sub = window[off:off + JITTER_SUB_W]
        su1 = len(set(sub)) / JITTER_SUB_W
        su2 = len(set(zip(sub, sub[1:]))) / (JITTER_SUB_W - 1)
        ok = su1 <= JITTER_SUB_U1_MAX and su2 <= JITTER_SUB_U2_MAX
        if ok and prev_ok:
            span_start = prev_off
            break
        prev_ok, prev_off = ok, off
    if span_start is None:
        return None
    tail = window[-JITTER_SUB_W:]
    counts = {}
    for t in tail:
        counts[t] = counts.get(t, 0) + 1
    core_vocab = {t for t, c in counts.items() if c >= 2}
    if not core_vocab:
        return None
    min_hits = (VOTE_WINDOW * 3) // 4   # >= 12 of 16 vote tokens in the sustained jitter vocabulary
    for v in range(span_start, len(window) - VOTE_WINDOW):
        sl = window[v:v + VOTE_WINDOW]
        if sl[0] in core_vocab and sum(1 for t in sl if t in core_vocab) >= min_hits:
            return v
    return None


class LoopTail:
    """PeriodicTail + 8-gram near-repeat + Stage-3 reasoning-only low-vocabulary jitter check.
    Returns (period, onset) like PeriodicTail (period 0 = non-periodic) and sets self.last_kind."""
    def __init__(self):
        self.periodic = PeriodicTail()
        self._reason_run = 0
        self._tool_end = 0
        self.last_kind = None

    def update(self, ids, reasoning=False, in_tool=False):
        n = len(ids)
        if in_tool:
            self._reason_run = 0
            self._tool_end = n
            self.periodic = PeriodicTail()
            return None
        self._reason_run = self._reason_run + 1 if reasoning else 0
        fire = self.periodic.update(ids)
        if fire and fire[1] >= self._tool_end:
            self.last_kind = "periodic"
            return fire
        if n - self._tool_end >= NGRAM_W and n % NGRAM_STEP == 0:
            window = ids[-NGRAM_W:]
            seen, first_repeat = set(), None
            for i in range(len(window) - NGRAM_N + 1):
                gram = tuple(window[i:i + NGRAM_N])
                if gram in seen and first_repeat is None:
                    first_repeat = i
                seen.add(gram)
            total = NGRAM_W - NGRAM_N + 1
            # the vote needs VOTE_WINDOW accepted tokens after the onset: a late first repeat waits for a later check
            if first_repeat is not None and first_repeat + VOTE_WINDOW < NGRAM_W and len(seen) / total < NGRAM_MIN_RATIO:
                self.last_kind = "ngram"
                return 0, n - NGRAM_W + first_repeat
        if reasoning and self._reason_run >= JITTER_W and self._reason_run % JITTER_STEP == 0:
            window = ids[-JITTER_W:]
            u1 = len(set(window)) / JITTER_W
            u2 = len(set(zip(window, window[1:]))) / (JITTER_W - 1)
            if u1 <= JITTER_U1_MAX and u2 <= JITTER_U2_MAX:
                off = _jitter_onset(window)
                if off is not None:
                    onset = n - JITTER_W + off
                    if onset >= self._tool_end and onset + VOTE_WINDOW < n:
                        self.last_kind = "jitter"
                        return 0, onset
        return None


class Ledger:
    """One HTTP request's recovery budget and history, shared by all of its engine passes."""
    def __init__(self):
        self.limit, self.used, self.locked, self.records = None, 0, {}, []
        self.meta = None     # the pass that recovered: its record is the request's (a later pass must not erase it)


def exhausted(plan, locked):
    """True when a layer has fewer than SWAPS unprotected experts left to swap out."""
    return any(len(set(row["allowed_experts"]) - set(row["core_experts"]) - locked.get(row["il"], set())) < SWAPS
               for row in plan["layers"])


def retry_seed(seed, retry_idx):
    # Deterministic and distinct from the initial seed; 0 means "unseeded" to the engine, so never return it.
    return ((seed ^ RETRY_SEED_XOR) + retry_idx) & 0xFFFFFFFF or 1


def clean_cut(tok, ids, cut, limit=8):
    """The last index at or below cut whose text ends on a character and outside a tag: the closing sentence is
    appended there, so a cut inside `</thi` or inside a multi-byte character would glue it into broken text."""
    for _ in range(limit):
        if cut <= 0:
            return 0
        text = tok.decode(ids[max(0, cut - 8):cut])
        tail = text[text.rfind("<"):] if "<" in text else ""
        if "\ufffd" not in text and (not tail or ">" in tail):
            return cut
        cut -= 1
    return None        # no boundary found within the limit: the caller skips the wrap rather than guess


def rewind(ids, onset, attempt):
    """Where a retry resumes: the fire's onset, then twice as deep each attempt, so the stretch whose own text fed the
    loop leaves the context.  A mid-line cut is harmless - the engine continues from these ids, it does not re-render."""
    return onset if attempt <= 1 else max(0, onset - REWIND_STEP * (attempt - 1) * 2)


def plan_path(path, ident):
    # The caller validates ident against the engine's advertised registry.
    return Path(path) / f"{ident}.json"


def read_base(path):
    plan = json.loads(path.read_text(encoding="utf-8"))
    if ([plan[k] for k in ("n_layer", "n_expert", "n_expert_used")] != [LAYERS, EXPERTS, TOP_K]
            or sorted(row["il"] for row in plan["layers"]) != list(range(LAYERS))):
        raise ValueError("invalid recovery plan geometry")
    for row in plan["layers"]:
        allowed, core = row["allowed_experts"], row.get("core_experts", [])
        if (not core or len(allowed) != row["pool_size"] or len(set(allowed)) != len(allowed)
                or len(set(core)) != len(core) or not set(core) <= set(allowed)
                or any(type(e) is not int or not 0 <= e < EXPERTS for e in allowed + core)
                or len(allowed) - len(core) < SWAPS or EXPERTS - len(allowed) < SWAPS):
            raise ValueError("recovery needs protected core and at least two eligible swaps in every layer")
    return plan


def fingerprint(plan):
    h = hashlib.sha256(b"strata-dep-48x512-k10-fixed-renorm-v1")
    rows = sorted(plan["layers"], key=lambda row: row["il"])
    for field in ("allowed_experts", "core_experts"):
        if field == "core_experts":
            h.update(b"-core-priority")
        for row in rows:
            mask = bytearray(EXPERTS // 8)
            for e in row[field]:
                mask[e // 8] |= 1 << (e % 8)
            h.update(mask)
    return h.hexdigest()


def replacement(base, stream, start, onset, locked=None):
    # locked: {layer: experts swapped in by an earlier recovery}; they may not be swapped out again.
    locked = locked or {}
    end = start + onset + VOTE_WINDOW
    if stream.read(HEADER.size) != HEADER.pack(b"DEPR", 1, LAYERS, EXPERTS, start, end):
        raise ValueError("invalid recovery router trace header")
    allowed = {row["il"]: set(row["allowed_experts"]) for row in base["layers"]}
    next_row = [start] * LAYERS
    before = [[0] * EXPERTS for _ in range(LAYERS)]
    after = [[0] * EXPERTS for _ in range(LAYERS)]
    served = [[0] * EXPERTS for _ in range(LAYERS)]
    for _ in range(LAYERS * (end - start)):
        raw = stream.read(ROW.size)
        if len(raw) != ROW.size:
            raise ValueError("incomplete recovery router trace")
        layer, pos, *scores = ROW.unpack(raw)
        if layer >= LAYERS or pos != next_row[layer] or pos >= end or not all(map(math.isfinite, scores)):
            raise ValueError("invalid or repeated recovery router row")
        next_row[layer] += 1
        early = pos - start < onset
        ranked = heapq.nsmallest(RETAINED_DEPTH if early else TOP_K, range(EXPERTS),
                                key=lambda e: (-scores[e], e))
        counts = before if early else after
        for e in ranked[:TOP_K]:
            if e not in allowed[layer]:
                counts[layer][e] += 1
        if early:
            retained = [e for e in ranked if e in allowed[layer]]
            for e in retained[:TOP_K]:
                served[layer][e] += 1
    if next_row != [end] * LAYERS or stream.read(1):
        raise ValueError("unexpected recovery router coverage or trailing data")
    nominees, victims = [None] * LAYERS, [None] * LAYERS
    plan = {key: value for key, value in base.items() if key not in {"plan_hash", "layers"}}
    plan["layers"] = []
    for row in base["layers"]:
        layer = row["il"]
        keep = allowed[layer]

        def nomination(e):
            return after[layer][e] * max(1, onset) - VOTE_WINDOW * before[layer][e]

        new = heapq.nsmallest(SWAPS, set(range(EXPERTS)) - keep, key=lambda e: (-nomination(e), e))
        old = heapq.nsmallest(SWAPS, keep - set(row["core_experts"]) - locked.get(layer, set()),
                              key=lambda e: (served[layer][e], -e))
        nominees[layer], victims[layer] = sorted(new), sorted(old)
        plan["layers"].append({**row, "allowed_experts": [e for e in row["allowed_experts"] if e not in old] + new})
    return plan, nominees, victims
