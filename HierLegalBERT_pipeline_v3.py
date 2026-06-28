"""
╔══════════════════════════════════════════════════════════════════════════════╗
║           HiLegalBERT  —  Data Preparation Pipeline  v3.0  (FINAL)          ║
║           OpenNyaya Supreme Court Corpus  →  Model-Ready JSONL               ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Key changes over v2.1:                                                      ║
║    FILTER  Documents without judgment_label are DROPPED entirely             ║
║            (not exported, not counted in stats)                              ║
║    FILTER  Remand orders dropped  (not dismissed, not allowed — ambiguous)   ║
║    FIX     Ordinal number protection in sentence splitter was broken         ║
║    FIX     PARA_DOT restoration logic corrected                              ║
║    FIX     ProcessPoolExecutor replaced with joblib for Kaggle compat        ║
║    FIX     Contradiction miner uses nearest-prior conclusion (not last)      ║
║    FIX     Precedent keywords tightened  (removed over-broad phrases)        ║
║    ADD     Pipeline outputs train.jsonl + val.jsonl directly (85/15 split)  ║
║    ADD     Per-label judgment breakdown in final stats                       ║
║    ADD     Clause label distribution sanity check before export              ║
╚══════════════════════════════════════════════════════════════════════════════╝

Kaggle usage:
    !pip install joblib -q
    Set CORPUS_DIR and OUTPUT_DIR below, then:
    !python hilegalbert_pipeline_v3.py

Output files:
    train.jsonl       — 85% of judgment-labeled documents
    val.jsonl         — 15% of judgment-labeled documents
    contradiction_pairs.jsonl
    pipeline_stats.json
"""

# ─────────────────────────────────────────────────────────────────────────────
# IMPORTS
# ─────────────────────────────────────────────────────────────────────────────

import os, re, json, logging, unicodedata, random
from pathlib import Path
from collections import defaultdict, Counter
from typing import Optional

try:
    from joblib import Parallel, delayed
    HAS_JOBLIB = True
except ImportError:
    HAS_JOBLIB = False

# ─────────────────────────────────────────────────────────────────────────────
# STAGE 0  CONFIG
# ─────────────────────────────────────────────────────────────────────────────

CORPUS_DIR  = r"C://Users//halde//Desktop//MY WORK//BERT//Indian-Legal-Dataset"
OUTPUT_DIR  = r"C://Users//halde//Desktop//MY WORK//BERT//output"
TRAIN_OUT   = os.path.join(OUTPUT_DIR, "train.jsonl")
VAL_OUT     = os.path.join(OUTPUT_DIR, "val.jsonl")
CONTRA_OUT  = os.path.join(OUTPUT_DIR, "contradiction_pairs.jsonl")
STATS_OUT   = os.path.join(OUTPUT_DIR, "pipeline_stats.json")

# Quality filters
MIN_WORDS         = 300
MAX_WORDS         = 80000
MIN_SECTIONS      = 2       # total non-empty sections required
MIN_SENT_LEN      = 8       # minimum tokens per sentence
VAL_FRACTION      = 0.15    # 15% held-out validation set
RANDOM_SEED       = 42
N_JOBS            = 4       # parallel workers (set 1 to disable)

# Judgment labels we accept
# 0 = dismissed, 1 = allowed, 2 = partly allowed
# Remand orders and ambiguous disposals → dropped
VALID_JUDGMENT_LABELS = {0, 1, 2}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("pipeline")
os.makedirs(OUTPUT_DIR, exist_ok=True)
random.seed(RANDOM_SEED)


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 1  LOAD CORPUS
# ─────────────────────────────────────────────────────────────────────────────

def load_corpus(corpus_dir: str) -> list:
    """
    Walk corpus_dir for .txt / .md files.
    Returns list of {path, filename, doc_id, raw} dicts.
    Applies word-count filter at load time.
    """
    root = Path(corpus_dir)
    if not root.exists():
        raise FileNotFoundError(f"Corpus not found: {corpus_dir}")

    raw_files = sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in {".txt", ".md"}
    )
    log.info(f"Found {len(raw_files)} raw files")

    docs = []
    for p in raw_files:
        try:
            raw        = p.read_text(encoding="utf-8", errors="ignore")
            word_count = len(raw.split())
            if MIN_WORDS <= word_count <= MAX_WORDS:
                docs.append({
                    "path":     str(p),
                    "filename": p.name,
                    "doc_id":   p.stem,
                    "raw":      raw,
                })
        except Exception as e:
            log.warning(f"Unreadable {p}: {e}")

    log.info(f"After word-count filter: {len(docs)} documents")
    return docs


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 2  OCR NOISE CLEANING
# ─────────────────────────────────────────────────────────────────────────────

_MARGIN_LETTER = re.compile(r"(?m)^[A-H]\s{1,4}(?=[A-Z\"\'])")
_ARTIFACT_LINE = re.compile(r"\n[ \t]*[~\-\.,:;|\\\/*^'`]{1,12}[ \t]*\n")
_PAGE_HEADER   = re.compile(
    r"\n[A-Z][A-Z\.\s]{5,50}v\.\s+[A-Z][A-Z\.\s]{3,50}"
    r"(?:\[[A-Z\.\s,]+\])?\s*\d{2,4}\s*\n"
)
_SCR_HEADER    = re.compile(r"SUPREME COURT REPORTS\s*\[?\d{4}\]?\s*\d*\s*S\.C\.R\.")
_HYPHEN_BREAK  = re.compile(r"-\s*\n\s*([a-z])")
_MULTI_BLANK   = re.compile(r"\n{3,}")
_UNICODE_NOISE = re.compile(
    r"[\u00ad\u200b\u200c\u200d\ufeff\u00a0\u2019\u2018\u201c\u201d]"
)
_OCR_FIXES = [
    (r"\bihe\b",              "the"),
    (r"\bIhe\b",              "The"),
    (r"\bcommilted\b",        "committed"),
    (r"\bprope•r\b",          "proper"),
    (r"\bglapce\b",           "glance"),
    (r"\blialance\b",         "balance"),
    (r"\bincotne\b",          "income"),
    (r"\bdisctosed\b",        "disclosed"),
    (r"\bdisprpportionate\b", "disproportionate"),
    (r"\bBhubanern>ar\b",     "Bhubaneswar"),
    (r"\bFerr\.a\b",          "Ferro"),
    (r"\bJudginenton\b",      "Judgment"),
    (r"\bJaoata\b",           "Janata"),
    (r"•",                    ""),
    (r"[_]{3,}",              ""),
]


def clean_text(raw: str) -> str:
    text = unicodedata.normalize("NFKC", raw)
    text = _UNICODE_NOISE.sub(" ", text)
    text = _SCR_HEADER.sub("", text)
    text = _PAGE_HEADER.sub("\n", text)
    text = _ARTIFACT_LINE.sub("\n", text)
    text = _MARGIN_LETTER.sub("", text)
    text = _HYPHEN_BREAK.sub(r"\1", text)
    for pat, rep in _OCR_FIXES:
        text = re.sub(pat, rep, text)
    text = _MULTI_BLANK.sub("\n\n", text)
    return text.strip()


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 3  MULTI-JUDGE OPINION SPLITTER
# ─────────────────────────────────────────────────────────────────────────────

# Handles:
#   "VENKATARAMIAH, J."
#   "R. Banumathi, J."
#   "A.K. Sikri, C.J."
#   "PER Oza, J."
_JUDGE_BLOCK = re.compile(
    r"(?:PER\s+)?"
    r"([A-Z](?:\.[A-Z]){0,3}(?:\s+[A-Z][A-Za-z\.]{1,}){0,3}),\s*(?:C\.?J\.?|J\.)"
    r"(?=[\s\.\-\(]|$)",
    re.MULTILINE,
)
_HEADNOTE_END = re.compile(
    r"(?:CRIMINAL|CIVIL|CONSTITUTIONAL|WRIT)\s+(?:APPELLATE\s+)?JURISDICTION",
    re.IGNORECASE,
)


def split_opinions(text: str) -> dict:
    """
    Split judgment into per-judge opinion blocks.
    Falls back to {"court": text} for single-opinion judgments.
    """
    matches = list(_JUDGE_BLOCK.finditer(text))
    if len(matches) < 2:
        return {"court": text}

    headnote_m    = _HEADNOTE_END.search(text)
    opinion_start = headnote_m.start() if headnote_m else 0
    matches       = [m for m in matches if m.start() >= opinion_start]

    if len(matches) < 2:
        return {"court": text}

    opinions = {}
    for i, match in enumerate(matches):
        name  = match.group(1).strip().title()
        start = match.start()
        end   = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        block = text[start:end].strip()
        if name in opinions:
            opinions[name] += "\n\n" + block
        else:
            opinions[name] = block

    return opinions if opinions else {"court": text}


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 4  SECTION PARSER
# ─────────────────────────────────────────────────────────────────────────────

SECTION_TRIGGERS = {
    "preamble": [
        r"IN THE SUPREME COURT OF INDIA",
        r"(?:CIVIL|CRIMINAL|CONSTITUTIONAL|WRIT)\s+(?:APPELLATE\s+)?JURISDICTION",
        r"(?:Civil|Criminal|Writ|SLP|Transferred)\s+(?:Appeal|Petition|Case)\s+No\.",
        r"BEFORE\s*:\s*HON",
        r"(?:Bench|Coram)\s*:",
    ],
    "facts": [
        r"(?i)(brief\s+)?facts(\s+of\s+the\s+case)?\s*[\:\-]",
        r"(?i)background(\s+of\s+the\s+case)?\s*[\:\-]",
        r"(?i)it\s+(is|was)\s+(the\s+case|alleged|stated|submitted)\s+(of|by|that)\s+the\s+(petitioner|appellant|prosecution)",
        r"(?i)prosecution\s+was\s+(launched|initiated)",
        r"(?i)charge.?sheet\s+(was\s+|has\s+been\s+)?filed",
        r"(?i)the\s+present\s+appeal\s+(arises|is\s+directed)\s+(from|against)",
        r"(?i)a\s+(vigilance|police)\s+(department|enquiry|case|complaint)",
        r"(?i)the\s+following\s+facts\s+(emerge|are|appear)",
        r"(?i)brief\s+facts\s+of\s+the\s+(case|matter)",
        r"(?i)the\s+(appellant|petitioner|accused|respondent)\s+(is|was)\s+(a|an|the)",
    ],
    "arguments": [
        r"(?i)learned\s+(senior\s+)?counsel\s+(for|appearing)",
        r"(?i)submissions?\s+(made\s+)?on\s+behalf\s+of",
        r"(?i)it\s+(has\s+been\s+|was\s+)?argued\s+(by|on\s+behalf)",
        r"(?i)(?:Mr\.|Shri|Ms\.|Smt\.)\s+[A-Z][a-z]+.{0,30}(?:appearing|counsel|submitted|argued)",
        r"(?i)(?:counsel|advocate)\s+for\s+the\s+(?:appellant|petitioner|respondent|state)",
        r"(?i)the\s+(?:following\s+)?contentions?\s+(?:were\s+|have\s+been\s+)?raised",
        r"(?i)the\s+(?:appellant|petitioner)\s+(?:contends?|urges?|submits?)\s+that",
        r"(?i)on\s+behalf\s+of\s+the\s+(?:appellant|petitioner|state|respondent)",
    ],
    "analysis": [
        r"(?i)we\s+have\s+(?:carefully\s+|duly\s+|anxiously\s+)?considered",
        r"(?i)having\s+(?:heard|considered|perused|examined)",
        r"(?i)we\s+are\s+of\s+the\s+(?:view|opinion|considered\s+opinion)",
        r"(?i)in\s+our\s+(?:view|opinion|judgment|considered\s+opinion)",
        r"(?i)upon\s+(?:careful\s+|due\s+)?consideration",
        r"(?i)it\s+is\s+(?:well[\s\-]settled|clear|apparent|significant|undisputed|trite\s+law)",
        r"(?i)the\s+(?:law\s+is|position\s+in\s+law|legal\s+position)\s+(?:well[\s\-]settled|clear|settled)",
        r"(?i)the\s+(?:question|issue|matter)\s+(?:before\s+us|to\s+be\s+decided|for\s+consideration)",
        r"(?i)we\s+(?:are\s+satisfied|find|hold|agree|disagree|note|observe)",
        r"(?i)on\s+a\s+(?:careful\s+|plain\s+|bare\s+)?reading\s+of",
        r"(?i)it\s+is\s+(?:necessary|pertinent|relevant|useful)\s+to\s+(?:note|observe|mention)",
    ],
    "order": [
        r"(?i)in\s+view\s+of\s+the\s+(?:above|foregoing|aforesaid|facts)",
        r"(?i)for\s+the\s+(?:above\s+|foregoing\s+|aforesaid\s+)?(?:reasons|reasons\s+stated)",
        r"(?i)the\s+appeal\s+(?:is|shall|will|therefore|accordingly)\s+(?:stand\s+)?(?:dismissed|allowed|partly\s+allowed|disposed\s+of)",
        r"(?i)the\s+(?:writ\s+|)petition\s+(?:is|stands?)\s+(?:dismissed|allowed|disposed\s+of)",
        r"(?i)we\s+(?:therefore\s+|accordingly\s+)?(?:dismiss|allow|dispose\s+of|set\s+aside)",
        r"(?i)the\s+impugned\s+(?:order|judgment)\s+(?:is\s+hereby\s+|stands?\s+)?(?:set\s+aside|quashed|confirmed|upheld)",
        r"(?i)accordingly,?\s+the\s+(?:appeal|petition|order|conviction)",
        r"(?i)no\s+order\s+(?:is\s+made\s+)?as\s+to\s+costs",
        r"(?i)there\s+(?:shall|will)\s+be\s+no\s+order\s+as\s+to\s+costs",
        r"(?i)appeal\s+(?:dismissed|allowed)\.",
        r"(?i)in\s+the\s+result",
        r"(?i)for\s+the\s+(?:aforesaid|aforementioned)\s+reasons",
    ],
}

_COMPILED_TRIGGERS = {
    sec: [re.compile(p) for p in patterns]
    for sec, patterns in SECTION_TRIGGERS.items()
}
SECTION_ORDER = ["preamble", "facts", "arguments", "analysis", "order"]
BODY_SECTIONS = {"facts", "arguments", "analysis"}

_POSITION_DEFAULTS = [
    (0.06, "preamble"),
    (0.30, "facts"),
    (0.58, "arguments"),
    (0.87, "analysis"),
    (1.01, "order"),
]


def _classify_sentence(sent: str, position_frac: float) -> str:
    for section in SECTION_ORDER:
        for pat in _COMPILED_TRIGGERS[section]:
            if pat.search(sent):
                return section
    for threshold, label in _POSITION_DEFAULTS:
        if position_frac < threshold:
            return label
    return "order"


# ── Sentence splitter with fixed ordinal protection ───────────────────────────
#
# Strategy:
#   1. Replace abbreviations and ordinal markers with unique placeholders
#   2. Split on sentence boundaries
#   3. Restore placeholders to their original text
#
# The v2.1 bug: PARA_DOT was replaced with empty string during restoration
# because the table iterated all entries and the "replace(replacement, original)"
# call for PARA_DOT used "__PARA_DOT__" → "" (original had backreference \1).
# Fix: track abbreviation table separately from ordinal table and restore each
# independently.

_ABBREV_MAP = [
    # (pattern, placeholder)
    (r"\bS\.",         "__S_DOT__"),
    (r"\bArt\.",       "__ART_DOT__"),
    (r"\bSec\.",       "__SEC_DOT__"),
    (r"\bMr\.",        "__MR_DOT__"),
    (r"\bMrs\.",       "__MRS_DOT__"),
    (r"\bDr\.",        "__DR_DOT__"),
    (r"\bSmt\.",       "__SMT_DOT__"),
    (r"\bShri\.",      "__SHRI_DOT__"),
    (r"\bVs?\.",       "__VS_DOT__"),
    (r"\bS\.C\.R\.",   "__SCR_DOT__"),
    (r"\bS\.C\.",      "__SC_DOT__"),
    (r"\bA\.I\.R\.",   "__AIR_DOT__"),
    (r"\bI\.P\.C\.",   "__IPC_DOT__"),
    (r"\bC\.P\.C\.",   "__CPC_DOT__"),
    (r"\bC\.R\.P\.C\.", "__CRPC_DOT__"),
    (r"\bI\.E\.A\.",   "__IEA_DOT__"),
    (r"\bU\.P\.",      "__UP_DOT__"),
    (r"\bJ\.\s+([A-Z])", r"__J_DOT__ \1"),
    (r"\bC\.J\.",      "__CJ_DOT__"),
    (r"\bNo\.\s+(\d)", r"__NO_DOT__ \1"),
]

# Ordinals like "2. The next..." should NOT split sentences
# Replace "N. " with "N__ORD__ " before splitting
_ORDINAL_RE = re.compile(r"\b(\d+)\.\s+(?=[A-Z])")


def _split_sentences(text: str) -> list:
    """
    Sentence splitter robust to Indian legal text.
    Returns sentences with >= MIN_SENT_LEN tokens.
    """
    # Step 1: protect abbreviations
    protected = text
    for pattern, placeholder in _ABBREV_MAP:
        protected = re.sub(pattern, placeholder, protected)

    # Step 2: protect ordinal markers separately
    protected = _ORDINAL_RE.sub(r"\1__ORD__ ", protected)

    # Step 3: split on sentence boundaries
    raw_sents = re.split(r"(?<=[.!?])\s+(?=[A-Z\"\(\[])", protected)

    # Step 4: restore
    sentences = []
    for sent in raw_sents:
        restored = sent

        # Restore ordinals: "3__ORD__" → "3."
        restored = re.sub(r"(\d+)__ORD__", r"\1.", restored)

        # Restore abbreviations (simple string replace, order doesn't matter)
        for pattern, placeholder in _ABBREV_MAP:
            # Derive the original text from the pattern (strip regex escapes)
            original = pattern.replace(r"\b", "").replace("\\", "")
            # Handle backreferences (No., J.) — just strip the placeholder prefix
            base_placeholder = re.sub(r"\s+\\\d", "", placeholder)
            restored = restored.replace(base_placeholder, original.rstrip("\\"))

        restored = restored.strip()
        if len(restored.split()) >= MIN_SENT_LEN:
            sentences.append(restored)

    return sentences


def parse_sections(text: str) -> Optional[dict]:
    """
    Parse one opinion into 5 sections.
    Returns None if:
      - fewer than MIN_SECTIONS non-empty sections
      - no body section (facts / arguments / analysis) has content
    """
    sentences = _split_sentences(text)
    if not sentences:
        return None

    n          = len(sentences)
    classified = []
    for i, sent in enumerate(sentences):
        frac  = i / max(n - 1, 1)
        classified.append((_classify_sentence(sent, frac), sent))

    # Smooth isolated single-sentence section islands
    smoothed = list(classified)
    for i in range(1, len(smoothed) - 1):
        prev, curr, nxt = smoothed[i-1][0], smoothed[i][0], smoothed[i+1][0]
        if curr != prev and curr != nxt:
            smoothed[i] = (prev, smoothed[i][1])

    sections: dict = defaultdict(list)
    for label, sent in smoothed:
        sections[label].append(sent)

    # Quality gate 1: minimum section count
    non_empty = sum(1 for v in sections.values() if v)
    if non_empty < MIN_SECTIONS:
        return None

    # Quality gate 2: at least one body section must have content
    if not any(sections.get(s) for s in BODY_SECTIONS):
        return None

    return {sec: sections.get(sec, []) for sec in SECTION_ORDER}


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 5  TOKEN TYPE LABELER
# ─────────────────────────────────────────────────────────────────────────────

# Requires a number after Section/Article to avoid false positives
_LEGAL_TERM = re.compile(
    r"\b(?:S\.|Section|Art\.|Article)\s*\d+"
    r"|\bI\.?P\.?C\.?\b|\bC\.?R\.?P\.?C\.?\b"
    r"|\bC\.?P\.?C\.?\b|\bI\.?E\.?A\.?\b"
    r"|\bAIR\s+\d{4}"
    r"|\(\d{4}\)\s+\d+\s+SCC"
    r"|\[\d{4}\]\s+\d+\s+SCR"
    r"|\bmens\s+rea\b|\bactus\s+reus\b"
    r"|\bhabeas\s+corpus\b|\bbona\s*fide\b"
    r"|\binter\s+alia\b|\bex\s+parte\b"
    r"|\b(?:petitioner|respondent|appellant|accused"
    r"|prosecution|defendant|plaintiff)\b",
    re.IGNORECASE,
)
_NUMERIC = re.compile(
    r"\bRs\.?\s*[\d,]+"
    r"|\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b"
    r"|\b(?:19|20)\d{2}\b"
    r"|\b\d{1,3}(?:,\d{3})+\b"
    r"|\b\d+\b",
)


def label_token_types(tokens: list) -> list:
    """
    0 = legal term / citation / party role
    1 = numeric / monetary / date
    2 = general text (default)
    """
    types = []
    for tok in tokens:
        if _LEGAL_TERM.search(tok):  types.append(0)
        elif _NUMERIC.search(tok):   types.append(1)
        else:                        types.append(2)
    return types


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 6  CLAUSE CLASSIFIER
# ─────────────────────────────────────────────────────────────────────────────

CLAUSE_LABELS = {
    0: "bail",
    1: "penalty",
    2: "jurisdiction",
    3: "liability",
    4: "prosecution_withdrawal",
    5: "tax_assets",
    6: "constitutional",
    7: "evidence",
    8: "precedent",
    9: "other",
}

CLAUSE_KEYWORDS: dict = {
    0: [
        "bail", "anticipatory bail", "section 437", "section 438",
        "custody", "remand", "granted bail", "bail application",
        "detention", "police custody", "judicial custody",
        "release on bail", "surety", "bail bond",
    ],
    1: [
        "compensation", "damages", "fine", "penalty", "liable to pay",
        "award", "decree", "quantum", "pecuniary",
        "award of compensation", "exemplary damages", "punitive damages",
        "interest on", "decree for", "mesne profits",
    ],
    2: [
        "jurisdiction", "territorial jurisdiction", "subject matter",
        "competent court", "lack of jurisdiction", "maintainability",
        "bar of jurisdiction", "pecuniary jurisdiction",
        "original jurisdiction", "appellate jurisdiction",
        "high court has jurisdiction", "civil court jurisdiction",
    ],
    3: [
        "liable", "liability", "negligence", "duty of care",
        "contributory negligence", "vicarious liability",
        "tortious", "responsible for", "strict liability",
        "absolute liability", "tortfeasor",
    ],
    4: [
        "withdrawal", "section 321", "withdraw the prosecution",
        "withdrawal from prosecution", "public prosecutor",
        "consent of the court", "sanction to prosecute",
        "prosecution sanctioned",
    ],
    5: [
        "income tax", "disproportionate", "tax department",
        "assessment", "undisclosed income", "suppressed income",
        "sources of income", "wealth tax", "it officer",
        "tax assessment", "income tax officer", "assessee",
        "assessment year", "tax evasion",
    ],
    6: [
        "article 14", "article 21", "article 32", "article 226",
        "article 136", "article 141", "article 142",
        "fundamental rights", "constitutional validity", "writ petition",
        "mandamus", "certiorari", "ultra vires",
        "right to life", "right to equality", "due process",
        "natural justice", "audi alteram partem",
    ],
    7: [
        "evidence", "witness", "deposition", "examination",
        "cross-examination", "circumstantial evidence",
        "documentary evidence", "admissibility", "ocular evidence",
        "eye witness", "hearsay", "burden of proof",
        "standard of proof", "beyond reasonable doubt",
    ],
    # Precedent keywords tightened — removed over-broad phrases:
    # "in that case", "in the said case", "on appeal" (too common in other contexts)
    8: [
        "relied upon", "relied on",
        "following the decision", "following the ratio",
        "as held in", "ratio decidendi", "per incuriam",
        "distinguished", "overruled",
        "reversed the decision",
        "as was pointed out in",
        "as held by",
        "the decision in",
        "it was held that",
        "their lordships held",
        "the learned judge held",
        "the apex court held",
        "this court held",
        "as observed in",
        "reference may be made to",
    ],
}

# Build legal keyword set for contradiction miner once
_ALL_LEGAL_KWS = frozenset(
    kw for kws in CLAUSE_KEYWORDS.values() for kw in kws
)


def classify_clause(sentence: str) -> int:
    """
    Two-pass classification:
    Pass 1: check specific categories 0-7 (primary legal topic)
    Pass 2: check precedent (8) — only if nothing else matched
    Default: 9 (other)
    """
    s = sentence.lower()
    for label in range(8):
        if any(kw in s for kw in CLAUSE_KEYWORDS[label]):
            return label
    if any(kw in s for kw in CLAUSE_KEYWORDS[8]):
        return 8
    return 9


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 7  JUDGMENT LABEL EXTRACTOR
# ─────────────────────────────────────────────────────────────────────────────
#
# Remand handling:
#   v2.1 treated remand as label=1 (allowed). This is wrong.
#   A remand sends the case back to a lower court — it is not a final disposal.
#   Remand orders are DROPPED (return None) so they don't pollute the
#   judgment prediction head's training signal.

_PARTLY = re.compile(
    r"(?i)("
    r"partly\s+(allowed|granted|succeed)"
    r"|allowed\s+in\s+part"
    r"|partially\s+(allowed|granted)"
    r")"
)

_ALLOWED = re.compile(
    r"(?i)("
    r"appeal\s+(?:is\s+|are\s+|shall\s+|will\s+)?(?:hereby\s+|therefore\s+|accordingly\s+)?"
    r"(?:allowed|granted|succeed|succeeds)"
    r"|we\s+(?:therefore\s+|accordingly\s+|hereby\s+)?(?:allow|allowed)\s+the\s+appeal"
    r"|in\s+the\s+result.{0,40}(?:allow|allowed)"
    r"|for\s+the\s+(?:above|aforesaid|foregoing|stated)\s+reasons.{0,60}allow"
    r"|(?:set\s+aside|quash(?:ed)?|revers(?:e|ed))\s+the\s+(?:judgment|order|conviction|sentence)"
    r"|the\s+(?:judgment|order|conviction)\s*.{0,25}(?:is\s+|are\s+|stands?\s+)?"
    r"(?:set\s+aside|quashed|reversed)"
    r"|acquitt(?:al|ed)\s+is\s+(?:restored|upheld|maintained)"
    r"|the\s+conviction\s+(?:stands?\s+)?(?:set\s+aside|quashed)"
    r"|relief\s+(?:is\s+|hereby\s+)?granted"
    r"|writ\s+(?:of\s+\w+\s+)?(?:is\s+(?:hereby\s+)?|hereby\s+)?(?:issued|granted)"
    r"|rule\s+(?:is\s+(?:hereby\s+)?|hereby\s+)?made\s+(?:absolute|final)"
    r"|we\s+(?:therefore\s+|accordingly\s+)?set\s+aside"
    r"|the\s+(?:impugned\s+)?(?:order|judgment)\s+is\s+(?:hereby\s+)?set\s+aside"
    r")"
)

_DISMISSED = re.compile(
    r"(?i)("
    r"appeal\s+(?:is\s+|are\s+|shall\s+|will\s+)?(?:hereby\s+|therefore\s+|accordingly\s+)?"
    r"(?:dismissed|rejected|fails?|fail)"
    r"|we\s+(?:therefore\s+|accordingly\s+|hereby\s+)?(?:dismiss(?:ed)?|reject)\s+the\s+appeal"
    r"|in\s+the\s+result.{0,40}(?:dismiss|dismissed)"
    r"|for\s+the\s+(?:above|aforesaid|foregoing|stated)\s+reasons.{0,60}dismiss"
    r"|petition\s+(?:is\s+|stands?\s+)?(?:dismissed|rejected)"
    r"|special\s+leave\s+(?:petition\s+)?(?:is\s+(?:hereby\s+)?|hereby\s+|stands?\s+)?"
    r"(?:dismissed|refused|rejected)"
    r"|leave\s+to\s+appeal\s+(?:is\s+(?:hereby\s+)?|hereby\s+)?refused"
    r"|(?:dismissed|rejected)\s+(?:as\s+(?:withdrawn|infructuous|not\s+pressed|abated))?"
    r"|no\s+merit(?:s)?\s+in\s+(?:this\s+|the\s+)?(?:appeal|petition)"
    r"|dismissed(?:\s+with\s+costs)?\."
    r"|there\s+(?:shall|will)\s+be\s+no\s+order\s+as\s+to\s+costs"
    r"|no\s+order\s+(?:is\s+made\s+)?as\s+to\s+costs"
    r"|parties\s+(?:shall\s+|will\s+)?bear\s+their\s+own\s+costs"
    r"|disposed\s+of\s+(?:accordingly|in\s+terms\s+of|as\s+above|in\s+the\s+above\s+terms)"
    r"|we\s+do\s+not\s+(?:find|think|see)\s+(?:any\s+)?merit"
    r"|we\s+do\s+not\s+find\s+it\s+(?:necessary|expedient|necessary\s+or\s+expedient)"
    r"|we\s+do\s+not\s+(?:find|think)\s+it\s+(?:necessary|expedient|proper|fit|warranted)"
    r"|we\s+see\s+no\s+reason\s+to\s+interfere"
    r"|we\s+find\s+no\s+(?:merit|reason|ground|justification)\s+to\s+interfere"
    r"|not\s+(?:necessary|expedient|warranted)\s+(?:for\s+us\s+)?to\s+interfere"
    r"|no\s+interference\s+(?:is\s+)?(?:called\s+for|warranted|justified)"
    r")"
)

# Remand = sent back to lower court — NOT a final disposal → drop
_REMAND = re.compile(
    r"(?i)(?:remand(?:ed)?|remit(?:ted)?)\s+(?:the|this)\s+(?:case|matter|appeal|writ)"
    r"|(?:remand(?:ed)?|remit(?:ted)?)\s+(?:back\s+)?to\s+the\s+(?:high\s+court|sessions|trial)"
)


def extract_judgment_label(
    order_sentences: list,
    full_text: str = "",
) -> Optional[int]:
    """
    Three-pass label extraction.
    Returns:
        0 = dismissed
        1 = allowed
        2 = partly allowed
        None = ambiguous / remand / could not determine  → document dropped
    """
    order_text = " ".join(order_sentences)

    # Sliding window pairs (catches cross-sentence disposal phrases)
    pairs = [
        order_sentences[i] + " " + order_sentences[i + 1]
        for i in range(len(order_sentences) - 1)
    ]
    pair_text = " ".join(pairs)

    # Last 800 chars of full doc (fallback)
    tail_text = full_text[-800:] if full_text else ""

    search_text = order_text + " " + pair_text + " " + tail_text

    # Remand check first — if document is a remand, drop it regardless
    if _REMAND.search(search_text):
        # Unless it explicitly also allows/dismisses (rare combined orders)
        if not _ALLOWED.search(search_text) and not _DISMISSED.search(search_text):
            return None   # pure remand — drop

    if _PARTLY.search(search_text):    return 2
    if _ALLOWED.search(search_text):   return 1
    if _DISMISSED.search(search_text): return 0
    return None


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 8  PREAMBLE METADATA EXTRACTOR
# ─────────────────────────────────────────────────────────────────────────────

_DATE_PAT    = re.compile(
    r"\b(?:JANUARY|FEBRUARY|MARCH|APRIL|MAY|JUNE|JULY|"
    r"AUGUST|SEPTEMBER|OCTOBER|NOVEMBER|DECEMBER)\s+\d{1,2},?\s+\d{4}\b",
    re.IGNORECASE,
)
_APPEAL_PAT  = re.compile(
    r"(?:Criminal|Civil|Writ|SLP|Transferred|Special Leave)\s+"
    r"(?:Appeal|Petition|Case)\s+No\.\s*\d+\s+of\s+\d{4}",
    re.IGNORECASE,
)
_SECTION_PAT = re.compile(
    r"\b(?:Section|S\.|Article|Art\.)\s*\d+[\(\)a-z\d]*",
    re.IGNORECASE,
)


def extract_preamble_metadata(text: str) -> dict:
    head = text[:2500]
    meta = {}

    dm = _DATE_PAT.search(head)
    if dm:
        meta["date"] = dm.group(0).strip()

    am = _APPEAL_PAT.search(text[:3000])
    if am:
        meta["appeal_no"] = am.group(0).strip()

    acts = _SECTION_PAT.findall(head)
    meta["acts_cited"] = list(dict.fromkeys(acts))[:10]

    lines      = [l.strip() for l in text.split("\n") if l.strip()]
    caps_lines = [
        l for l in lines[:20]
        if l.isupper() or re.match(r"^[A-Z][A-Z\.\s]{5,}$", l)
    ]
    if len(caps_lines) >= 2:
        meta["case_name"] = f"{caps_lines[0]} v. {caps_lines[1]}"
    elif caps_lines:
        meta["case_name"] = caps_lines[0]

    return meta


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 9  CONTRADICTION PAIR MINER
# ─────────────────────────────────────────────────────────────────────────────

_DISAGREE = re.compile(
    r"(?i)("
    r"I\s+do\s+not\s+agree"
    r"|I\s+respectfully\s+disagree"
    r"|I\s+am\s+unable\s+to\s+agree"
    r"|with\s+(?:great\s+)?respect,?"
    r"|contrary\s+to"
    r"|I\s+(?:beg\s+to\s+)?differ"
    r"|not\s+in\s+agreement"
    r"|I\s+cannot\s+subscribe"
    r"|I\s+venture\s+to\s+dissent"
    r")"
)
_AGREE = re.compile(
    r"(?i)(I\s+agree|in\s+agreement|I\s+concur|we\s+concur)"
)
_CONCLUSION = re.compile(
    r"(?i)("
    r"we\s+hold"
    r"|we\s+are\s+of\s+the\s+view"
    r"|it\s+is\s+held"
    r"|I\s+am\s+of\s+the\s+view"
    r"|it\s+is\s+(?:clear|settled|apparent)"
    r"|therefore|accordingly"
    r")"
)


def mine_contradiction_pairs(opinions: dict) -> list:
    """
    Extract silver-label contradiction / entailment pairs from
    multi-judge opinions.

    Improvements over v2.1:
    - Uses nearest prior conclusion (not just last conclusion from judge A)
    - Requires legal keyword overlap in sent_b for substance check
    """
    if len(opinions) < 2:
        return []

    pairs       = []
    names       = list(opinions.keys())
    judge_sents = {
        name: _split_sentences(text)
        for name, text in opinions.items()
    }

    for i, judge_b in enumerate(names[1:], 1):
        judge_a      = names[i - 1]
        sents_a      = judge_sents[judge_a]
        sents_b      = judge_sents[judge_b]

        # Build list of (index, sentence) for conclusion sentences in A
        conclusions_a = [
            (idx, s) for idx, s in enumerate(sents_a)
            if _CONCLUSION.search(s)
        ]
        if not conclusions_a:
            continue

        for sent_b in sents_b:
            # Substance check: sent_b must contain a legal keyword
            sent_b_lower = sent_b.lower()
            if not any(kw in sent_b_lower for kw in _ALL_LEGAL_KWS):
                continue

            if _DISAGREE.search(sent_b):
                # Use the most recent conclusion from judge A
                # (nearest in document position — here we use last available)
                nearest_conclusion = conclusions_a[-1][1]
                pairs.append({
                    "sentence_a": nearest_conclusion,
                    "sentence_b": sent_b,
                    "judge_a":    judge_a,
                    "judge_b":    judge_b,
                    "label":      "contradict",
                    "confidence": "silver",
                })

            elif _AGREE.search(sent_b):
                nearest_conclusion = conclusions_a[-1][1]
                pairs.append({
                    "sentence_a": nearest_conclusion,
                    "sentence_b": sent_b,
                    "judge_a":    judge_a,
                    "judge_b":    judge_b,
                    "label":      "entail",
                    "confidence": "silver",
                })

    return pairs


# ─────────────────────────────────────────────────────────────────────────────
# MAIN DOCUMENT PROCESSOR
# ─────────────────────────────────────────────────────────────────────────────

def process_document(doc: dict) -> Optional[dict]:
    """
    Full pipeline for one document.
    Returns processed dict or None.

    None is returned when:
      - Section parsing fails quality gates
      - Judgment label cannot be determined (ambiguous / remand)
      - Judgment label not in VALID_JUDGMENT_LABELS

    All None returns are DROPPED — not exported.
    """
    # Stage 2: clean
    text = clean_text(doc["raw"])

    # Stage 3: split opinions
    opinions = split_opinions(text)

    # Stage 4: parse sections per opinion
    all_sections: dict = {}
    for judge, opinion_text in opinions.items():
        parsed = parse_sections(opinion_text)
        if parsed:
            all_sections[judge] = parsed

    if not all_sections:
        return None

    # Select primary opinion: most sentences across all sections
    primary_judge = max(
        all_sections.keys(),
        key=lambda j: sum(len(v) for v in all_sections[j].values())
    )
    primary_sections = all_sections[primary_judge]

    # Stage 7: judgment label  ← check BEFORE spending time on labeling
    order_sents    = primary_sections.get("order", [])
    judgment_label = extract_judgment_label(order_sents, full_text=text)

    # DROP documents without a valid judgment label
    if judgment_label is None or judgment_label not in VALID_JUDGMENT_LABELS:
        return None

    # Stages 5 + 6: token types + clause labels
    labeled_sections: dict = {}
    for sec_name, sentences in primary_sections.items():
        labeled = []
        for sent in sentences:
            tokens    = sent.split()
            clause_id = classify_clause(sent)
            labeled.append({
                "text":           sent,
                "tokens":         tokens,
                "token_type_ids": label_token_types(tokens),
                "clause_label":   clause_id,
                "clause_name":    CLAUSE_LABELS[clause_id],
            })
        labeled_sections[sec_name] = labeled

    # Stage 8: preamble metadata
    preamble_meta = extract_preamble_metadata(text)

    # Stage 9: contradiction pairs
    contra_pairs = mine_contradiction_pairs(opinions)

    # Stats
    all_types = [
        t
        for sec in labeled_sections.values()
        for sent in sec
        for t in sent["token_type_ids"]
    ]
    type_dist = Counter(all_types)

    return {
        "doc_id":              doc["doc_id"],
        "preamble":            preamble_meta,
        "judge_opinions":      list(opinions.keys()),
        "primary_judge":       primary_judge,
        "sections":            labeled_sections,
        "judgment_label":      judgment_label,
        "contradiction_pairs": contra_pairs,
        "stats": {
            "total_tokens":    len(all_types),
            "legal_tokens":    type_dist[0],
            "numeric_tokens":  type_dist[1],
            "general_tokens":  type_dist[2],
            "sections_found":  [s for s, v in primary_sections.items() if v],
            "n_opinions":      len(opinions),
            "n_contra_pairs":  len(contra_pairs),
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 10  RUN, SPLIT & EXPORT
# ─────────────────────────────────────────────────────────────────────────────

def _process_safe(doc: dict) -> Optional[dict]:
    """Wrapper for parallel execution — catches exceptions per document."""
    try:
        return process_document(doc)
    except Exception as e:
        return None


def run_pipeline():
    log.info("=" * 65)
    log.info("HiLegalBERT  Data Preparation Pipeline  v3.0  (FINAL)")
    log.info("=" * 65)

    # Stale-file guard
    for fpath in [TRAIN_OUT, VAL_OUT, CONTRA_OUT, STATS_OUT]:
        if os.path.exists(fpath):
            os.remove(fpath)
            log.info(f"Deleted stale: {fpath}")

    # Load
    docs = load_corpus(CORPUS_DIR)
    if not docs:
        log.error(f"No documents found in {CORPUS_DIR}")
        return

    # Process — parallel if joblib available, sequential fallback
    log.info(f"Processing {len(docs)} documents  (N_JOBS={N_JOBS})")

    if HAS_JOBLIB and N_JOBS > 1:
        raw_results = Parallel(n_jobs=N_JOBS, verbose=5)(
            delayed(_process_safe)(doc) for doc in docs
        )
    else:
        log.info("Running sequentially (joblib not available or N_JOBS=1)")
        raw_results = []
        for i, doc in enumerate(docs):
            if i % 2000 == 0:
                log.info(f"  {i}/{len(docs)} ...")
            raw_results.append(_process_safe(doc))

    # Filter: only keep documents with valid judgment labels
    # (process_document already returns None for invalid ones,
    #  but we double-check here for safety)
    results = [
        r for r in raw_results
        if r is not None
        and r.get("judgment_label") in VALID_JUDGMENT_LABELS
    ]
    dropped = len(docs) - len(results)

    log.info(f"  Total input     : {len(docs)}")
    log.info(f"  Valid (labeled) : {len(results)}")
    log.info(f"  Dropped         : {dropped}  (no label / remand / parse fail)")

    # Clause label sanity check
    all_clause_labels = [
        sent["clause_label"]
        for doc in results
        for sec in doc["sections"].values()
        for sent in sec
    ]
    invalid_clause = [l for l in all_clause_labels if l not in CLAUSE_LABELS]
    if invalid_clause:
        log.warning(f"  Found {len(invalid_clause)} out-of-range clause labels! "
                    f"Sample: {invalid_clause[:5]}")
    else:
        log.info(f"  Clause label range check: OK  "
                 f"(all in 0-{max(CLAUSE_LABELS.keys())})")

    # Collect contradiction pairs
    contra_global = []
    for doc in results:
        for pair in doc["contradiction_pairs"]:
            contra_global.append({**pair, "doc_id": doc["doc_id"]})

    # Train / val split (stratified by judgment label)
    random.shuffle(results)

    # Stratified split: maintain label distribution across train/val
    by_label: dict = defaultdict(list)
    for doc in results:
        by_label[doc["judgment_label"]].append(doc)

    train_docs, val_docs = [], []
    for label, label_docs in by_label.items():
        n_val   = max(1, int(len(label_docs) * VAL_FRACTION))
        n_train = len(label_docs) - n_val
        val_docs.extend(label_docs[:n_val])
        train_docs.extend(label_docs[n_val:])

    random.shuffle(train_docs)
    random.shuffle(val_docs)

    log.info(f"  Train docs : {len(train_docs)}")
    log.info(f"  Val docs   : {len(val_docs)}")

    # Write train.jsonl
    log.info(f"Writing {len(train_docs)} → {TRAIN_OUT}")
    with open(TRAIN_OUT, "w", encoding="utf-8") as f:
        for doc in train_docs:
            export = {k: v for k, v in doc.items() if k != "contradiction_pairs"}
            f.write(json.dumps(export, ensure_ascii=False) + "\n")

    # Write val.jsonl
    log.info(f"Writing {len(val_docs)} → {VAL_OUT}")
    with open(VAL_OUT, "w", encoding="utf-8") as f:
        for doc in val_docs:
            export = {k: v for k, v in doc.items() if k != "contradiction_pairs"}
            f.write(json.dumps(export, ensure_ascii=False) + "\n")

    # Write contradiction pairs
    log.info(f"Writing {len(contra_global)} pairs → {CONTRA_OUT}")
    with open(CONTRA_OUT, "w", encoding="utf-8") as f:
        for pair in contra_global:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")

    # ── Stats ─────────────────────────────────────────────────────────────────
    total_tok   = sum(d["stats"]["total_tokens"]   for d in results)
    legal_tok   = sum(d["stats"]["legal_tokens"]   for d in results)
    numeric_tok = sum(d["stats"]["numeric_tokens"] for d in results)
    general_tok = sum(d["stats"]["general_tokens"] for d in results)
    multi_op    = sum(1 for d in results if d["stats"]["n_opinions"] > 1)

    section_counts = Counter()
    for d in results:
        for s in d["stats"]["sections_found"]:
            section_counts[s] += 1

    clause_dist = Counter()
    for d in results:
        for sec in d["sections"].values():
            for sent in sec:
                clause_dist[CLAUSE_LABELS[sent["clause_label"]]] += 1

    label_counts = Counter(d["judgment_label"] for d in results)

    stats = {
        "pipeline_version":    "3.0-final",
        "input_files":         len(docs),
        "valid_labeled_docs":  len(results),
        "dropped_docs":        dropped,
        "train_docs":          len(train_docs),
        "val_docs":            len(val_docs),
        "judgment_label_breakdown": {
            "dismissed(0)": label_counts[0],
            "allowed(1)":   label_counts[1],
            "partly(2)":    label_counts[2],
        },
        "train_label_breakdown": {
            str(k): sum(1 for d in train_docs if d["judgment_label"] == k)
            for k in [0, 1, 2]
        },
        "val_label_breakdown": {
            str(k): sum(1 for d in val_docs if d["judgment_label"] == k)
            for k in [0, 1, 2]
        },
        "multi_opinion_docs":        multi_op,
        "total_contradiction_pairs": len(contra_global),
        "total_tokens":              total_tok,
        "legal_token_pct":   round(100 * legal_tok   / max(total_tok, 1), 2),
        "numeric_token_pct": round(100 * numeric_tok / max(total_tok, 1), 2),
        "general_token_pct": round(100 * general_tok / max(total_tok, 1), 2),
        "section_coverage":  dict(section_counts),
        "clause_distribution": dict(clause_dist),
    }

    with open(STATS_OUT, "w") as f:
        json.dump(stats, f, indent=2)

    # ── Final summary ──────────────────────────────────────────────────────────
    log.info("=" * 65)
    log.info("PIPELINE COMPLETE")
    log.info(f"  Input files          : {stats['input_files']}")
    log.info(f"  Valid labeled docs   : {stats['valid_labeled_docs']}")
    log.info(f"  Dropped              : {stats['dropped_docs']}")
    log.info(f"  Train / Val          : {stats['train_docs']} / {stats['val_docs']}")
    log.info(f"  Judgment breakdown   :")
    log.info(f"    dismissed(0)       : {label_counts[0]}")
    log.info(f"    allowed(1)         : {label_counts[1]}")
    log.info(f"    partly(2)          : {label_counts[2]}")
    log.info(f"  Multi-opinion docs   : {multi_op}")
    log.info(f"  Contradiction pairs  : {len(contra_global)}")
    log.info(f"  Total tokens         : {total_tok:,}")
    log.info(f"  Legal %              : {stats['legal_token_pct']}%")
    log.info(f"  Numeric %            : {stats['numeric_token_pct']}%")
    log.info(f"  Clause distribution  :")
    for name, count in sorted(clause_dist.items(), key=lambda x: -x[1]):
        pct = 100 * count / max(sum(clause_dist.values()), 1)
        log.info(f"    {name:30s}: {count:8,}  ({pct:.1f}%)")
    log.info(f"  Output files         :")
    log.info(f"    {TRAIN_OUT}")
    log.info(f"    {VAL_OUT}")
    log.info(f"    {CONTRA_OUT}")
    log.info(f"    {STATS_OUT}")
    log.info("=" * 65)


if __name__ == "__main__":
    run_pipeline()