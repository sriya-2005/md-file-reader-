from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
from logging.handlers import RotatingFileHandler
from pathlib import Path
from threading import Lock

from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "markdown"
DB_PATH = DATA_DIR / "chunks.db"
JSON_PATH = DATA_DIR / "chunks.json"
LOG_PATH = DATA_DIR / "app.log"
MODEL_NAME = os.getenv("QA_MODEL", "deepset/roberta-base-squad2")
# deepset/roberta-base-squad2 has a hard 512-token context window. A chunk at
# 550 words tokenizes to 600+ tokens, forcing the pipeline to internally split
# it into overlapping windows -- and the returned confidence score for a
# windowed chunk is an invalid, non-probability aggregate (can exceed 1.0).
# 350 words stays under 512 tokens even combined with a long question,
# verified empirically against this tokenizer.
MAX_WORDS = 350
OVERLAP_WORDS = 80
RETRIEVAL_LIMIT = 4
PARAGRAPH_CONTEXT_SENTENCES = 0

app = Flask(__name__)
_model_lock = Lock()
_qa_model = None

DATA_DIR.mkdir(exist_ok=True)
logger = logging.getLogger("markdown_qa")
logger.setLevel(logging.DEBUG)
_file_handler = RotatingFileHandler(LOG_PATH, maxBytes=5_000_000, backupCount=3, encoding="utf-8")
_file_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
logger.addHandler(_file_handler)


def connection():
    DATA_DIR.mkdir(exist_ok=True)
    db = sqlite3.connect(DB_PATH)
    db.execute("PRAGMA journal_mode = WAL")
    db.execute("PRAGMA synchronous = NORMAL")
    return db


def init_db():
    with connection() as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                id TEXT PRIMARY KEY,
                source_file TEXT NOT NULL,
                heading TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                text TEXT NOT NULL,
                enabled INTEGER NOT NULL DEFAULT 1
            )
        """)
        existing_columns = {row[1] for row in db.execute("PRAGMA table_info(chunks)").fetchall()}
        if "embedding" not in existing_columns:
            db.execute("ALTER TABLE chunks ADD COLUMN embedding BLOB")
        # Migrate any pre-existing FTS index built without stemming (e.g. it
        # would treat "connected" and "connection" as unrelated words) to the
        # Porter-stemming tokenizer. CREATE VIRTUAL TABLE IF NOT EXISTS won't
        # touch an already-existing table, so an explicit drop is needed --
        # the unconditional rebuild below then repopulates it from `chunks`.
        existing = db.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='chunks_fts'"
        ).fetchone()
        if existing and "porter" not in (existing[0] or ""):
            db.execute("DROP TABLE chunks_fts")
        db.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                id UNINDEXED, source_file, heading, text,
                tokenize='porter unicode61', content='chunks', content_rowid='rowid'
            )
        """)
        db.execute("""
            CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
                INSERT INTO chunks_fts(rowid, id, source_file, heading, text)
                VALUES (new.rowid, new.id, new.source_file, new.heading, new.text);
            END
        """)
        db.execute("""
            CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
                INSERT INTO chunks_fts(chunks_fts, rowid, id, source_file, heading, text)
                VALUES ('delete', old.rowid, old.id, old.source_file, old.heading, old.text);
            END
        """)
        db.execute("""
            CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
                INSERT INTO chunks_fts(chunks_fts, rowid, id, source_file, heading, text)
                VALUES ('delete', old.rowid, old.id, old.source_file, old.heading, old.text);
                INSERT INTO chunks_fts(rowid, id, source_file, heading, text)
                VALUES (new.rowid, new.id, new.source_file, new.heading, new.text);
            END
        """)
        db.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('rebuild')")
        db.commit()
    export_json()


def export_json():
    with connection() as db:
        rows = db.execute("""
            SELECT id, source_file, heading, chunk_index, text, enabled
            FROM chunks ORDER BY source_file, chunk_index
        """).fetchall()
    chunks = [
        {
            "id": row[0],
            "source_file": row[1],
            "heading": row[2],
            "chunk_index": row[3],
            "text": row[4],
            "enabled": bool(row[5]),
        }
        for row in rows
    ]
    JSON_PATH.write_text(json.dumps(chunks, indent=2, ensure_ascii=False), encoding="utf-8")


def split_markdown(text: str):
    sections = re.split(r"(?=^#{1,6}\s)", text, flags=re.MULTILINE)
    raw_sections = []
    for section in sections:
        section = section.strip()
        if not section:
            continue
        lines = section.splitlines()
        is_heading_line = lines[0].lstrip().startswith("#")
        heading = lines[0].strip() if is_heading_line else "Document"
        body = "\n".join(lines[1:]).strip() if is_heading_line else section
        raw_sections.append((heading, section, bool(body)))

    # Merge heading-only sections (no body text before the next heading) forward
    # into the next section, so they never become standalone empty chunks.
    merged_sections = []
    prefix = ""
    for heading, section, has_body in raw_sections:
        if not has_body:
            prefix = f"{prefix}\n\n{section}".strip() if prefix else section
            continue
        if prefix:
            section = f"{prefix}\n\n{section}"
            prefix = ""
        merged_sections.append((heading, section))
    if prefix:
        if merged_sections:
            last_heading, last_section = merged_sections[-1]
            merged_sections[-1] = (last_heading, f"{last_section}\n\n{prefix}")
        else:
            merged_sections.append(("Document", prefix))

    chunks = []
    for heading, section in merged_sections:
        words = section.split()
        if len(words) <= MAX_WORDS:
            chunks.append((heading, section))
            continue
        for piece in split_into_pieces(section, MAX_WORDS, OVERLAP_WORDS):
            piece_heading = synthesize_heading(piece) if heading == "Document" else heading
            chunks.append((piece_heading, piece))
    return chunks


def split_into_pieces(section_text: str, max_words: int, overlap_words: int):
    """Slice an oversized section into pieces at paragraph boundaries where
    possible (so a chunk never cuts off mid-paragraph), falling back to raw
    word-count slicing only for a single paragraph that alone exceeds
    max_words. Overlap between pieces is also paragraph-aligned."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", section_text) if p.strip()]
    if not paragraphs:
        return [section_text]
    pieces = []
    current, current_words = [], 0
    for para in paragraphs:
        para_words = len(para.split())
        if para_words > max_words:
            if current:
                pieces.append("\n\n".join(current))
                current, current_words = [], 0
            words = para.split()
            start = 0
            while start < len(words):
                end = min(start + max_words, len(words))
                pieces.append(" ".join(words[start:end]))
                if end == len(words):
                    break
                start = end - overlap_words
            continue
        if current and current_words + para_words > max_words:
            pieces.append("\n\n".join(current))
            overlap, overlap_words_used = [], 0
            for p in reversed(current):
                pw = len(p.split())
                if overlap_words_used + pw > overlap_words:
                    break
                overlap.insert(0, p)
                overlap_words_used += pw
            current, current_words = overlap, overlap_words_used
        current.append(para)
        current_words += para_words
    if current:
        pieces.append("\n\n".join(current))
    return pieces


def synthesize_heading(text: str) -> str:
    """For content with no real Markdown heading, derive a short label from
    its own opening words so retrieval's heading-based reranking still has
    something distinct to match against, instead of every chunk sharing the
    same generic 'Document' label."""
    first_line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    words = first_line.split()
    snippet = " ".join(words[:8])
    return snippet + "…" if len(words) > 8 else snippet


def index_file(filename: str, text: str, export: bool = True):
    file_chunks = split_markdown(text)
    logger.info("INDEX file=%r -> %d chunks", filename, len(file_chunks))
    with connection() as db:
        replaced = db.execute("SELECT COUNT(*) FROM chunks WHERE source_file = ?", (filename,)).fetchone()[0]
        if replaced:
            logger.info("INDEX file=%r replacing %d existing chunks", filename, replaced)
        db.execute("DELETE FROM chunks WHERE source_file = ?", (filename,))
        for index, (heading, chunk_text) in enumerate(file_chunks):
            chunk_id = f"{Path(filename).stem}-{index + 1:04d}"
            logger.debug("INDEX   %s | heading=%r | words=%d", chunk_id, heading, len(chunk_text.split()))
            db.execute(
                "INSERT INTO chunks (id, source_file, heading, chunk_index, text, enabled) VALUES (?, ?, ?, ?, ?, 1)",
                (chunk_id, filename, heading, index, chunk_text),
            )
        db.commit()
    if export:
        export_json()
    return len(file_chunks)


STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how",
    "do", "does", "did", "can", "could", "will", "would", "should", "shall",
    "of", "in", "on", "at", "to", "for", "with", "by", "about", "as",
    "and", "or", "but", "if", "so", "than", "that", "this", "these", "those",
    "i", "you", "it", "we", "they", "me", "my", "your", "its", "our", "their",
}


RETRIEVAL_POOL = 20

# --- Semantic (meaning-based) search ---------------------------------------
# FTS5 + Porter stemming still only matches shared word roots ("connect" ~
# "connected"/"connection", but never "linked" or "joined"). A small sentence
# embedding model represents each chunk and question as a vector so that
# genuinely different words with related meaning can still be found by
# similarity, complementing (not replacing) the keyword search below.
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
SEMANTIC_TOP_K = 6
SEMANTIC_MIN_SIMILARITY = 0.35

_embedding_model = None
_embedding_lock = Lock()


def get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        with _embedding_lock:
            if _embedding_model is None:
                from sentence_transformers import SentenceTransformer
                _embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _embedding_model


def embed_texts(texts):
    import numpy as np
    model = get_embedding_model()
    return np.asarray(model.encode(list(texts), normalize_embeddings=True), dtype="float32")


def ensure_embeddings():
    """Backfill embeddings for any chunk that doesn't have one yet (new
    uploads, or chunks that existed before this feature was added)."""
    with connection() as db:
        rows = db.execute("SELECT id, heading, text FROM chunks WHERE embedding IS NULL").fetchall()
    if not rows:
        return
    vectors = embed_texts([f"{heading}\n{text}" for _, heading, text in rows])
    with connection() as db:
        for (chunk_id, _, _), vector in zip(rows, vectors):
            db.execute("UPDATE chunks SET embedding = ? WHERE id = ?", (vector.tobytes(), chunk_id))
        db.commit()
    logger.info("EMBED computed embeddings for %d chunk(s)", len(rows))


def semantic_candidates(question: str, top_k: int = SEMANTIC_TOP_K, min_similarity: float = SEMANTIC_MIN_SIMILARITY):
    import numpy as np
    ensure_embeddings()
    with connection() as db:
        rows = db.execute(
            "SELECT id, source_file, heading, chunk_index, text, embedding FROM chunks WHERE enabled = 1 AND embedding IS NOT NULL"
        ).fetchall()
    if not rows:
        return []
    matrix = np.stack([np.frombuffer(r[5], dtype="float32") for r in rows])
    query_vector = embed_texts([question])[0]
    scores = matrix @ query_vector
    order = np.argsort(-scores)[:top_k]
    results = []
    for i in order:
        if scores[i] < min_similarity:
            continue
        r = rows[i]
        results.append((r[0], r[1], r[2], r[3], r[4], float(scores[i])))
        logger.debug("SEMANTIC  %s | similarity=%.4f | heading=%r", r[0], scores[i], r[2])
    return results


def significant_terms(text: str):
    all_terms = re.findall(r"[a-z0-9]+", text.lower())
    # A possessive apostrophe ("Edwin's") splits into two tokens on the
    # non-alphanumeric split point -- "edwin" and a lone "s" -- and that
    # bare "s" is not a real word, just tokenization debris. Left in, it
    # silently matches any unrelated chunk that happens to contain any
    # other possessive ("the lighthouse's ..."), inflating term_coverage
    # enough to let a wrong chunk clear Gate 1. Digits are kept: a
    # single-digit answer (room "5") is still a meaningful term.
    terms = [term for term in all_terms if term not in STOPWORDS and not (len(term) == 1 and term.isalpha())]
    return terms or all_terms


def term_coverage(chunk_heading: str, chunk_text: str, query_terms) -> int:
    chunk_tokens = set(re.findall(r"[a-z0-9]+", (chunk_heading + " " + chunk_text).lower()))
    return sum(1 for term in query_terms if term in chunk_tokens)


def rarest_term(query_terms):
    """The query's most distinctive word, by how few enabled chunks contain
    it. In a manual titled 'Job Execution Control', words like 'job' or
    'control' appear almost everywhere and carry little signal; a word like
    'prerequisites' appears in very few chunks and actually carries the
    question's intent -- a candidate missing it is very likely off-topic,
    no matter how many of the common words it happens to share."""
    if len(query_terms) <= 1:
        return query_terms[0] if query_terms else None
    with connection() as db:
        counts = {
            term: db.execute(
                """
                SELECT COUNT(*) FROM chunks_fts f JOIN chunks c ON c.rowid = f.rowid
                WHERE chunks_fts MATCH ? AND c.enabled = 1
                """,
                (f'{{heading text}}: "{term}"',),
            ).fetchone()[0]
            for term in query_terms
        }
    return min(counts, key=counts.get)


# --- Block-aware content classification -----------------------------------
# A chunk is a mix of structurally different content: prose, bullet/numbered
# lists, tables, code/diagram blocks, and bold "label" lines that act like
# mini-headings (e.g. "**When to Pause**", "**Q: ...?**"). RoBERTa is only
# ever a safe answer source when the exact span it extracted falls inside a
# PROSE block, and paragraph expansion must stay within that same block's
# boundaries so it can never wander into an adjacent table, list, or the next
# labeled sub-section.

BLOCK_HEADING = "heading"
BLOCK_LABEL = "label"
BLOCK_CODE = "code"
BLOCK_DIAGRAM = "diagram"
BLOCK_TABLE = "table"
BLOCK_LIST = "list"
BLOCK_PROSE = "prose"

LIST_MARKER = re.compile(r"^(?:[-*+]\s|\d+[.)]\s)")
TABLE_MARKER = re.compile(r"^\|")
LABEL_LINE = re.compile(r"^\*\*[^*]+\*\*[:.]?$")
DIAGRAM_CHARS = re.compile(r"[─-╿▀-▟■-◿]")
SENTENCE_END = re.compile(r"[.!?][\'\")\]]*(\s|$)")


def classify_line(line: str, in_code: bool):
    stripped = line.strip()
    if not stripped:
        return None
    if stripped.startswith("```"):
        return BLOCK_CODE
    if in_code:
        return BLOCK_CODE
    if stripped.startswith("#"):
        return BLOCK_HEADING
    content = stripped.lstrip(">").strip()
    if LABEL_LINE.match(content):
        return BLOCK_LABEL
    if TABLE_MARKER.match(content):
        return BLOCK_TABLE
    if LIST_MARKER.match(content):
        return BLOCK_LIST
    if DIAGRAM_CHARS.search(stripped):
        return BLOCK_DIAGRAM
    return BLOCK_PROSE


def split_blocks(text: str):
    """Segment chunk text into (start, end, block_type) runs of contiguous
    same-type lines, in the same character-offset space RoBERTa's start/end
    positions refer to."""
    blocks = []
    pos = 0
    current_type = None
    current_start = 0
    in_code = False
    for line in text.splitlines(keepends=True):
        line_start = pos
        pos += len(line)
        stripped = line.strip()
        line_type = classify_line(line, in_code)
        if stripped.startswith("```"):
            in_code = not in_code
        if line_type is None:
            continue
        if line_type != current_type:
            if current_type is not None:
                blocks.append((current_start, line_start, current_type))
            current_type = line_type
            current_start = line_start
    if current_type is not None:
        blocks.append((current_start, len(text), current_type))
    return blocks


def block_at(blocks, offset: int):
    for start, end, block_type in blocks:
        if start <= offset < end:
            return start, end, block_type
    return None


def is_descriptive_list(list_text: str) -> bool:
    """Distinguishes a genuine descriptive/instructional list (readable on
    its own, e.g. "Access to SAYA DataX platform") from a bare reference list
    of titles/names (e.g. "Technical Design Document"), using the fraction of
    content words that are lowercase -- title/name lists are almost entirely
    capitalized, descriptive lists are not."""
    words = re.findall(r"[A-Za-z]{2,}", list_text)
    if not words:
        return False
    lowercase = sum(1 for w in words if w[0].islower())
    return (lowercase / len(words)) >= 0.25


ANSWERABLE_BLOCK_TYPES = {BLOCK_PROSE, BLOCK_LIST}


def eligible_block(chunk_text: str, start: int, end: int):
    """If the RoBERTa-extracted span [start, end) falls inside a genuine
    prose block (or a descriptive list), return (start, end, block_type) so
    extraction can be confined to it. Otherwise None -- the span came from a
    table, code/diagram block, label line, or a bare reference list, and
    must not be used as an answer."""
    blocks = split_blocks(chunk_text)
    hit = block_at(blocks, start) or block_at(blocks, max(0, end - 1))
    if hit is None:
        return None
    block_start, block_end, block_type = hit
    if block_type not in ANSWERABLE_BLOCK_TYPES:
        return None
    if block_type == BLOCK_LIST:
        if not is_descriptive_list(chunk_text[block_start:block_end]):
            return None
    elif not SENTENCE_END.search(chunk_text[block_start:block_end]):
        return None
    return block_start, block_end, block_type


LIST_LINE_INDENT = re.compile(r"^(\s*)(?:[-*+]\s|\d+[.)]\s)")


def split_list_items(block_text: str):
    """Split a list block into one span per list line, where a line's span
    also covers any more-indented lines that follow it (its children), down
    to the next line at its own indentation level or shallower. This lets a
    specific bullet (e.g. one component among five) be isolated from its
    unrelated siblings, while a parent bullet still carries its own children."""
    entries = []
    pos = 0
    for line in block_text.splitlines(keepends=True):
        m = LIST_LINE_INDENT.match(line)
        if m:
            entries.append((pos, len(m.group(1))))
        pos += len(line)
    items = []
    for i, (start, indent) in enumerate(entries):
        end = len(block_text)
        for nstart, nindent in entries[i + 1:]:
            if nindent <= indent:
                end = nstart
                break
        items.append((start, end))
    return items


def extract_list_item(block_text: str, start: int, end: int) -> str:
    items = split_list_items(block_text)
    containing = [it for it in items if it[0] <= start and end <= it[1]]
    if not containing:
        containing = [it for it in items if it[0] < end and it[1] > start] or items
    item_start, item_end = min(containing, key=lambda it: it[1] - it[0])
    return block_text[item_start:item_end].strip()


def retrieve_debug(question: str, limit: int = RETRIEVAL_LIMIT):
    """Same retrieval logic retrieve() has always used, factored out so the
    retrieval evaluation harness (eval/evaluate_retrieval.py) can inspect the
    BM25-only and semantic-only ranked candidate lists independently of the
    final hybrid/gated result -- without duplicating any of this logic.
    retrieve() below is a thin wrapper over this that preserves its original
    return shape for /api/ask."""
    query_terms = significant_terms(question)
    fts_rows = []
    if query_terms:
        match_query = " OR ".join(f'{{heading text}}: "{term}"' for term in query_terms)
        with connection() as db:
            fts_rows = db.execute(
                """
                SELECT c.id, c.source_file, c.heading, c.chunk_index, c.text
                FROM chunks_fts f JOIN chunks c ON c.rowid = f.rowid
                WHERE chunks_fts MATCH ? AND c.enabled = 1
                ORDER BY bm25(chunks_fts, 1.0, 3.0, 1.0) LIMIT ?
                """, (match_query, max(limit, RETRIEVAL_POOL))).fetchall()

    semantic_rows = semantic_candidates(question)  # sorted by similarity, highest first

    fts_ids = {row[0] for row in fts_rows}
    semantic_ids = set()
    merged = list(fts_rows)
    best_semantic_only = None
    for row in semantic_rows:
        chunk_id = row[0]
        if chunk_id not in fts_ids:
            merged.append(row[:5])
            semantic_ids.add(chunk_id)
            if best_semantic_only is None:
                best_semantic_only = row[:5]

    top = []
    if merged:
        def heading_overlap(row):
            heading_tokens = set(re.findall(r"[a-z0-9]+", row[2].lower()))
            return sum(1 for term in query_terms if term in heading_tokens)

        # A single word shared with a heading is too weak a signal to reorder
        # results BM25/semantic already agreed on -- a generic heading like
        # "Configuration" incidentally shares one word with many unrelated
        # questions and was observed (eval/results/baseline.json) knocking a
        # #1 BM25+semantic chunk out of the top 4 entirely. Require overlap
        # on a majority of the question's significant terms -- the same bar
        # `required_terms` in ask() uses for its term-coverage gate -- before
        # heading overlap is allowed to drive ranking; below that bar it
        # contributes nothing and the original retrieval order (BM25 rank,
        # then semantic-only matches by similarity) is kept.
        required_overlap = (len(query_terms) + 1) // 2 if query_terms else 0

        def rerank_key(pair):
            index, row = pair
            overlap = heading_overlap(row)
            strong_overlap = overlap if required_overlap and overlap >= required_overlap else 0
            return (-strong_overlap, index)

        ranked = sorted(enumerate(merged), key=rerank_key)
        top = [row for _, row in ranked[:limit]]

        # A chunk found only by meaning (no shared vocabulary) can rank below
        # keyword-matched chunks that just happen to share a common word without
        # being truly relevant. Guarantee the single best semantic match always
        # reaches RoBERTa at least once, rather than being silently crowded out.
        if best_semantic_only and best_semantic_only[0] not in {r[0] for r in top}:
            top = top[:-1] + [best_semantic_only]

    top_ids = {row[0] for row in top}
    return {
        "bm25_ranked": [row[0] for row in fts_rows],
        "semantic_ranked": [row[0] for row in semantic_rows],
        "hybrid_top": top,
        "hybrid_semantic_origin_ids": {cid for cid in semantic_ids if cid in top_ids},
    }


def retrieve(question: str, limit: int = RETRIEVAL_LIMIT):
    debug = retrieve_debug(question, limit)
    return debug["hybrid_top"], debug["hybrid_semantic_origin_ids"]


def get_model():
    global _qa_model
    if _qa_model is None:
        with _model_lock:
            if _qa_model is None:
                from transformers import pipeline
                _qa_model = pipeline(
                    "question-answering",
                    model=MODEL_NAME,
                    tokenizer=MODEL_NAME,
                )
    return _qa_model


ABBREVIATIONS = ("e.g.", "i.e.", "etc.", "vs.", "approx.", "Mr.", "Mrs.", "Dr.")
ABBREVIATION_PLACEHOLDER = "․"  # ONE DOT LEADER: looks like a period, not matched by [.!?]


def _protect_abbreviations(text: str) -> str:
    for abbr in ABBREVIATIONS:
        text = text.replace(abbr, abbr.replace(".", ABBREVIATION_PLACEHOLDER))
    return text


def _restore_abbreviations(text: str) -> str:
    return text.replace(ABBREVIATION_PLACEHOLDER, ".")


QUESTION_DEFINITION = re.compile(r"^\s*(?:what|who)\s*(?:'s|\s+(?:is|are|was|were))\s+(?:an?\s+|the\s+)?(.+?)\s*\??\s*$", re.IGNORECASE)

# A question shaped like "what is X's Y", "who is THE <role>", "how old/many/
# much/long is X", "when/where did X" is asking to look up one specific value
# (a name, a number, a date) -- not asking for an explanation of a concept
# ("what is reconciliation") or to identify/describe a named person ("who is
# Edwin Marsh"). RoBERTa's raw extracted span is usually already exactly that
# value; a full-sentence answer just buries it.
VALUE_QUESTION = re.compile(
    r"^\s*(?:"
    r"(?:what|who)\s+(?:is|was|are|were)\s+.+?'s\s"
    r"|who\s+(?:is|was|are|were)\s+(?:the|a|an)\b"
    r"|how\s+(?:old|many|much|long|far|tall|fast|big|heavy|wide|deep|high)\b"
    r"|when\s+(?:is|was|did|does|do)\b"
    r"|where\s+(?:is|was|did|does|do)\b"
    r")",
    re.IGNORECASE,
)



# "Who was there?" / "What was there?" makes QUESTION_DEFINITION capture the
# locative pronoun "there" as if it were the entity being defined, prefixing
# answers with a nonsensical "There: ...". These words are never genuine
# subjects to label an answer with, so treat a capture matching one of them
# as no subject at all.
NON_SUBJECT_WORDS = {"there", "here", "it", "this", "that", "one"}


def definitional_subject(question: str):
    """For a 'what/who is X' style question, return X as typed."""
    m = QUESTION_DEFINITION.match(question.strip())
    if not m:
        return None
    subject = m.group(1).strip()
    if subject.lower() in NON_SUBJECT_WORDS:
        return None
    return subject


def wants_short_value(question: str) -> bool:
    return bool(VALUE_QUESTION.match(question.strip()))


HOW_MANY_QUESTION = re.compile(r"^\s*how\s+many\b", re.IGNORECASE)
NUMBER_WORDS = {
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "none", "no", "several", "many", "few", "dozen", "dozens", "hundred", "thousand",
}


def looks_numeric(text: str) -> bool:
    if re.search(r"\d", text):
        return True
    words = set(re.findall(r"[a-z]+", text.lower()))
    return bool(words & NUMBER_WORDS)


def lead_with_subject(paragraph: str, subject: str, *sources: str) -> str:
    """If the answer doesn't already open with the question's subject, prefix
    it with the subject's own casing as found in the source content -- never
    inventing words, just labeling which term the answer is about."""
    display = subject
    pattern = re.compile(re.escape(subject), re.IGNORECASE)
    for source in sources:
        found = pattern.search(source)
        if found:
            display = found.group(0)
            break
    lead = re.sub(r"^[*_`#\s]+", "", paragraph)
    if lead.lower().startswith(display.lower()):
        return paragraph
    return f"{display[0].upper()}{display[1:]}: {paragraph}"


def extract_paragraph(text: str, start: int, end: int, context_sentences: int = PARAGRAPH_CONTEXT_SENTENCES, bounds=None) -> str:
    region_start, region_end = bounds if bounds else (0, len(text))
    region = _protect_abbreviations(text[region_start:region_end])
    local_start, local_end = start - region_start, end - region_start

    spans = [(m.start(), m.end(), m.group().strip()) for m in re.finditer(r"[^.!?\n]+[.!?]?[\'\")\]]*(?:\s+|$)", region)]
    spans = [s for s in spans if s[2]]
    if not spans:
        return _restore_abbreviations(region).strip()
    hits = [i for i, (s, e, _) in enumerate(spans) if s < local_end and e > local_start]
    if not hits:
        hits = [min(range(len(spans)), key=lambda i: abs(spans[i][0] - local_start))]
    lo = max(0, min(hits) - context_sentences)
    hi = min(len(spans) - 1, max(hits) + context_sentences)
    return _restore_abbreviations(" ".join(spans[i][2] for i in range(lo, hi + 1)))


@app.get("/")
def home():
    return render_template("index.html")


@app.get("/api/chunks")
def list_chunks():
    try:
        offset = max(0, int(request.args.get("offset", 0)))
        limit = min(250, max(1, int(request.args.get("limit", 100))))
    except ValueError:
        return jsonify({"error": "offset and limit must be integers."}), 400
    with connection() as db:
        total = db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        rows = db.execute("""
            SELECT id, source_file, heading, chunk_index, text, enabled
            FROM chunks ORDER BY source_file, chunk_index LIMIT ? OFFSET ?
        """, (limit, offset)).fetchall()
    return jsonify({
        "items": [
            {"id": r[0], "source_file": r[1], "heading": r[2], "chunk_index": r[3], "text": r[4], "enabled": bool(r[5])}
            for r in rows
        ],
        "total": total,
        "offset": offset,
        "limit": limit,
    })


@app.post("/api/upload")
def upload():
    files = request.files.getlist("files")
    logger.info("UPLOAD received %d file(s): %s", len(files), [f.filename for f in files])
    if not files:
        return jsonify({"error": "Choose at least one Markdown file."}), 400
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    imported = []
    for uploaded in files:
        filename = secure_filename(uploaded.filename or "")
        if not filename.lower().endswith(".md"):
            logger.info("UPLOAD skipped %r (not a .md file)", uploaded.filename)
            continue
        content = uploaded.read().decode("utf-8")
        (UPLOAD_DIR / filename).write_text(content, encoding="utf-8")
        imported.append({"file": filename, "chunks": index_file(filename, content, export=False)})
    if not imported:
        logger.info("UPLOAD rejected: no .md files in request")
        return jsonify({"error": "Only .md files are accepted."}), 400
    export_json()
    return jsonify({"imported": imported})


@app.delete("/api/files/<path:filename>")
def delete_file(filename):
    filename = secure_filename(filename)
    with connection() as db:
        cursor = db.execute("DELETE FROM chunks WHERE source_file = ?", (filename,))
        db.commit()
    if cursor.rowcount == 0:
        logger.info("DELETE file=%r not found", filename)
        return jsonify({"error": "File not found."}), 404
    file_path = UPLOAD_DIR / filename
    if file_path.exists():
        file_path.unlink()
    export_json()
    logger.info("DELETE file=%r removed %d chunks", filename, cursor.rowcount)
    return jsonify({"deleted": filename, "chunks_removed": cursor.rowcount})


@app.patch("/api/chunks/<chunk_id>")
def update_chunk(chunk_id):
    payload = request.get_json(silent=True) or {}
    fields = []
    values = []
    for field in ("heading", "text", "enabled"):
        if field in payload:
            fields.append(f"{field} = ?")
            values.append(int(payload[field]) if field == "enabled" else payload[field])
    if not fields:
        return jsonify({"error": "No editable fields supplied."}), 400
    logger.info("EDIT chunk=%r fields=%s", chunk_id, list(payload.keys()))
    values.append(chunk_id)
    with connection() as db:
        cursor = db.execute(f"UPDATE chunks SET {', '.join(fields)} WHERE id = ?", values)
        db.commit()
    if cursor.rowcount == 0:
        logger.info("EDIT chunk=%r not found", chunk_id)
        return jsonify({"error": "Chunk not found."}), 404
    export_json()
    return jsonify({"saved": True})


@app.post("/api/ask")
def ask():
    question = (request.get_json(silent=True) or {}).get("question", "").strip()
    logger.info("ASK question=%r", question)
    if not question:
        return jsonify({"error": "Enter a question."}), 400
    debug = retrieve_debug(question)
    candidates, semantic_ids = debug["hybrid_top"], debug["hybrid_semantic_origin_ids"]
    # A chunk BM25 found too (so it isn't "semantic-only") can still be a
    # synonym/paraphrase match rather than a real lexical one -- e.g. a
    # question about "the animal" that only lexically shares "Edwin" with a
    # chunk whose real subject is "the cat". semantic_ranked is every chunk
    # that independently cleared the same similarity floor used elsewhere
    # (SEMANTIC_MIN_SIMILARITY), regardless of how it was retrieved; treat
    # that as "semantically backed" for gating, not just semantic-only-origin.
    semantically_backed_ids = semantic_ids | set(debug["semantic_ranked"])
    logger.debug("ASK   candidates=%d (semantic_origin=%d, semantically_backed=%d)",
                 len(candidates), len(semantic_ids), len(semantically_backed_ids))
    for i, c in enumerate(candidates, 1):
        origin = "semantic" if c[0] in semantic_ids else "keyword"
        logger.debug("ASK     [%d] %s | heading=%r | via=%s", i, c[0], c[2], origin)
    if not candidates:
        logger.info("ASK   result=NOT_FOUND reason=no_match")
        return jsonify({"answer": None, "message": "I could not find that information in the uploaded Markdown files."})
    query_terms = significant_terms(question)
    required_terms = (len(query_terms) + 1) // 2
    must_have = rarest_term(query_terms)
    logger.debug("ASK   query_terms=%s required_terms=%d must_have=%r", query_terms, required_terms, must_have)
    qa = get_model()
    results = qa(
        question=[question] * len(candidates),
        context=[chunk[4] for chunk in candidates],
        handle_impossible_answer=True,
        batch_size=RETRIEVAL_LIMIT,
    )
    if isinstance(results, dict):
        results = [results]
    match = None
    # The require_must_have=False retry exists to give a genuinely good chunk
    # a second chance when the strict pass rejected everything -- but with
    # only one candidate, that retry can only ever rescue the very candidate
    # Gate 2 just rejected for missing the question's most distinctive term,
    # turning a correct rejection into an unsupported answer (see
    # eval/results -- "What was the serial number of the spare fuse box?").
    # Skip the retry in that specific case; with 2+ candidates it still runs,
    # since it may legitimately promote a *different* candidate instead.
    single_candidate = len(candidates) == 1
    require_must_have_passes = (True,) if (must_have and single_candidate) else ((True, False) if must_have else (False,))
    for require_must_have in require_must_have_passes:
        logger.debug("ASK   pass require_must_have=%s", require_must_have)
        for result, chunk in zip(results, candidates):
            answer = result.get("answer", "").strip()
            score = result.get("score", 0.0)
            if not answer:
                logger.debug("ASK     %s | roberta_answer='' score=%.4f -> REJECT (no answer)", chunk[0], score)
                continue
            # A "how many" question asks for a count. If the text doesn't
            # actually contain one, RoBERTa still has to point at *something*
            # -- e.g. it picked "Biscuit" as the answer to "How many cats did
            # Edwin own?" -- so require the extracted span to look numeric
            # before accepting it as an answer to a counting question.
            if HOW_MANY_QUESTION.match(question) and not looks_numeric(answer):
                logger.debug("ASK     %s | roberta_answer=%r score=%.4f -> REJECT (how-many question, answer has no number)",
                             chunk[0], answer, score)
                continue
            # A semantically-backed candidate was matched by meaning, not shared
            # vocabulary -- general word overlap can legitimately be low for
            # it (that's the point), so Gate 1's coverage bar doesn't apply.
            if chunk[0] not in semantically_backed_ids:
                coverage = term_coverage(chunk[2], chunk[4], query_terms)
                if coverage < required_terms:
                    logger.debug("ASK     %s | roberta_answer=%r score=%.4f -> REJECT (term_coverage %d < %d)",
                                 chunk[0], answer, score, coverage, required_terms)
                    continue
            # The must-have (rarest term) check looks for the ONE word that
            # actually carries the question's specific fact (e.g. "serial"
            # in "serial number"). General topical/semantic similarity does
            # not establish that specific fact is present in the chunk, so
            # this stays scoped to true semantic-only chunks (zero shared
            # vocabulary with the question) -- not widened like Gate 1 above.
            if chunk[0] not in semantic_ids:
                if require_must_have and term_coverage(chunk[2], chunk[4], [must_have]) == 0:
                    logger.debug("ASK     %s | roberta_answer=%r score=%.4f -> REJECT (missing must_have %r)",
                                 chunk[0], answer, score, must_have)
                    continue
            block = eligible_block(chunk[4], result["start"], result["end"])
            if block is None:
                logger.debug("ASK     %s | roberta_answer=%r score=%.4f -> REJECT (not in an answerable block)",
                             chunk[0], answer, score)
                continue
            # A multi-fact prose passage can distract the model into picking the
            # wrong entity (e.g. "Edwin's occupation" -> "Biscuit", because the
            # cat is named in a later sentence of the same chunk). Verify by
            # re-asking against just the sentence the answer came from, in
            # isolation -- if the model doesn't stand by its own answer once the
            # distraction is removed, it wasn't a reliable extraction.
            if block[2] == BLOCK_PROSE:
                isolated = extract_paragraph(chunk[4], result["start"], result["end"], context_sentences=0, bounds=(block[0], block[1]))
                check = qa(question=question, context=isolated, handle_impossible_answer=True)
                if not check.get("answer", "").strip():
                    logger.debug("ASK     %s | roberta_answer=%r score=%.4f -> REJECT (failed isolation re-check)",
                                 chunk[0], answer, score)
                    continue
            logger.debug("ASK     %s | roberta_answer=%r score=%.4f start=%d end=%d block_type=%s -> SELECTED",
                         chunk[0], answer, score, result["start"], result["end"], block[2])
            match = (result, chunk, block)
            break
        if match:
            break
    if match is None:
        logger.info("ASK   result=NOT_FOUND reason=no_candidate_passed_all_gates")
        return jsonify({"answer": None, "message": "I could not find that information in the uploaded Markdown files."})
    result, chunk, block = match
    block_start, block_end, block_type = block
    if wants_short_value(question):
        extraction_mode = "raw_value"
        paragraph = result["answer"].strip().strip(",;: ")
    elif block_type == BLOCK_LIST:
        extraction_mode = "list_item"
        paragraph = extract_list_item(chunk[4][block_start:block_end], result["start"] - block_start, result["end"] - block_start)
    else:
        extraction_mode = "paragraph"
        paragraph = extract_paragraph(chunk[4], result["start"], result["end"], bounds=(block_start, block_end))
    subject = definitional_subject(question)
    if subject:
        paragraph = lead_with_subject(paragraph, subject, chunk[2], chunk[4])
    logger.info("ASK   result=FOUND chunk=%s heading=%r extraction_mode=%s confidence=%.4f answer=%r",
                chunk[0], chunk[2], extraction_mode, float(result["score"]), paragraph)
    return jsonify({
        "answer": paragraph,
        "confidence": round(float(result["score"]), 4),
        "source_file": chunk[1],
        "heading": chunk[2],
        "chunk_id": chunk[0],
    })


init_db()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
