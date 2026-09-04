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
MODEL_NAME = os.getenv("QA_MODEL", "deepset/deberta-v3-large-squad2")
# The reader has a hard 512-token context window. A chunk at 550 words
# tokenizes to 600+ tokens, forcing the pipeline to internally split it into
# overlapping windows -- and the returned confidence score for a windowed
# chunk is an invalid, non-probability aggregate (can exceed 1.0). 350 words
# stays under 512 tokens even combined with a long question, verified
# empirically against deepset/deberta-v3-large-squad2's tokenizer (350 dummy
# words + a long question tokenizes to ~368 tokens, leaving headroom).
MAX_WORDS = 350
OVERLAP_WORDS = 80
RETRIEVAL_LIMIT = 4
PARAGRAPH_CONTEXT_SENTENCES = 0
# flan-t5-base (the synthesis model) can't be trusted to judge on its own
# how much of a passage is "relevant" -- tried telling it to elaborate only
# when relevant, and given extra sentences to work with it just compressed
# harder, e.g. "what is ReconX" losing detail instead of gaining it. So
# scope is decided upstream, mechanically, not by the model's judgment:
# the extractive model already narrowed to the one best-matching sentence,
# and that stays the default answer scope. A generic elaboration request
# ("explain X in detail") widens it by this many sentences instead of
# trusting the model to pick out what's relevant from a bigger passage.
ELABORATE_FORWARD_SENTENCES = 2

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
    reset_spellchecker()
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

# --- Meaning-based reranking ------------------------------------------------
# The bi-encoder above scores the question and each chunk independently, then
# compares vectors with a dot product -- fast, but it can never let the words
# of one actually attend to the words of the other. A cross-encoder reads the
# question and chunk together through one transformer, so its relevance score
# reflects what the passage means in light of the question, not just vector
# closeness or shared vocabulary. It's too slow to run over the whole corpus
# (one forward pass per candidate), so it only reranks the BM25+semantic pool
# retrieve_debug() has already assembled -- but that's exactly the point where
# "which words overlap" (BM25) and "which words are similar" (bi-encoder) stop
# being good enough and genuine reading comprehension is what should decide
# order.
CROSS_ENCODER_MODEL_NAME = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
# ms-marco cross-encoders are trained with a sigmoid head, so scores already
# sit in [0, 1] and read as a relevance probability. 0.5 is the model's own
# decision boundary between "relevant" and "not relevant" -- reuse it as the
# bar for letting a chunk skip the literal term-coverage gate in
# answer_question() on meaning alone, the same role SEMANTIC_MIN_SIMILARITY
# plays for the bi-encoder.
CROSS_ENCODER_STRONG_MATCH = 0.5

_cross_encoder = None
_cross_encoder_lock = Lock()


def get_cross_encoder():
    global _cross_encoder
    if _cross_encoder is None:
        with _cross_encoder_lock:
            if _cross_encoder is None:
                from sentence_transformers import CrossEncoder
                _cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL_NAME)
    return _cross_encoder


def rerank_by_meaning(question: str, candidates):
    """Order candidate chunks by a cross-encoder's read of how well each one
    actually answers the question, rather than by shared or similar words.
    Returns (chunk_row, score) pairs, highest score first."""
    if not candidates:
        return []
    model = get_cross_encoder()
    pairs = [(question, f"{c[2]}\n{c[4]}") for c in candidates]
    scores = model.predict(pairs)
    order = sorted(range(len(candidates)), key=lambda i: -scores[i])
    return [(candidates[i], float(scores[i])) for i in order]


# --- Question normalization (spelling) --------------------------------------
# A typo turns a word into a token that BM25 can't exact-match and that never
# appeared in the corpus the embedding/cross-encoder models were exposed to
# either, so it should be fixed before the question reaches any retrieval or
# QA step -- not treated as just another word. The dictionary is seeded with
# every word actually used in the uploaded corpus (headings + text) so
# domain vocabulary and proper nouns (e.g. "ReconX") are never "corrected"
# into an unrelated dictionary word; it's rebuilt whenever the corpus changes
# (see index_file/delete_file) rather than once at startup.
SPELL_WORD = re.compile(r"[A-Za-z]+")

_spellchecker = None
_spellchecker_lock = Lock()


def get_spellchecker():
    global _spellchecker
    if _spellchecker is None:
        with _spellchecker_lock:
            if _spellchecker is None:
                from spellchecker import SpellChecker
                spell = SpellChecker()
                with connection() as db:
                    rows = db.execute("SELECT heading, text FROM chunks").fetchall()
                vocab = set()
                for heading, text in rows:
                    vocab.update(w.lower() for w in SPELL_WORD.findall(f"{heading} {text}"))
                if vocab:
                    spell.word_frequency.load_words(vocab)
                _spellchecker = spell
    return _spellchecker


def reset_spellchecker():
    """Drop the cached dictionary so the next question rebuilds it from the
    current corpus -- called whenever chunks are added or removed."""
    global _spellchecker
    with _spellchecker_lock:
        _spellchecker = None


def correct_spelling(question: str) -> str:
    """Fix likely typos in the question, word by word, before it drives
    retrieval or QA. Only 1-2 letter words are left uncorrected -- at that
    length the space of equally-plausible corrections is too wide to trust
    (there's no way to tell "si" was meant to be "is" rather than "so"). From
    3 letters up, common typos ("teh" -> "the", "wha" -> "what", "recieve" ->
    "receive") correct reliably; a bad correction here just weakens retrieval
    for one word rather than producing a wrong answer, since the downstream
    retrieval/extraction gates are what's actually relied on for correctness."""
    spell = get_spellchecker()

    def fix(match: re.Match) -> str:
        word = match.group(0)
        if len(word) <= 2:
            return word
        lower = word.lower()
        if spell.known([lower]):
            return word
        correction = spell.correction(lower)
        if not correction or correction == lower:
            return word
        if word[0].isupper():
            correction = correction[0].upper() + correction[1:]
        return correction

    return SPELL_WORD.sub(fix, question)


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



# A negative contraction ("don't", "doesn't", "isn't"...) splits on the
# apostrophe the same way a possessive does ("edwin's" -> "edwin" + "s"),
# but leaves a multi-letter fragment ("don", "doesn", "isn") that the
# single-character debris filter below doesn't catch. Left in, rarest_term
# can pick it as the question's "must-have" word since it's rare by
# definition (it's not a real word at all) -- causing every genuinely
# correct chunk to fail the must-have gate for containing no such fragment.
CONTRACTION_STEMS = {
    "don", "doesn", "didn", "isn", "aren", "wasn", "weren", "won",
    "wouldn", "couldn", "shouldn", "hasn", "haven", "hadn", "shan", "ain",
}


def significant_terms(text: str):
    all_terms = re.findall(r"[a-z0-9]+", text.lower())
    # A possessive apostrophe ("Edwin's") splits into two tokens on the
    # non-alphanumeric split point -- "edwin" and a lone "s" -- and that
    # bare "s" is not a real word, just tokenization debris. Left in, it
    # silently matches any unrelated chunk that happens to contain any
    # other possessive ("the lighthouse's ..."), inflating term_coverage
    # enough to let a wrong chunk clear Gate 1. Digits are kept: a
    # single-digit answer (room "5") is still a meaningful term.
    terms = [
        term for term in all_terms
        if term not in STOPWORDS and term not in CONTRACTION_STEMS
        and not (len(term) == 1 and term.isalpha())
    ]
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


ANSWERABLE_BLOCK_TYPES = {BLOCK_PROSE, BLOCK_LIST}


def eligible_block(chunk_text: str, start: int, end: int):
    """If the RoBERTa-extracted span [start, end) falls inside a genuine
    prose block or a list, return (start, end, block_type) so extraction can
    be confined to it. Otherwise None -- the span came from a table,
    code/diagram block, or label line, and must not be used as an answer.
    (A prior version also rejected list spans deemed "not descriptive enough"
    via a lowercase-word-fraction heuristic, meant to filter out bare
    reference lists of titles/names. In practice it rejected most short,
    capitalized technical field/feature lists too -- e.g. "Host, Port" or
    "CSV Reader" -- since case alone can't reliably tell a config field list
    from a document-title list. Removed; the must-have keyword gate and
    confidence threshold in ask() are relied on instead.)"""
    blocks = split_blocks(chunk_text)
    # RoBERTa's span occasionally picks up a stray leading newline/space
    # right before the real answer -- e.g. the blank line between a heading
    # and the prose paragraph that follows it. That whitespace character is
    # technically still part of the (non-answerable) heading block, so
    # block_at(start) would match the heading and, being truthy, short-
    # circuit the "or" before it ever checked where the actual answer text
    # sits. Confirmed live: "\nReconX's Automated Matching capability" (the
    # correct chunk, correct answer) was rejected outright this way, sending
    # the whole question to a worse-scoring, wrong chunk instead. Skip
    # leading whitespace within the span before looking up its block, so
    # boundary noise isn't treated as the answer's real position.
    content_start = start
    while content_start < end and chunk_text[content_start].isspace():
        content_start += 1
    hit = block_at(blocks, content_start) or block_at(blocks, max(0, end - 1))
    if hit is None:
        return None
    block_start, block_end, block_type = hit
    if block_type not in ANSWERABLE_BLOCK_TYPES:
        return None
    if block_type == BLOCK_PROSE and not SENTENCE_END.search(chunk_text[block_start:block_end]):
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


def _clean_list_line(line: str) -> str:
    """Strip the leading bullet/number marker and a trailing Markdown
    line-continuation backslash -- both are source formatting, not content."""
    return LIST_LINE_INDENT.sub("", line).strip().rstrip("\\").strip()


def _clean_list_block(block_text: str) -> str:
    cleaned = [_clean_list_line(line) for line in block_text.splitlines()]
    return "\n".join(line for line in cleaned if line)


def extract_list_item(block_text: str, start: int, end: int) -> str:
    items = split_list_items(block_text)
    containing = [it for it in items if it[0] <= start and end <= it[1]]
    if containing:
        item_start, item_end = min(containing, key=lambda it: it[1] - it[0])
    else:
        # The span didn't sit inside any single item -- it straddles two or
        # more (e.g. the model answered with the whole list). Union the
        # items it overlaps instead of picking one arbitrarily; picking the
        # shortest overlapping item, as this used to, returns whichever
        # bullet happens to be shortest rather than what was actually answered.
        overlapping = [it for it in items if it[0] < end and it[1] > start] or items
        item_start = min(it[0] for it in overlapping)
        item_end = max(it[1] for it in overlapping)
    return _clean_list_block(block_text[item_start:item_end])


# The single-underscore alternative used to be (?<!_)_([^_]+?)_(?!_), which
# only ruled out being adjacent to ANOTHER underscore -- not adjacent to an
# ordinary word character. That let it match straight through a technical
# identifier containing two underscores, like "...algorithms: IN_MEMORY,
# PARTIAL_FETCH, and..." -- the first "_" in IN_MEMORY opened the "emphasis"
# span and the next "_" anywhere later in the text (in PARTIAL_FETCH) closed
# it, silently deleting both underscores from unrelated words in between.
# Markdown itself treats an underscore next to a word character as not
# starting emphasis for exactly this reason (CommonMark's "intraword
# emphasis" rule) -- requiring a non-word character (or start/end of text) on
# the outside of each delimiter reproduces that, and also stops the match
# from crossing a paragraph break.
INLINE_MARKDOWN = re.compile(r"\*\*(.+?)\*\*|__(.+?)__|(?<!\*)\*([^*\n]+?)\*(?!\*)|(?<!\w)_([^_\n]+?)_(?!\w)|`(.+?)`")


def strip_inline_markdown(text: str) -> str:
    """Answers are extracted straight from the source Markdown, so emphasis
    markers ride along in the raw text (e.g. "**Configure Ops Process**").
    Render the emphasized text plainly instead of showing the asterisks."""
    return INLINE_MARKDOWN.sub(lambda m: next(g for g in m.groups() if g is not None), text)


# A request to enumerate a whole list ("what are the five steps", "list the
# prerequisites") cannot be satisfied by extracting one span -- extractive QA
# only ever picks a single contiguous answer, so asking it to represent "all
# N items" returns just whichever one item it latches onto (see "what are the
# five steps to get started" -> just step 1, at a tellingly low confidence
# score, because the model itself has no good single-span answer to give).
# Recognize this question shape and return the whole list block instead of
# narrowing to the model's extracted span.
ENUMERATION_QUESTION = re.compile(
    r"^\s*(?:"
    r"what\s+are\s+(?:the\s+|all\s+(?:the\s+)?)?(?:\w+\s+)?"
    r"(?:steps|ways|stages|phases|types|methods|options|features|components|requirements|prerequisites|terms|rules)\b"
    r"|list\s+(?:all\s+|the\s+)?"
    r")",
    re.IGNORECASE,
)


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
    cross_encoder_scores = {}
    if merged:
        # Final ranking is decided by the cross-encoder's reading of each
        # candidate against the question -- genuine relevance, not literal
        # word overlap (BM25's rank) or independent vector similarity (the
        # bi-encoder's rank). Both of those still matter for *finding*
        # candidates in the first place; this step decides which of them
        # actually means what the question is asking.
        scored = rerank_by_meaning(question, merged)
        cross_encoder_scores = {row[0]: score for row, score in scored}
        top = [row for row, _ in scored[:limit]]

        # A chunk found only by meaning (no shared vocabulary) can rank below
        # keyword-matched chunks that just happen to share a common word without
        # being truly relevant. Guarantee the single best semantic match always
        # reaches RoBERTa at least once, rather than being silently crowded out.
        if best_semantic_only and best_semantic_only[0] not in {r[0] for r in top}:
            top = top[:-1] + [best_semantic_only]
            cross_encoder_scores.setdefault(best_semantic_only[0], 0.0)

    top_ids = {row[0] for row in top}
    return {
        "bm25_ranked": [row[0] for row in fts_rows],
        "semantic_ranked": [row[0] for row in semantic_rows],
        "hybrid_top": top,
        "hybrid_semantic_origin_ids": {cid for cid in semantic_ids if cid in top_ids},
        "cross_encoder_scores": cross_encoder_scores,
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


# --- Answer comprehension & rephrasing --------------------------------------
# The reader above only locates and grounds an answer -- it points at a span
# of the source Markdown and the gates above it (term coverage, must-have
# term, block eligibility, isolation re-check) decide *whether* that span is
# trustworthy, and the extraction step above (extract_paragraph et al.)
# decides how much surrounding text is actually in scope. What's left for
# this step is purely presentational: reword that already-scoped passage.
#
# An earlier version of this used an instruction-tuned text-to-text model
# (QA-prompted with the question *and* the passage, told to answer only what
# was asked) instead of a plain paraphraser, specifically so a multi-fact
# sentence could be narrowed to just the one relevant fact ("who makes
# ReconX" against a sentence naming the vendor, the platform, and the
# release year -> "3Cortex" alone). In practice that same QA-style prompting
# made the rewrite unreliable in the other direction: told to give "only the
# specific fact," it just as often trimmed a single-topic sentence down to a
# sub-clause fragment, or -- reworded to ask for a complete answer instead --
# regularly dropped a fact it was supposed to keep, both confirmed against
# real answers from this app's own data. A dedicated paraphrase model has no
# notion of the question, so it can't do the multi-fact narrowing trick, but
# it reliably reworks a passage in full instead of gambling on how much of it
# to keep -- confirmed against a range of this app's real single- and
# multi-sentence passages. Scoping to what's relevant is handled entirely
# upstream now (one sentence by default, more only when the question asked
# for it), so this step no longer needs to understand the question at all.
PARAPHRASE_MODEL_NAME = os.getenv("PARAPHRASE_MODEL", "humarin/chatgpt_paraphraser_on_T5_base")

_synthesis_model = None
_synthesis_lock = Lock()


def get_synthesizer():
    global _synthesis_model
    if _synthesis_model is None:
        with _synthesis_lock:
            if _synthesis_model is None:
                from transformers import pipeline
                _synthesis_model = pipeline("text2text-generation", model=PARAPHRASE_MODEL_NAME)
    return _synthesis_model


def _word_stem(word: str) -> str:
    """A cheap 5-character-prefix stem -- enough to treat "algorithm" and
    "algorithms", or "match" and "matching", as the same word for the
    faithfulness check below, without pulling in a real stemmer."""
    return word[:5] if len(word) > 5 else word


def _hard_facts(text: str):
    """Numbers and proper-noun-like tokens (a name, a role, a technical
    identifier -- capitalized in the source, or containing a digit or
    underscore). A word-for-word overlap check (an earlier version of this)
    can't tell a genuine paraphrase (a synonym for the same idea) apart from
    a fabricated new fact -- it rejected both equally, since a real
    paraphrase's whole point is using different ordinary words. Confirmed
    against this app's own data: a faithful, complete rewrite of "a user
    needs PlatformX access... such as Operations User or Admin" into
    "PlatformX access is necessary for a user account with an appropriate
    role, such as Operations User or Admin" was being rejected purely for
    saying "necessary" instead of "needs". Ordinary vocabulary is left
    unchecked here on purpose; only the words that name a specific count,
    entity, or identifier are -- those are the kind of thing a model could
    subtly get wrong (a different number, the wrong name) without it
    reading as an obvious error, and a paraphrase has no legitimate reason
    to reword them. The very first token is skipped: it's capitalized
    purely because it opens the passage, not because it's a proper noun."""
    tokens = re.findall(r"[A-Za-z0-9_]+", text)
    hard = set()
    for i, token in enumerate(tokens):
        low = token.lower()
        if low in STOPWORDS or (len(token) == 1 and token.isalpha()):
            continue
        if any(c.isdigit() for c in token) or (i > 0 and token[0].isupper()):
            hard.add(_word_stem(low))
    return hard


def _all_stems(text: str):
    return {_word_stem(t) for t in re.findall(r"[a-z0-9]+", text.lower())}


def _is_faithful(answer: str, context: str) -> bool:
    """True only if every hard fact (see `_hard_facts`) in `answer` also
    appears in `context`. The synthesis model is never fully trusted --
    same "verify, don't just instruct" pattern the extraction gates use --
    but what's verified is only the facts a paraphrase must not invent, not
    its choice of ordinary words."""
    answer_hard = _hard_facts(answer)
    if not answer_hard:
        return True
    return answer_hard <= _all_stems(context)


def _is_complete(answer: str, context: str) -> bool:
    """The mirror check to `_is_faithful`: true only if every hard fact in
    `context` also survives into `answer`. `_is_faithful` alone only rules
    out the model adding a new fact -- it says nothing about silently
    dropping one that was already there (a count, a named item)."""
    context_hard = _hard_facts(context)
    if not context_hard:
        return True
    return context_hard <= _all_stems(answer)


def synthesize_answer(context: str) -> str:
    """Reword `context` -- the exact passage extraction and gating already
    scoped to what's relevant -- in different words, without adding to it or
    dropping from it. Falls back to `context` unchanged if the paraphraser
    produces nothing usable, or if its rewrite doesn't pass both
    `_is_faithful` (nothing added) and `_is_complete` (nothing dropped) --
    a rephrase is a presentation layer, never a reason to alter or lose an
    answer that already cleared every retrieval/extraction gate. Length
    isn't asked for here: it's already decided by how much of the source
    extract_paragraph pulled in (one sentence by default, more when the
    question asked for it) -- the paraphraser reworks however much it's
    given."""
    text = context.strip()
    if not text:
        return context
    try:
        synthesizer = get_synthesizer()
        result = synthesizer(
            text, max_new_tokens=200, num_beams=5, do_sample=False,
            no_repeat_ngram_size=3, repetition_penalty=1.3,
        )
        answer = result[0]["generated_text"].strip()
    except Exception:
        logger.exception("SYNTHESIS failed, falling back to literal extracted text")
        return context
    if not answer:
        logger.debug("SYNTHESIS produced no answer -> using literal extracted text")
        return context
    if not _is_faithful(answer, text):
        logger.debug("SYNTHESIS answer=%r not traceable to the source passage -> using literal extracted text",
                     answer)
        return context
    if not _is_complete(answer, text):
        logger.debug("SYNTHESIS answer=%r dropped part of the source passage -> using literal extracted text",
                     answer)
        return context
    return answer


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
    r"(?:what|who)\s+(?:is|was|are|were)\s+\w+'?s\s"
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


# An explicit length instruction in the question itself ("define X in 3
# sentences", "explain in two sentences") overrides the normal one-sentence
# default -- both how much surrounding context gets pulled in and how long
# the rewrite is told to be.
SENTENCE_COUNT_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}
SENTENCE_COUNT_REQUEST = re.compile(
    r"\bin\s+(\d+|" + "|".join(SENTENCE_COUNT_WORDS) + r")\s+sentences?\b",
    re.IGNORECASE,
)


ELABORATION_REQUEST = re.compile(
    r"\b(?:in\s+detail|in\s+depth|thoroughly|fully|more\s+detail)\b", re.IGNORECASE
)
# Kept apart from ELABORATION_REQUEST (rather than adding "elaborate" to
# it) because "elaborate"/"elaborate on" is also matched by
# LEADING_INSTRUCTION_VERB below as one unit ("elaborate on X" -> "X") --
# matching it twice in two different regexes let the first one strip just
# "elaborate" and leave a dangling "on" in front of the subject.
ELABORATE_VERB = re.compile(r"\belaborate(?:\s+on)?\b", re.IGNORECASE)


def requested_sentence_count(question: str):
    """If the question explicitly asks for N sentences, return N. A vaguer
    elaboration request ("explain in detail", "elaborate on X", "in depth")
    maps to ELABORATE_FORWARD_SENTENCES + 1 -- there's no exact count to
    honor, but the intent ("more than the default one sentence") is the
    same. Else None -- the caller keeps the default single-sentence scope."""
    m = SENTENCE_COUNT_REQUEST.search(question)
    if m:
        token = m.group(1).lower()
        return int(token) if token.isdigit() else SENTENCE_COUNT_WORDS[token]
    if ELABORATION_REQUEST.search(question) or ELABORATE_VERB.search(question):
        return ELABORATE_FORWARD_SENTENCES + 1
    return None


# "explain X in 3 sentences" mixes a meta-instruction (how to answer) into
# the question text (what to answer). Left in, "explain" and "sentences"
# get treated as ordinary content words downstream: rarest_term can pick
# "explain" as the single must-have gating term (it's rare in the corpus
# purely because it's never actually *in* the documentation) and reject the
# correct chunk outright, and QUESTION_DEFINITION's "what is X" capture
# swallows the whole trailing clause as if it were part of X, prefixing
# "Explain in 3 sentences: " onto the answer. Only strip when a sentence
# count was actually requested -- an ordinary question keeps its wording.
INSTRUCTION_VERBS = re.compile(r"\b(?:explain|describe|elaborate(?:\s+on)?|define)\b[,:]?\s*", re.IGNORECASE)
LEADING_INSTRUCTION_VERB = re.compile(r"^\s*(?:explain|describe|elaborate(?:\s+on)?|define)\b[,:]?\s*", re.IGNORECASE)
WH_QUESTION = re.compile(r"^\s*(?:what|who|which|when|where|why|how)\b", re.IGNORECASE)


def strip_instruction_phrasing(question: str) -> str:
    if requested_sentence_count(question) is None:
        return question
    cleaned = SENTENCE_COUNT_REQUEST.sub("", question)
    cleaned = ELABORATION_REQUEST.sub("", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,:")
    if WH_QUESTION.match(cleaned):
        cleaned = INSTRUCTION_VERBS.sub("", cleaned)
    else:
        # "explain X in detail" has no wh-word to begin with -- deleting
        # "explain" would leave a bare noun phrase ("X"), and the extractive
        # QA model needs actual question phrasing to match against, not a
        # keyword list (confirmed: it derails onto an unrelated chunk when
        # fed one). Turn it into a proper question instead of just trimming.
        subject = LEADING_INSTRUCTION_VERB.sub("", cleaned).strip(" ,:")
        cleaned = f"what is {subject}" if subject else cleaned
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,:")
    return cleaned or question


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


def extract_paragraph(text: str, start: int, end: int, context_sentences: int = PARAGRAPH_CONTEXT_SENTENCES,
                       bounds=None, forward_sentences: int = 0) -> str:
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
    # forward_sentences (an explicit "in N sentences" request) only extends
    # the passage forward from the hit -- a definition should read as "X is
    # Y, because Z", not backfill unrelated sentences that happen to precede
    # the answer span.
    hi = min(len(spans) - 1, max(hits) + context_sentences + forward_sentences)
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
    reset_spellchecker()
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


def _normalize_heading(text: str) -> str:
    text = re.sub(r"^#+\s*", "", text.strip().lower())
    text = re.sub(r"[^a-z0-9 ]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def find_chunk_by_name(question: str):
    """If `question` is (almost) exactly a chunk's heading or id -- the user
    typed a section name into the ask bar instead of a question, e.g. "Key
    Capabilities" -- return that chunk's (source_file, heading, id, text) so
    its full content can be returned directly. The QA-extraction pipeline
    below needs real question phrasing to extract a span from; fed a bare
    heading name it finds nothing to extract, and every such lookup came
    back "not found" even though the section obviously exists verbatim.
    Confirmed live against every heading in reconX_1.md before this existed:
    all eight came back "not found"."""
    normalized = _normalize_heading(question)
    if not normalized:
        return None
    with connection() as db:
        rows = db.execute("SELECT id, source_file, heading, text FROM chunks WHERE enabled = 1").fetchall()
    for cid, source_file, heading, text in rows:
        if cid.lower() == question.strip().lower() or _normalize_heading(heading) == normalized:
            return source_file, heading, cid, text
    return None


# transformers' QuestionAnsweringPipeline defaults max_seq_len to 384 (not
# the model's full 512-token position capacity) -- kept explicit here, not
# implicit, so a future transformers upgrade changing that default can't
# silently change this app's behavior without the app noticing. MAX_WORDS is
# tuned to stay under this budget so chunks never trigger internal doc_stride
# windowing -- confirmed against the installed transformers version's
# QuestionAnsweringPipeline.postprocess(): when the same answer text is
# extracted from two overlapping windows, their scores are SUMMED, not
# averaged or max'd (each window's own softmax already sums to 1 on its own,
# so two confident windows agreeing can push a combined score above 1.0) --
# an invalid, non-comparable confidence value. This isn't corrected upstream
# in the library; avoiding windowing entirely is the only reliable guard.
QA_MAX_SEQ_LEN = 384
SPAN_TOP_K = 4


def _warn_if_would_window(question: str, candidates) -> None:
    """Log a warning (does not block or alter the answer) if any candidate
    chunk would push (question, chunk) over QA_MAX_SEQ_LEN tokens once
    tokenized together, which would silently trigger the invalid-score
    windowing behavior described above. MAX_WORDS should make this
    unreachable in practice; this makes any future violation observable in
    the logs instead of silently producing an inflated confidence score."""
    tokenizer = get_model().tokenizer
    for chunk in candidates:
        length = len(tokenizer(question, chunk[4])["input_ids"])
        if length > QA_MAX_SEQ_LEN:
            logger.warning(
                "ASK   chunk=%s question+context is %d tokens > QA_MAX_SEQ_LEN (%d) -- "
                "the QA pipeline will window this chunk internally and its confidence "
                "score may not be a valid probability (see _warn_if_would_window)",
                chunk[0], length, QA_MAX_SEQ_LEN,
            )


def answer_question(question: str, debug_trace: dict | None = None):
    """Run the full retrieve -> gate -> extract pipeline for one phrasing of
    a question. Returns the answer payload dict, or None if nothing cleared
    every gate (including "no candidates at all").

    If `debug_trace` is a dict, it is populated in place with retrieval
    candidates, every n-best span the QA model proposed per chunk (with
    scores), the model's null/no-answer score per chunk, and which candidate
    was ultimately selected -- for inspection via /api/ask's optional
    `"debug": true` request field. Never populated or returned by default,
    so normal responses are unaffected."""
    sentence_count = requested_sentence_count(question)
    question = strip_instruction_phrasing(question)
    debug = retrieve_debug(question)
    candidates, semantic_ids = debug["hybrid_top"], debug["hybrid_semantic_origin_ids"]
    cross_encoder_scores = debug.get("cross_encoder_scores", {})
    # A chunk BM25 found too (so it isn't "semantic-only") can still be a
    # synonym/paraphrase match rather than a real lexical one -- e.g. a
    # question about "the animal" that only lexically shares "Edwin" with a
    # chunk whose real subject is "the cat". semantic_ranked is every chunk
    # that independently cleared the same similarity floor used elsewhere
    # (SEMANTIC_MIN_SIMILARITY), regardless of how it was retrieved; treat
    # that as "semantically backed" for gating, not just semantic-only-origin.
    # The cross-encoder's own relevance judgment (CROSS_ENCODER_STRONG_MATCH)
    # is folded in the same way -- it reads question and chunk together, so a
    # strong score is direct evidence of meaning-level relevance even when
    # neither bag-of-words matching nor independent embedding similarity
    # picked up on it.
    semantically_backed_ids = (
        semantic_ids
        | set(debug["semantic_ranked"])
        | {cid for cid, score in cross_encoder_scores.items() if score >= CROSS_ENCODER_STRONG_MATCH}
    )
    logger.debug("ASK   candidates=%d (semantic_origin=%d, semantically_backed=%d)",
                 len(candidates), len(semantic_ids), len(semantically_backed_ids))
    for i, c in enumerate(candidates, 1):
        origin = "semantic" if c[0] in semantic_ids else "keyword"
        logger.debug("ASK     [%d] %s | heading=%r | via=%s | meaning_score=%.4f",
                     i, c[0], c[2], origin, cross_encoder_scores.get(c[0], 0.0))
    if not candidates:
        logger.info("ASK   result=NOT_FOUND reason=no_match")
        return None
    query_terms = significant_terms(question)
    required_terms = (len(query_terms) + 1) // 2
    must_have = rarest_term(query_terms)
    logger.debug("ASK   query_terms=%s required_terms=%d must_have=%r", query_terms, required_terms, must_have)
    _warn_if_would_window(question, candidates)
    qa = get_model()
    results = qa(
        question=[question] * len(candidates),
        context=[chunk[4] for chunk in candidates],
        handle_impossible_answer=True,
        top_k=SPAN_TOP_K,
        batch_size=RETRIEVAL_LIMIT,
    )
    if isinstance(results, dict):
        results = [results]
    # Each element is either a single dict (only one candidate span existed
    # for that chunk) or a list of up to SPAN_TOP_K dicts sorted best-first
    # (see QuestionAnsweringPipeline.postprocess). Normalize to always be a
    # list so the gating loop below can fall through to the 2nd/3rd-best span
    # in a chunk instead of discarding the whole chunk the moment its single
    # best span fails a gate for a reason unrelated to whether the chunk is
    # actually right (wrong block, failed isolation re-check, etc).
    results = [r if isinstance(r, list) else [r] for r in results]
    if debug_trace is not None:
        debug_trace["query_terms"] = query_terms
        debug_trace["must_have"] = must_have
        debug_trace["candidates"] = [
            {
                "chunk_id": c[0],
                "heading": c[2],
                "origin": "semantic" if c[0] in semantic_ids else "keyword",
                "meaning_score": cross_encoder_scores.get(c[0], 0.0),
                "spans": [{"answer": r.get("answer", ""), "score": r.get("score")} for r in cr],
                "null_score": next((r["score"] for r in cr if r.get("answer", "") == ""), None),
            }
            for cr, c in zip(results, candidates)
        ]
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
        for chunk_results, chunk in zip(results, candidates):
            # Try this chunk's spans best-first. A lower-ranked span getting a
            # chance here is exactly the case a chunk being right but its
            # single best span failing a gate for an unrelated reason (wrong
            # block, failed isolation re-check) used to be indistinguishable
            # from the chunk itself being wrong -- both used to just move on
            # to the next *chunk*. Now every gate below applies per span, not
            # per chunk, before giving up on this chunk.
            for result in chunk_results:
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
        if match:
            break
    if match is None:
        logger.info("ASK   result=NOT_FOUND reason=no_candidate_passed_all_gates")
        if debug_trace is not None:
            debug_trace["selected"] = None
        return None
    result, chunk, block = match
    if debug_trace is not None:
        debug_trace["selected"] = {
            "chunk_id": chunk[0], "answer": result.get("answer", ""), "score": result.get("score", 0.0),
        }
    block_start, block_end, block_type = block
    # sentence_count (from the raw, pre-strip_instruction_phrasing question)
    # only makes sense for a prose answer -- a raw value or a list is
    # already shaped by the question, not by a sentence count -- so it's
    # only acted on in the "paragraph" branch below.
    if wants_short_value(question):
        extraction_mode = "raw_value"
        paragraph = result["answer"].strip().strip(",;: ")
    elif block_type == BLOCK_LIST and ENUMERATION_QUESTION.match(question):
        extraction_mode = "list_full"
        paragraph = _clean_list_block(chunk[4][block_start:block_end])
    elif block_type == BLOCK_LIST:
        extraction_mode = "list_item"
        paragraph = extract_list_item(chunk[4][block_start:block_end], result["start"] - block_start, result["end"] - block_start)
    elif sentence_count:
        # An explicit "in N sentences" / "elaborate" request narrows the
        # scope to exactly that many sentences forward from the match --
        # this can be *less* than the whole block, unlike the default below.
        extraction_mode = "paragraph"
        paragraph = extract_paragraph(chunk[4], result["start"], result["end"], bounds=(block_start, block_end),
                                       forward_sentences=max(0, sentence_count - 1))
    else:
        extraction_mode = "paragraph"
        # Default is the whole block the matched sentence sits in, not just
        # that one sentence -- retrieval and gating above already confirmed
        # this chunk is relevant to the question, so the rest of its
        # paragraph is relevant too, not noise to trim away. (Confirmed
        # live: scoping to one sentence by default read as "only 1 line"
        # even for questions squarely about that whole section.)
        paragraph = chunk[4][block_start:block_end]
    paragraph = strip_inline_markdown(paragraph)
    logger.info("ASK   result=FOUND chunk=%s heading=%r extraction_mode=%s confidence=%.4f answer=%r",
                chunk[0], chunk[2], extraction_mode, float(result["score"]), paragraph)
    # "raw_value" is already a minimal fact (a number, a name, a date) with
    # no hard fact of its own for _is_faithful/_is_complete to police (those
    # only check numbers/names, and a bare value like "three algorithms" IS
    # just a number and a common noun) -- confirmed live, a paraphraser given
    # nothing but "three algorithms" padded it into "Among the three
    # algorithms, there are three that can be used," which is faithful and
    # complete by the checks below but a worse answer. Every other mode gets
    # reworded, gated by "_is_faithful" (nothing added) and "_is_complete"
    # (nothing dropped) -- an answer failing either falls back to the
    # literal extracted text rather than risk altering a fact. Length was
    # already decided above (one sentence by default, more when the
    # question asked for it via forward_sentences); synthesize_answer just
    # reworks whatever scope was handed to it.
    rephrased = paragraph if extraction_mode == "raw_value" else synthesize_answer(paragraph)
    # The subject label ("ReconX: ...") is applied after synthesis, not
    # before -- feeding the paraphraser a "Subject: sentence" fragment
    # instead of a plain sentence was confirmed to make it invent an
    # unsupported claim to round out what then read like a glossary entry
    # (a real example: "SAYA: ReconX is..." got paraphrased into "...is
    # SAYA's flagship offering", a claim nowhere in the source). Applied
    # here, it only labels the already-clean rewrite (or, on a synthesis
    # fallback, the literal text) and is skipped if that text already opens
    # with the subject, which a natural paraphrase often does.
    if extraction_mode not in ("raw_value", "list_item", "list_full"):
        subject = definitional_subject(question)
        if subject:
            rephrased = lead_with_subject(rephrased, subject, chunk[2], chunk[4])
            paragraph = lead_with_subject(paragraph, subject, chunk[2], chunk[4])
    return {
        "answer": rephrased,
        "answer_literal": paragraph,
        "confidence": round(float(result["score"]), 4),
        "source_file": chunk[1],
        "heading": chunk[2],
        "chunk_id": chunk[0],
    }


@app.post("/api/ask")
def ask():
    body = request.get_json(silent=True) or {}
    raw_question = body.get("question", "").strip()
    # Diagnostic-only: never sent by the frontend, so normal UI behavior is
    # unaffected. Callers (the eval harness, curl, etc.) can opt in with
    # {"debug": true} to get candidate spans/scores/null-scores/selected-gate
    # info back in the response instead of only in app.log.
    want_debug = bool(body.get("debug"))
    logger.info("ASK question=%r", raw_question)
    if not raw_question:
        return jsonify({"error": "Enter a question."}), 400
    question = correct_spelling(raw_question)
    if question != raw_question:
        logger.debug("ASK   spelling-corrected %r -> %r", raw_question, question)
    named_chunk = find_chunk_by_name(raw_question) or find_chunk_by_name(question)
    if named_chunk:
        source_file, heading, cid, text = named_chunk
        logger.info("ASK   result=FOUND (direct heading/id match) chunk=%s heading=%r", cid, heading)
        body_text = strip_inline_markdown(re.sub(r"^#+[^\n]*\n+", "", text, count=1))
        return jsonify({
            "answer": synthesize_answer(body_text),
            "answer_literal": body_text,
            "confidence": 1.0,
            "source_file": source_file,
            "heading": heading,
            "chunk_id": cid,
        })
    debug_trace = {} if want_debug else None
    payload = answer_question(question, debug_trace=debug_trace)
    # A trailing '?' occasionally tips a low-confidence, prose-less chunk
    # (e.g. a bare heading + list) over the model's impossible-answer
    # threshold, even though the same question without it extracts fine --
    # confirmed empirically across the full eval set: retrying without '?'
    # only when the first attempt found nothing gains a case with zero
    # regressions (unlike always stripping it, which nets worse overall).
    if payload is None and question.endswith("?"):
        retry_question = question[:-1].rstrip()
        if retry_question:
            logger.debug("ASK   retrying without trailing '?': %r", retry_question)
            retry_debug_trace = {} if want_debug else None
            payload = answer_question(retry_question, debug_trace=retry_debug_trace)
            if want_debug:
                debug_trace = {"retried_without_question_mark": retry_debug_trace}
    if payload is None:
        response = {"answer": None, "message": "I could not find that information in the uploaded Markdown files."}
        if want_debug:
            response["debug"] = debug_trace
        return jsonify(response)
    if question != raw_question:
        payload["corrected_question"] = question
    if want_debug:
        payload["debug"] = debug_trace
    return jsonify(payload)


init_db()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
