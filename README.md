# Markdown Answer Desk

A local Markdown question-answering app using `deepset/deberta-v3-large-squad2`. Uploaded files, chunks, indexes, and inference remain on this computer.

## Run

From this folder in Command Prompt:

```cmd
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000 in a browser. The first question downloads and loads the model if it is not already cached.

For a threaded local server, use Waitress instead of Flask's development server:

```cmd
waitress-serve --listen=127.0.0.1:5000 app:app
```

## Use

1. Choose one or more `.md` files with **Add Markdown**.
2. Review or edit the generated chunks.
3. Click **Save chunk** to write changes to `data/chunks.json` and the local SQLite index.
4. Disable chunks that should not be searchable.
5. Ask a question. Answers include the source file, heading, chunk ID, and confidence.

Retrieval is meaning-first: BM25 keyword search and a sentence-embedding model both propose candidate chunks, then a cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) reads the question and each candidate together to rank them by what they actually mean in light of the question, not by which words they happen to share. A strong cross-encoder or embedding match can also clear a chunk that shares little or no vocabulary with the question, so paraphrased questions are still answered from the right passage. The reader receives only retrieved chunks. When no usable answer is found, the app reports that the information was not found in the uploaded Markdown files.

Before any of that, the question itself is spell-corrected (`pyspellchecker`, seeded with every word in your own uploaded files so domain terms and proper nouns are never "corrected" away) -- a typo no longer has to exactly match nothing. The API response includes `corrected_question` when a correction was made.

The extracted passage is then handed back to a small instruction-following model (`google/flan-t5-base`, override with `ANSWER_MODEL`) together with the actual question, and asked to answer using only that passage -- so if the passage says more than the question asked, only the relevant fact comes back, in a natural, rephrased sentence, not the whole passage reworded. This comprehension step never decides *whether* an answer exists -- that's still entirely the extraction and gating logic's job, which is what lets the app abstain -- it only decides how to present an answer already confirmed to be there. The exact text the reader actually extracted from your Markdown is still returned as `answer_literal` so you can verify the final answer against the real source. Short single-value answers (a number, a name, a date) and full-list enumerations ("what are the five steps") are returned as-is, unrephrased -- rewording has nothing to add for a bare value, and a generative rewrite of a complete list risks silently dropping an item.

The chunk editor loads at most 100 chunks per request (up to 250 when requested), while the search endpoint can search the complete local index.

## Fine-tune

Create a SQuAD 2.0-style JSON dataset: a list of objects with `question`, `context`, and `answers` fields. `data/training_template.json` has two worked examples pulled straight from this project's own `data/chunks.json` — copy its shape for new entries.

- `context` must be the **exact chunk text** as stored in `data/chunks.json` (including raw Markdown like `**bold**` and `-   `), since that's the literal string the app hands the reader at inference time. Copy it verbatim rather than retyping or cleaning it up.
- `answers.text` is a one-item list with the exact answer substring, and `answers.answer_start` is a one-item list with that substring's character offset **inside `context`** (`context.index(answer_text)` in Python). An off-by-one offset silently trains the model on the wrong span.
- For unanswerable examples (the question isn't addressed by that context), use `"answers": {"text": [], "answer_start": []}` — both lists empty, not an empty `{}` object. `train.py` checks whether `answer_start` is empty to treat the example as unanswerable; a bare `{}` will throw a `KeyError`.
- Include a healthy mix of unanswerable examples — that's what teaches the model to abstain instead of guessing, which is the behavior this app depends on.

Once you have a real dataset, run:

```cmd
python train.py training.json output\deberta-markdown-qa
```

To use the fine-tuned model for answering, set its local path before starting the server:

```cmd
set QA_MODEL=C:\Users\sriya\final\output\deberta-markdown-qa
waitress-serve --listen=127.0.0.1:5000 app:app
```

For production use, review confidence thresholds against held-out documents. Extractive QA cannot guarantee factual correctness; its answer must always be checked against the returned source chunk.

## Evaluate retrieval

Measure the retrieval pipeline (BM25, semantic, and the cross-encoder-reranked hybrid merge that actually feeds the reader) against a labeled question set, using the same `retrieve_debug()` / `retrieve()` code the app runs in production:

```cmd
python eval\evaluate_retrieval.py
python eval\evaluate_retrieval.py --verbose
python eval\evaluate_retrieval.py --category numerical --verbose
python eval\evaluate_retrieval.py --out eval\results\latest.json
```

The test set lives in `eval/dataset.json` (`question`, `category`, `expected_chunk` -- `null` for unanswerable questions). It reports Recall@1/3/4 for BM25, semantic, and hybrid separately, overall and per category, and for unanswerable questions checks that `/api/ask` actually abstains rather than forcing an answer. Add `--no-abstention-check` to skip that check and avoid loading RoBERTa for a faster retrieval-only run.

## Local data

- Uploaded files: `data/markdown/`
- Editable chunk export: `data/chunks.json`
- Search database: `data/chunks.db`
