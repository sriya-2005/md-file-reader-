# Markdown Answer Desk

A local Markdown question-answering app using `deepset/roberta-base-squad2`. Uploaded files, chunks, indexes, and inference remain on this computer.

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

The reader receives only retrieved chunks. When no usable answer is found, the app reports that the information was not found in the uploaded Markdown files.

The chunk editor loads at most 100 chunks per request (up to 250 when requested), while the search endpoint can search the complete local index.

## Fine-tune

Create a SQuAD 2.0-style JSON dataset with `question`, `context`, and `answers` fields. Include unanswerable examples with an empty `answers` object. Then run:

```cmd
python train.py training.json output\roberta-markdown-qa
```

To use the fine-tuned model for answering, set its local path before starting the server:

```cmd
set QA_MODEL=C:\Users\sriya\final\output\roberta-markdown-qa
waitress-serve --listen=127.0.0.1:5000 app:app
```

For production use, review confidence thresholds against held-out documents. Extractive QA cannot guarantee factual correctness; its answer must always be checked against the returned source chunk.

## Evaluate retrieval

Measure the retrieval pipeline (BM25, semantic, and the hybrid merge that actually feeds RoBERTa) against a labeled question set, using the same `retrieve_debug()` / `retrieve()` code the app runs in production:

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
