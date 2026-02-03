# RAG Learning System

End-to-end RAG (Retrieval-Augmented Generation) system for hands-on learning: document Q&A with multiple chunking strategies, SQLite chunk store, Chroma vector store, and evaluation.

## Quick start

1. Install: `pip install -r requirements.txt`
2. Place PDFs in `data/docs/`
3. Run a strategy: `python main_recursive.py` (or `main_semantic.py`, `main_token.py`, `main_fixed.py`, `main_hybrid.py`)
4. Optional: copy `.env.example` to `.env` and set `LLM_PROVIDER`, `OPENAI_API_KEY`, etc.
```python
python main_fixed_v2.py --ingest-only
python main_fixed.py --qa-only "why was akice crying ?"
```
## Chunking strategies

- **Semantic** – `main_semantic.py`
- **Recursive** – `main_recursive.py`
- **Token-based** – `main_token.py`
- **Fixed-size** – `main_fixed.py`
- **Hybrid** – `main_hybrid.py`

Chunks are stored in SQLite (`data/chunks.db`) before embedding; each strategy uses its own Chroma collection for comparison.

## Evaluation

Run eval across all strategies and get a comparison table:

```bash
python -m eval.run_eval
```

Requires a labeled or synthetic eval set in `eval/data/` (see `eval/dataset.py`).

## Error analysis

- **Wrong or irrelevant chunks retrieved** – Query–document gap; chunk boundaries cutting key info; k too small or too large. Inspect retrievals: for a failing query, log top-k chunks; if none are relevant, fix retrieval (chunking, k, embeddings, or query).
- **Right chunk retrieved but wrong answer** – Prompt not emphasizing “use only context”; model ignoring context. Try a stronger system prompt or reduce k to reduce noise.
- **Hallucination** – Model adds facts not in context. If the model cites a fact not in the context, treat it as a hallucination. Use eval faithfulness; strengthen “only use context” and “say I don’t know if not in context.”
- **No answer when answer exists** – Over-strict retrieval (score threshold, k) or chunking removed the answer. Lower score threshold or increase k; try a different chunking strategy or overlap.

**Debugging retrieval vs generation:** (1) Inspect top-k chunks for a failing query; if none are relevant, the issue is retrieval. (2) Ablation: replace the model answer with the first chunk only; if that would be correct, the problem is generation. (3) Use eval: low retrieval recall → fix retrieval; high recall but low faithfulness → fix generation/prompt.

## Chunking comparison

Run `python -m eval.run_eval` on the same eval set for all five strategies. The script prints a comparison table (recall@1, recall@3, recall@5, MRR, faithfulness, answer_relevance per strategy).

- **How to interpret:** Higher recall@k means retrieval surfaces the right chunk more often; higher faithfulness means answers stay grounded in context. The best strategy can differ by corpus (e.g. semantic for topic-heavy docs, recursive for narrative).
- **Low recall** – Try another strategy (e.g. recursive or semantic), increase overlap in chunking, or increase k. Inspect chunk boundaries and counts in SQLite (`data/chunks.db`) via `chunk_store.chunk_count_by_strategy()` or a DB viewer.
- **Iteration:** Change one lever at a time (chunk size, overlap, k, strategy), re-run eval, and compare metrics in the table or in `--output` JSON.

## Project layout

- `src/` – config, loaders, chunking, chunk_store, embeddings, store, retriever, prompts, chain, query
- `scripts/` – ingest, run_qa
- `main_*.py` – entry points per chunking strategy
- `eval/` – dataset, retrieval/generation metrics, run_eval
- `data/docs/` – input PDFs; `data/chroma_db/` – Chroma; `data/chunks.db` – SQLite chunks

## Production-oriented concepts (intro)

- **Caching** – Cache embeddings for repeated queries or the same document set; cache LLM responses for identical (query, context_hash). Reduces cost and latency.
- **Metadata and filtering** – Store source, page, section in chunk metadata; filter by metadata before or after vector search (e.g. “only search in doc X”) to narrow scope and improve relevance.
- **Reranking** – Retrieve more (e.g. 20), then rerank with a cross-encoder or LLM to get top 4. Improves precision at higher compute.
- **Query rewriting** – Expand or rewrite the user query (e.g. HyDE, multi-query) to improve retrieval, especially for short or ambiguous queries.
- **Observability and tracing** – Log queries, retrieved doc IDs, token usage, latency; use LangSmith or OpenTelemetry to trace chain steps. Critical for debugging and cost control.
- **Cost vs quality** – Larger k and bigger context mean more tokens and cost; smaller k may miss context. Balance with eval (faithfulness, relevance) and set budgets.

## Extensibility

- **Multi-document sources** – Add more loaders (DOCX, web, Notion); store `source` in metadata; filter by source in the retriever; same pipeline.
- **Streaming** – Use `chain.stream()` instead of `invoke()`; stream tokens to the client. Same chain, different invocation.
- **Hybrid search** – Add a keyword (BM25) path; combine vector and keyword scores (e.g. reciprocal rank fusion) in a custom retriever; LangChain `EnsembleRetriever`.
- **Agent-based RAG** – Use LangGraph: node “retrieve” → “generate” → optional “search again” if confidence is low or “answer”. Adds a loop and tool-calling.
- **LangGraph workflows** – Model multi-step RAG (retrieve → summarize chunks → generate) or query routing (factual → RAG, other → general LLM) as a state graph.

Keep the pipeline modular (loaders, retriever, prompt, chain) so these extensions plug in without rewriting the core.

## Create Vector Index in mongo db

![img.png](img.png)

![img_1.png](img_1.png)

Here is the previous result in Markdown format:
MarkDown
### Choosing the Right Similarity Method

* Check Embedding Model Guidance:
    * Most provided embedding models will recommend a similarity method based on what was used during training.
    * Embedding models are often optimized with a specific similarity measure that aligns with their training process, ensuring the best performance.

* If No Guidance is Provided:
    * If your vectors are normalized: start with Dot Product.
        + Dot product is a computationally cheaper operation compared to cosine similarity and is efficient when vectors are of unit length.
    * If your vectors are not normalized: Evaluate Cosine Similarity or Euclidean Distance in the next step.

* Evaluate the Method:
    * Ensure the chosen method makes sense by evaluating the result using a sample query.
    * Get a list of query results with similarity scores and see if high similarity scores correspond to reasonable results.

## Using Multiple Vector Fields

* Evaluate different embedding models by creating a vector field for each of the models you are testing.
* Remove unused vector fields after you've chosen an embedding model and are moving to production.

### Example
```json
Vector Field 1: "path": "raw_text_text_embedding_3_large", "numDimensions": 3072
Vector Field 2: "path": "raw_text_google_gecko_256", "numDimensions": 256
```
### How to Implement it
- Create the Index:
    - Define vector fields for each embedding model you want to transition between.
  - Configure each field with appropriate parameters (number of dimensions and similarity methods).
- Run Multiple Queries:
    - Execute queries on different vector fields within the same index.
  - Compare results to evaluate model performance.
## Selecting the Right Quantization for Your Vector Search Index
- Vector quantization can reduce the operational cost and latency of vector search, while maintaining the accuracy of the search.
- Note: Quantization is available only for 32-bit float vectors.
- Here's what to consider when choosing the quantization type:
  - **None** (Default): No quantization is applied, preserving full precision. Ideal if accuracy is critical, though it requires more storage.
  - **Scalar** Quantization: Converts 32-bit floats to int7. This reduces memory requirements substantially with minimal accuracy loss, offering a balance of cost efficiency and precision.
  - **Binary** Quantization: Converts floats into binary (0 or 1) for maximum memory savings and can improve query latency. Best for use cases where minor precision loss is acceptable, such as high-level categorization.
## Enhancing Query Performance with Filters
- We highly recommend using filters regardless of your use case to improve search efficiency and relevance.
- Filters reduce the number of documents against which to run similarity comparisons, which can decrease query latency and increase the accuracy of search results.
## Example: Filter on Tenant ID
- A database has 100 million vectors uniformly distributed across 10 thousand unique tenant IDs (each tenant has 10 thousand vectors).
- Without a filter, the query vector is compared to all 100 million vectors.
- With a filter, the query vector is only compared to the 10 thousand vectors associated with the specified tenant ID.
Code
