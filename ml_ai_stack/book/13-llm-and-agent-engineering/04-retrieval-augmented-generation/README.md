# 13.4 Retrieval-augmented generation

> Track: **Core** · Time: ~90 min · Prerequisites: [13.3 Embeddings and vector search](../03-embeddings-and-vector-search/README.md), [13.1 Prompting](../01-prompting/README.md), [6.6 Evaluation metrics](../../06-classical-ml/06-evaluation-metrics/README.md)
>
> You will be able to: build a RAG pipeline (chunking, retrieval, prompt assembly with numbered sources, cited answers), measure the retriever with recall@k, hit@k and MRR, measure the answers with accuracy, abstention and a faithfulness check, and tell retrieval errors from generation errors.

**Origin.** Answering questions by first retrieving passages and then reading them goes back to open-domain question answering systems such as DrQA ([Chen et al. 2017](#references)). The name retrieval-augmented generation comes from Lewis et al. ([2020](#references)), who combined a dense passage retriever (DPR, [Karpukhin et al. 2020](#references)) with a BART sequence-to-sequence generator and fine-tuned the query encoder and the generator together. Today's common form, retrieving with a fixed index and pasting the results into an LLM prompt, keeps their idea and drops the fine-tuning.

## Why this matters

An LLM knows only what was in its training data, up to its cutoff, and it does not know your company handbook at all. Asked anyway, it will often produce a fluent, confident, wrong answer. Fine-tuning the handbook into the weights is slow, expensive and hard to update. RAG puts the relevant text into the prompt at question time instead: updating knowledge becomes updating an index, and every answer can point at its source. The catch is that a RAG system has two parts that fail in different ways. If you only look at final answers you cannot tell whether to fix the retriever or the prompt, and you will tune the wrong one.

## Intuition

An open-book exam. The student (the LLM) is allowed to bring a few pages. A librarian (the retriever) picks those pages from a big library. The student does well only if the librarian picked the right pages *and* the student reads them carefully and does not answer from vague memory. So you grade the librarian and the student separately.

```mermaid
flowchart LR
  subgraph Offline
    D[Documents] --> C[Chunk] --> I[Index]
  end
  subgraph Per question
    Q[Question] --> R[Retrieve top k chunks]
    I --> R
    R --> P[Assemble prompt: rules + numbered sources + question]
    P --> G[LLM]
    G --> A[Answer with citations]
  end
```

Four design choices decide most of the quality:

| Choice | Options | Trade-off |
| --- | --- | --- |
| Chunking | fixed word windows, with or without overlap; paragraphs; whole documents | small chunks are precise but can cut a fact in half; large chunks keep context but cost tokens and add distractors |
| Retriever | sparse (TF-IDF, BM25), dense embeddings, hybrid | chapter 13.3 and 13.5 |
| k and the context budget | how many chunks to paste | more chunks raise recall and cost, and can bury the answer |
| Prompt rules | answer only from sources, cite, abstain when unsure | without them the model mixes in unsupported memory |

## The idea, precisely

**Retrieval metrics.** For a question with set R of relevant chunks and retrieved top-k list T:

```text
recall@k = |R ∩ T| / |R|                      share of the relevant chunks retrieved
hit@k    = 1 if |R ∩ T| > 0 else 0            at least one relevant chunk retrieved
RR       = 1 / (rank of the first relevant chunk), 0 if none
```

Average each over questions; the mean of RR is the **mean reciprocal rank (MRR)**. MRR is 1 when the first relevant chunk is always ranked first and 0.5 when it is always second. For RAG, hit@k usually matters most: one chunk with the answer is enough. When chunks overlap, an answer can sit in two chunks, and recall@1 is then at most 0.5 even for a perfect retriever. Here a chunk counts as relevant if it contains the gold answer phrase, a cheap labelling rule; with human labels you would mark relevant chunks directly.

**Answer metrics.** For answerable questions, *accuracy* is the share of answers that contain the gold answer. For unanswerable questions, the right behaviour is to abstain, so we measure the *abstention rate*. **Faithfulness** (also called groundedness) asks whether every claim in the answer is supported by the sources it cites, whether or not it is correct ([Es et al. 2024](#references)). An answer can be correct and unfaithful (right from memory, wrong citation) or faithful and wrong (it quotes a source that does not answer the question).

**A lexical faithfulness check.** We use a cheap proxy: remove citations, take the answer's content words W (stopwords removed, plurals stripped) and the content words S of the cited sources, and call the answer faithful when |W ∩ S| / |W| ≥ 0.8. In production this check is usually done by an LLM judge or a natural language inference model that decides whether the source entails each claim (chapter [13.13](../13-evaluating-agents/README.md)). The lexical version is weaker (it cannot see a negation that flips meaning), but it is free, deterministic and catches invented numbers.

**Citation metrics.** A RAG answer is a list of statements, each with citations. [Liu et al. (2023)](#references) measure two things. *Citation recall* is the share of statements that are fully supported by the sources they cite. *Citation precision* is the share of citations that are relevant: a citation counts if its source supports the statement by itself, or if the cited sources support it together and dropping this one would break that. High recall with low precision means the answer is right but cites sources it does not need, so a reader has to check more than necessary. High precision with low recall means some claims have no support. *Faithfulness* in the RAGAS sense is the share of claims supported by the *retrieved context* as a whole, whether or not they cite it ([Es et al. 2024](#references)); an answer can be faithful but cite the wrong source, so the two differ. *Answer relevance* asks whether the answer addresses the question: an LLM writes the question(s) that the answer would answer, and the score is the mean cosine similarity between the original question and the regenerated ones. An evasive or off-topic answer yields questions unlike the original. Two axes remain that only people judge well: *fluency* (is it readable and coherent) and *perceived utility* (would the user find it helpful).

**Error attribution.** For each wrong answer, look at the retrieval: if no relevant chunk was in the prompt, it is a **retrieval error**; if one was there and the answer is still wrong, it is a **generation error**. The fix differs: chunking, the retriever or k for the first; the prompt, the model or the context order for the second.

## Build it

The code lives in [`src/rag_pipeline.py`](src/rag_pipeline.py); the knowledge base is [`data/handbook.md`](data/handbook.md), a fictional rider handbook for a made-up transit agency, and [`data/questions.json`](data/questions.json) holds 24 questions: 20 with a gold answer phrase and 4 that the handbook cannot answer. The generator is `FakeReader`, a **deterministic stand-in** for an LLM. It reads the numbered sources in the prompt, answers with the source sentence that shares the most content words with the question (at least two), cites it, and otherwise says it does not know. It is a weak reader on purpose, so that you can see generation errors as well as retrieval errors.

### Step 1: load and chunk

```python
from rag_pipeline import (IDK, FakeReader, TfidfRetriever, answer_metrics, build_messages,
                          chunk_by_paragraph, chunk_by_words, is_faithful, is_relevant,
                          load_handbook, load_questions, retrieval_metrics)

docs = load_handbook()
questions = load_questions()
print(len(docs), "documents,", sum(len(d.text.split()) for d in docs), "words;",
      len(questions), "questions")

chunks = [c for d in docs for c in chunk_by_paragraph(d)]
print(len(chunks), "paragraph chunks; first:", chunks[0])
windows = chunk_by_words(docs[0], size=40, overlap=15)
print([len(w.text.split()) for w in windows], "<- word counts of 40-word windows, 15 overlap")
```

Expected output:

```text
10 documents, 748 words; 24 questions
30 paragraph chunks; first: Chunk(id='fares#0', doc_id='fares', title='Fares and tapping', text='A single adult ride on any bus or train costs $2.40 and includes free transfers for 90 minutes after the first tap. Fares are the same at night as during the day.')
[40, 40, 40, 22] <- word counts of 40-word windows, 15 overlap
```

Each window starts 40 − 15 = 25 words after the previous one, so neighbouring windows share 15 words; the last window holds what is left. Overlap reduces the chance that a fact is cut in half, at the price of storing and retrieving repeated text.

### Step 2: retrieve

`TfidfRetriever` is the TF-IDF ranking from chapter 13.3 (via scikit-learn). It indexes each chunk as "title. text", so a paragraph that never repeats its topic's name can still be found by it.

```python
retriever = TfidfRetriever(chunks, with_title=True)
q = questions[3]
print(q)
for chunk, score in retriever.retrieve(q["q"], k=3):
    print(f"{score:.2f} {chunk.id:11} relevant={is_relevant(chunk, q)}  {chunk.text[:55]}...")
```

Expected output:

```text
{'q': 'How much does a monthly pass cost?', 'answer': '$82', 'doc': 'passes'}
0.39 passes#0    relevant=True  A day pass costs $6.50 and is valid for 24 hours from t...
0.38 passes#2    relevant=False  A pass belongs to one person and cannot be shared, even...
0.14 refunds#0   relevant=False  An unused pass can be refunded within 14 days of purcha...
```

### Step 3: assemble the prompt

The prompt has fixed rules in the system message and numbered sources in the user message. Numbering lets the model cite and lets your code check the citation.

```python
messages = build_messages(q["q"], retriever.retrieve(q["q"], k=3), max_context_words=400)
print(messages[0]["content"])
print("---")
print(messages[1]["content"])
```

Expected output:

```text
You answer questions about Port Aldin Transit using only the numbered sources. Cite the source of every claim as [n]. If the sources do not contain the answer, reply exactly: I don't know based on the provided sources.
---
Sources:
[1] (Travel passes) A day pass costs $6.50 and is valid for 24 hours from the first tap, not until midnight. A weekly pass costs $24 and a monthly pass costs $82.
[2] (Travel passes) A pass belongs to one person and cannot be shared, even within a family. Inspectors may ask for photo ID together with a monthly pass.
[3] (Refunds and delay compensation) An unused pass can be refunded within 14 days of purchase. A $2 administration fee is deducted from every refund.

Question: How much does a monthly pass cost?
```

`build_messages` adds sources in rank order until a word budget is used up, so a long chunk can push lower-ranked ones out. Real systems budget in tokens (chapter 13.8). Order matters too: models tend to use information at the start and end of a long context better than in the middle ([Liu et al. 2024](#references)), so put the best-ranked source first.

### Step 4: generate and check

```python
reader = FakeReader()
answer = reader(messages)
print(answer)
print("faithful:", is_faithful(answer, messages))

closed_book = build_messages(q["q"], [])            # no retrieval at all
print(reader(closed_book))
```

Expected output:

```text
A weekly pass costs $24 and a monthly pass costs $82. [1]
faithful: True
I don't know based on the provided sources.
```

Without retrieval our honest reader abstains. A real LLM without retrieval would usually answer anyway, from whatever its training data suggests about transit passes. Here is a reader that does that, `guess_when_unsure=True`:

```python
guesser = FakeReader(guess_when_unsure=True)
wifi = "Is there wifi on the trains?"
m = build_messages(wifi, retriever.retrieve(wifi, k=3))
answer = guesser(m)
print(answer, "| faithful:", is_faithful(answer, m))
```

Expected output:

```text
Yes, that costs $3.00 on all services [1]. | faithful: False
```

The answer is fluent, cites a source, and is made up: "$3.00" appears in none of the sources. The citation is what makes this catchable automatically.

### Step 5: evaluate the retriever and the answers

```python
r = retrieval_metrics(retriever, questions)
print({k: round(v, 3) for k, v in r.items()})
a = answer_metrics(FakeReader(), retriever, questions, k=3)
print(f"accuracy {a['accuracy']:.2f}, abstained on unanswerable {a['abstain_rate_unanswerable']:.2f}, "
      f"faithful {a['faithfulness']:.2f}, mean context {a['mean_context_words']:.0f} words")
g = answer_metrics(FakeReader(guess_when_unsure=True), retriever, questions, k=3)
print(f"guessing reader: accuracy {g['accuracy']:.2f}, abstained {g['abstain_rate_unanswerable']:.2f}, "
      f"faithful {g['faithfulness']:.2f}")
```

Expected output:

```text
{'recall@1': 0.95, 'recall@3': 0.95, 'recall@5': 0.95, 'hit@1': 0.95, 'hit@3': 0.95, 'hit@5': 0.95, 'mrr': 0.956}
accuracy 0.90, abstained on unanswerable 1.00, faithful 1.00, mean context 77 words
guessing reader: accuracy 0.90, abstained 0.00, faithful 0.79
```

The guessing reader has the same accuracy on answerable questions; it differs only on the four questions the handbook cannot answer, where it invents answers. Accuracy alone would rate the two readers as equal. The abstention rate and the faithfulness check expose the difference.

### Step 5b: citations, faithfulness and answer relevance

[`src/rag_citation_eval.py`](src/rag_citation_eval.py) splits an answer into statements, reads the `[n]` citations of each, and scores them with the lexical support check of Step 4 as the judge (an LLM judge would replace `supports` and nothing else). First, five hand-built answers to "How much is a single adult fare?", whose prompt holds three sources: [1] fares, [2] discounts, [3] refunds. The metrics should reproduce what you can verify by reading them:

```python
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from rag_citation_eval import answer_relevance, citation_scores, faithfulness, statements

fare_q = "How much is a single adult fare?"
fare_msgs = build_messages(fare_q, retriever.retrieve(fare_q, 3))
rel_vec = TfidfVectorizer(sublinear_tf=True).fit([c.text for c in chunks] + [it["q"] for it in questions])
hand_built = {
    "all supported, cited": "A single adult ride costs $2.40 [1]. Free transfers last 90 minutes after the first tap [1].",
    "one invented claim": "A single adult ride costs $2.40 [1]. Night buses run every ten minutes [1].",
    "extra irrelevant citation": "A single adult ride costs $2.40 [1]. Children under six travel free [1][2].",
    "right but wrong source": "A single adult ride costs $2.40 [2].",
    "right but uncited": "A single adult ride costs $2.40.",
}
print(f"{'answer':<28}{'cit. recall':>12}{'cit. precision':>15}{'faithfulness':>13}")
for name, text in hand_built.items():
    s = citation_scores(text, fare_msgs)
    print(f"{name:<28}{s['citation_recall']:>12.2f}{s['citation_precision']:>15.2f}{faithfulness(text, fare_msgs):>13.2f}")
```

```text
answer                       cit. recall cit. precision faithfulness
all supported, cited                1.00           1.00         1.00
one invented claim                  0.50           0.50         0.50
extra irrelevant citation           1.00           0.67         1.00
right but wrong source              0.00           0.00         1.00
right but uncited                   0.00           0.00         1.00
```

Read the rows. The second answer has one invented claim: recall 0.5 (one statement of two is supported), precision 0.5 (one citation of two is relevant), faithfulness 0.5. The third answer is correct, but the citation [2] on the second statement is needed and [1] is not, and the first statement's [1] is fine: three citations, two relevant. The last two rows show why faithfulness and citation recall are different measures: the answer is faithful to the retrieved context (1.00), yet its citation is wrong or missing, so a reader cannot verify it (recall 0.00). Now the whole question set with the two readers of Step 4 and with and without retrieval, using the pipeline's own answers. Answer relevance uses the stand-in question generator (one question built from each statement's longest content words), so only comparisons between rows mean anything:

```python
def evaluate_citations(reader, k):
    rows = []
    for it in questions:
        hits = retriever.retrieve(it["q"], k) if k else []
        msgs = build_messages(it["q"], hits)
        ans = reader(msgs)
        s = citation_scores(ans, msgs)
        rows.append((s["citation_recall"], s["citation_precision"], faithfulness(ans, msgs), answer_relevance(it["q"], ans, rel_vec)))
    return np.mean(rows, axis=0)

print(f"{'pipeline':<30}{'cit. recall':>12}{'cit. precision':>15}{'faithfulness':>13}{'relevance':>10}")
for name, reader_, k in [("honest reader, k=3", FakeReader(), 3), ("guessing reader, k=3", FakeReader(guess_when_unsure=True), 3),
                         ("honest reader, no retrieval", FakeReader(), 0)]:
    r = evaluate_citations(reader_, k)
    print(f"{name:<30}{r[0]:>12.2f}{r[1]:>15.2f}{r[2]:>13.2f}{r[3]:>10.2f}")
```

```text
pipeline                       cit. recall cit. precision faithfulness relevance
honest reader, k=3                    1.00           1.00         1.00      0.25
guessing reader, k=3                  0.79           0.79         0.79      0.26
honest reader, no retrieval           1.00           1.00         1.00      0.00
```

The honest reader cites exactly what supports it. The guessing reader's invented answers have a citation but no support, which drags all three support metrics down on the four unanswerable questions and on the dog question that retrieval missed (5 of 24). Its answer relevance is not lower (0.26 against 0.25): a fluent invented answer still talks about the question, so relevance does not measure truth. Without retrieval the honest reader abstains on everything, which is "perfect" on citation and faithfulness (it claims nothing) and scores 0 on answer relevance: this is why support metrics must be read together with accuracy and relevance, never alone. In production you would also report the share of questions with at least one citation, and sample the failures by hand.

### Step 6: attribute the errors

Two answerable questions are wrong. Which part failed?

```python
for row, item in zip(a["rows"], questions):
    if item["answer"] is not None and not row["correct"]:
        in_prompt = any(is_relevant(c, item) for c, _ in retriever.retrieve(item["q"], 3))
        kind = "generation error" if in_prompt else "retrieval error"
        print(f"{kind:16} | {item['q']} -> {row['answer']}")
        print(" " * 16, "| top 3:", [c.id for c, _ in retriever.retrieve(item["q"], 3)])
```

Expected output:

```text
generation error | What discount do students get? -> Register your student card in the app to receive the discount. [1]
                 | top 3: ['discounts#0', 'bikes#1', 'fares#0']
retrieval error  | Can I take my dog on a bus? -> I don't know based on the provided sources.
                 | top 3: ['pets#0', 'pets#2', 'bikes#2']
```

The student question had the right paragraph ranked first. Inside it, the reader picked the sentence that repeats the question's words ("student", "discount") instead of the sentence with the answer ("50% off"). That is a generation error: a better model or a prompt that asks for the specific figure would fix it. The dog question never got the right paragraph: TF-IDF treats "dog" and "dogs", "bus" and "buses" as different words, so the paragraph that says "Dogs are not allowed on buses" ranks 8th. That is a retrieval error, and no prompt can fix it. Stemming, BM25, dense embeddings or a hybrid retriever can (chapter 13.5). Note the good outcome inside the failure: with nothing relevant in the prompt, the reader abstained instead of guessing.

### Step 7: compare chunking strategies

Same questions, same reader, same k = 3; only the chunking changes.

```python
strategies = {
    "paragraphs": chunk_by_paragraph,
    "20 words": lambda d: chunk_by_words(d, 20),
    "40 words": lambda d: chunk_by_words(d, 40),
    "40 words, 15 overlap": lambda d: chunk_by_words(d, 40, 15),
    "80 words": lambda d: chunk_by_words(d, 80),
    "whole documents": lambda d: chunk_by_words(d, 10_000),
}
print(f"{'chunking':21} {'chunks':>6} {'hit@1':>6} {'hit@3':>6} {'MRR':>5} {'acc':>5} {'context':>7}")
for name, chunker in strategies.items():
    cs = [c for d in docs for c in chunker(d)]
    ret = TfidfRetriever(cs)
    rm = retrieval_metrics(ret, questions)
    am = answer_metrics(FakeReader(), ret, questions, k=3)
    print(f"{name:21} {len(cs):>6} {rm['hit@1']:>6.2f} {rm['hit@3']:>6.2f} {rm['mrr']:>5.2f} "
          f"{am['accuracy']:>5.2f} {am['mean_context_words']:>7.0f}")
```

Expected output:

```text
chunking              chunks  hit@1  hit@3   MRR   acc context
paragraphs                30   0.95   0.95  0.96  0.90      77
20 words                  41   0.65   0.70  0.71  0.45      57
40 words                  21   0.80   0.95  0.87  0.65     108
40 words, 15 overlap      29   0.85   1.00  0.92  0.85     109
80 words                  11   0.90   0.95  0.92  0.80     215
whole documents           10   0.95   1.00  0.97  0.80     231
```

Small fixed windows cut sentences in half: the answer phrase lands in a fragment that no longer contains the question's words, so both retrieval and reading suffer. Overlap fixes much of that. Whole documents retrieve well on a corpus this small but triple the context per question and give the reader more distractor sentences, so accuracy drops. Paragraphs follow the author's own units of meaning and win here. On your data the winner may differ; the point is that the table, not intuition, decides.

### Step 7b: one vector per document, or one per chunk?

The index can store a vector per chunk (as above), or a single vector per document, which is smaller and simpler but must summarise the whole document. [`src/rag_doc_index.py`](src/rag_doc_index.py) ranks the 10 handbook *documents* four ways: the best score among the document's paragraph chunks (`maxchunk`); the TF-IDF of the whole document (`whole`); the TF-IDF of the title and first 20 words only (`lead`, the "title and abstract" style); and the **mean of the document's chunk vectors, renormalised to unit length** (`mean`). A document is relevant if it contains the gold answer phrase.

```python
from rag_doc_index import DocIndex, doc_level_metrics

print(f"{'document representation':<26}{'hit@1':>7}{'hit@3':>7}{'MRR':>7}")
indexes = {mode: DocIndex(docs, chunks, mode) for mode in DocIndex.MODES}
for mode, ix in indexes.items():
    m = doc_level_metrics(ix, questions)
    print(f"{mode:<26}{m['hit@1']:>7.2f}{m['hit@3']:>7.2f}{m['mrr']:>7.2f}")
norms = np.sqrt(indexes["mean"].matrix.multiply(indexes["mean"].matrix).sum(axis=1)).A1
print("unit length of the mean-of-chunks vectors:", np.allclose(norms, 1.0))
late = [it["q"] for it in questions if it["answer"] and indexes["lead"].retrieve(it["q"], 1)[0][0].id != it["doc"]]
print(len(late), "questions the lead-only index misses at rank 1, for example:", late[0])
```

```text
document representation     hit@1  hit@3    MRR
maxchunk                     1.00   1.00   1.00
whole                        0.95   1.00   0.97
lead                         0.70   0.90   0.82
mean                         0.95   1.00   0.97
unit length of the mean-of-chunks vectors: True
6 questions the lead-only index misses at rank 1, for example: What happens if I forget to tap off on the train?
```

Chunk-level retrieval, merged by document, finds the right document for every question: a paragraph that answers the question scores highly on its own. The single vectors lose: the whole-document and the mean-of-chunks vectors blend all topics of a document, so a question about the fare competes with the discounts document, which also mentions adults, tickets and fares many times. The lead-only index is far worse (hit@1 of 0.70), because most facts are not in the first sentences: a document-level vector is an index of what the document is *about*, not of what it *says*. The mean of chunk vectors is not better than the whole-document vector here; its advantage is cost: when the chunks are already embedded it needs no second pass over the text, and it stores one vector per document. The usual practice is to index chunks, and to keep a document vector as an optional first stage: select the best few documents, then search chunks only inside them.

## Use it

Libraries such as LlamaIndex and LangChain (as of 2026) package these steps: loaders, splitters, vector stores, retrievers and prompt templates. They save code, not evaluation: you still need the questions, the gold answers and the metrics above ([Alammar and Grootendorst 2024](#references), ch. 8, walks through the same retrieve-then-read pipeline with a real embedding model). With a real model, the generation step is a single call with the same messages; this sketch is optional and needs an API key:

```python
# no-run
import anthropic
from openai import OpenAI

messages = build_messages(q["q"], retriever.retrieve(q["q"], k=3))

client = anthropic.Anthropic()
reply = client.messages.create(model="<current-model-id>", max_tokens=300,
                               system=messages[0]["content"], messages=messages[1:])
answer = next(b.text for b in reply.content if b.type == "text")

client = OpenAI()          # any OpenAI-compatible server
answer = client.chat.completions.create(model="<current-model-id>", messages=messages,
                                        max_tokens=300).choices[0].message.content
print(answer, is_faithful(answer, messages))
```

An LLM judge for citation support replaces the lexical `supports` function, and nothing else in the metrics changes. It does not run in the book:

```python
# no-run
JUDGE = """Statement: {statement}
Sources: {sources}
Is the statement fully supported by the sources? Answer 'yes' or 'no'."""

def llm_supports(statement, source_texts, call_llm):
    reply = call_llm(JUDGE.format(statement=statement, sources="\n".join(source_texts)))
    return reply.strip().lower().startswith("yes")
```

Some provider APIs (as of 2026) also accept documents as structured input and return citations that point at exact character spans, which is more reliable than parsing `[n]` out of free text. For larger evaluations, open-source packages such as Ragas implement LLM-judged faithfulness, answer relevance and context precision/recall ([Es et al. 2024](#references)); validate any LLM judge against a sample of human labels before trusting it.

## Common mistakes

- **Evaluating only end-to-end accuracy.** It mixes retrieval and generation errors. Log the retrieved chunks with every answer and attribute each error.
- **No unanswerable questions in the eval set.** Then a model that always guesses looks as good as one that abstains. Include questions the corpus cannot answer and measure abstention.
- **Chunking by a fixed size without looking.** Print a few chunks. Sentences cut mid-way and tables split across chunks are easy to spot by eye and expensive to discover in production.
- **Stuffing more chunks to fix a bad retriever.** Larger k raises cost and adds distractors, and long contexts are used unevenly. Fix the ranking first, then choose k from a measured curve.
- **Trusting citations without checking them.** A model can cite [1] for a sentence that [1] does not support. Verify citations automatically, at least lexically.

## Summary

- RAG = retrieve relevant chunks, paste them into the prompt as numbered sources, generate a cited answer; knowledge updates become index updates.
- Evaluate the retriever (recall@k, hit@k, MRR) and the answers (accuracy, abstention on unanswerable questions, faithfulness) separately.
- A wrong answer with no relevant chunk in the prompt is a retrieval error; with one present it is a generation error. They need different fixes.
- Chunking strongly affects both retrieval and reading; compare strategies on your own questions.
- Faithfulness (supported by cited sources) is not correctness; measure both, and include unanswerable questions.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Lewis, P., et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. *NeurIPS 33*. https://arxiv.org/abs/2005.11401
- Chen, D., Fisch, A., Weston, J., Bordes, A. (2017). Reading Wikipedia to Answer Open-Domain Questions. *ACL*. https://arxiv.org/abs/1704.00051
- Karpukhin, V., et al. (2020). Dense Passage Retrieval for Open-Domain Question Answering. *EMNLP*. https://arxiv.org/abs/2004.04906
- Liu, N. F., et al. (2024). Lost in the Middle: How Language Models Use Long Contexts. *Transactions of the ACL*, 12, 157–173. https://arxiv.org/abs/2307.03172
- Es, S., James, J., Espinosa-Anke, L., Schockaert, S. (2024). RAGAS: Automated Evaluation of Retrieval Augmented Generation. *EACL System Demonstrations*. https://arxiv.org/abs/2309.15217
- Manning, C. D., Raghavan, P., Schütze, H. (2008). *Introduction to Information Retrieval*. Cambridge University Press. Chapter 8, "Evaluation in information retrieval". https://nlp.stanford.edu/IR-book/
- Huyen, C. (2025). *AI Engineering*. O'Reilly. Chapter 6, "RAG and Agents".
- Alammar, J., Grootendorst, M. (2024). *Hands-On Large Language Models*. O'Reilly. Chapter 8, "Semantic Search and Retrieval-Augmented Generation".
- Liu, N. F., Zhang, T., Liang, P. (2023). Evaluating verifiability in generative search engines. *Findings of EMNLP 2023*. https://doi.org/10.18653/v1/2023.findings-emnlp.467
