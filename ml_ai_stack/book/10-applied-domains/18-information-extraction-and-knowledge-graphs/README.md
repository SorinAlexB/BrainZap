# 10.18 Information extraction and knowledge graphs

> Track: **Deep** · Time: ~75 min · Prerequisites: [10.14 POS tagging and dependency parsing](../14-pos-tagging-and-dependency-parsing/README.md), [12.21 Token classification and NER](../../12-llms/21-token-classification-and-ner/README.md), [6.5 Logistic regression](../../06-classical-ml/05-logistic-regression/README.md)
>
> You will be able to: turn sentences into (head, relation, tail) triples with hand-written patterns and with a trained relation classifier, measure extraction with precision, recall and F1, explain why distant supervision produces noisy labels and what that noise does, link ambiguous mentions to the right entity with a popularity prior plus context, store triples and answer conjunctive queries and rule-based inferences over them, and train TransE embeddings and evaluate them by filtered link prediction against a popularity baseline.

**Origin.** Information extraction grew out of the DARPA Message Understanding Conferences (MUC, 1987-1998), which defined named entity recognition and template filling. Lexico-syntactic patterns are [Hearst 1992](#references); bootstrapped patterns are DIPRE and Snowball ([Brin 1998](#references), [Agichtein and Gravano 2000](#references)). Distant supervision is [Mintz et al. 2009](#references), and its noise led to multi-instance learning ([Riedel, Yao and McCallum 2010](#references)). Entity linking to Wikipedia began with [Bunescu and Paşca 2006](#references) and [Milne and Witten 2008](#references). Knowledge graphs at scale are Freebase, DBpedia, YAGO, Wikidata and the Google Knowledge Graph (2012); the query language is SPARQL. TransE is [Bordes et al. 2013](#references), followed by DistMult, ComplEx and RotatE; the filtered evaluation protocol is from the TransE paper. Extraction with LLMs and structured output is [13.2](../../13-llm-and-agent-engineering/02-structured-output/README.md); graph-based retrieval (GraphRAG) is in [13.5](../../13-llm-and-agent-engineering/05-advanced-rag/README.md).

## Why this matters

Most of what organisations know is written in text: contracts, filings, clinical notes, support tickets, news, papers. Information extraction turns that text into rows a database can join and count: who works where, which drug treats which condition, which company acquired which. A knowledge graph stores those facts with their links, so a product can answer questions that cross several documents, power search panels and recommendations, check an LLM's claims against known facts, or feed graph-based retrieval. LLMs now do much of the extraction, but the questions stay the same: how precise and complete the triples are, which real-world entity a name refers to, how to store and query the result, and how to guess missing facts.

## Intuition

Read "Kabriga works for Danlo" and you write down a fact: (Kabriga, works_for, Danlo). Doing that automatically takes four decisions: where the entity mentions are (NER, from 12.21), which relation the sentence expresses (if any), which real entity each name means (there may be two companies called Danlo), and what to do with the fact once stored. A knowledge graph is the collection of such facts; because it is never complete, we also want to predict the facts nobody wrote down.

```mermaid
flowchart LR
  text([Sentence]):::client --> ner[Find mentions<br/>NER]:::service
  ner --> rel[Classify the relation<br/>between two mentions]:::service
  rel -->|"pattern misses<br/>a new phrasing"| miss[Lost fact<br/>low recall]:::risk
  rel -->|"related in KB but<br/>sentence says otherwise"| noise[Wrong fact from<br/>distant labels]:::risk
  ner --> link[Link each mention<br/>to a KB entity]:::service
  link -->|"ambiguous name,<br/>popularity only"| wrong[Wrong entity]:::risk
  rel --> triple[("(head, relation, tail)")]:::data
  link --> triple
  subgraph kg [Knowledge graph]
    triple --> store[(Triple store)]:::data
    store -->|"pattern queries,<br/>rules"| answers[Answers and<br/>inferred facts]:::service
    store -->|"train embeddings"| emb[TransE: h + r ≈ t]:::service
    emb -->|"rank candidates"| missing[Predicted missing facts]:::service
  end
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

Extraction turns sentences into triples and fails by missing facts, inventing them from noisy labels, or attaching them to the wrong entity; the graph then answers queries and predicts the facts text never stated.

## The idea, precisely

**Relation extraction** takes a sentence with two marked mentions $(e_1, e_2)$ and outputs a relation $r \in R \cup \{\text{none}\}$. Scored over a test set with precision $P = \frac{\#\text{correct non-none predictions}}{\#\text{non-none predictions}}$, recall $= \frac{\#\text{correct non-none predictions}}{\#\text{gold non-none}}$ and $F_1 = \frac{2PR}{P+R}$; "none" is the negative class and does not count as a hit.

**Distant supervision** labels a sentence mentioning $e_1$ and $e_2$ with $r$ whenever $(e_1, r, e_2)$ is in a knowledge base. It needs no annotation, but a sentence about two related entities need not express their relation ("Kabriga criticised Danlo" when Kabriga works there), so some labels are wrong.

**Entity linking** maps a mention $m$ in context $c$ to an entity $e$ among the candidates for that alias: $\hat e = \arg\max_e P(e \mid m)\, P(c \mid e)$. $P(e \mid m)$ is the popularity prior (how often the alias meant $e$ in labelled text); $P(c \mid e)$ rewards context words typical of $e$.

**A knowledge graph** is a set of triples $(h, r, t)$. A basic graph pattern is a list of triples with variables; its answers are all variable bindings that make every triple true. A Horn rule $\text{body} \Rightarrow \text{head}$ adds the head triple for every binding of the body (forward chaining, repeated until nothing new appears).

**TransE** embeds entities and relations in $\mathbb{R}^d$ and scores $f(h, r, t) = -\lVert \mathbf{h} + \mathbf{r} - \mathbf{t} \rVert$. Training minimises the margin loss $\sum \max(0,\ \gamma - f(h,r,t) + f(h', r, t'))$ over corrupted triples where $h$ or $t$ is replaced by a random entity. **Link prediction** ranks every entity as the tail of $(h, r, ?)$; the *filtered* rank removes other known true tails first. Report mean reciprocal rank (MRR) and Hits@k.

## Build it

The code is in [`src/info_extraction.py`](src/info_extraction.py). The world is synthetic: 300 people, 40 companies in four sectors, 30 cities and 8 countries with invented names, and a knowledge base of 710 triples over five relations. Some companies share a short name (a bank and a pharma company both called "linlo"), and most people work for a company headquartered in their birth city. Sentences are generated from the knowledge base with several phrasings per relation, plus sentences that mention two entities without stating a relation.

### Step 1: a world, its knowledge base, and text about it

```python
import random
from collections import Counter
import numpy as np
from info_extraction import *

world = make_world()
print("triples:", len(world["kb"]), Counter(r for _, r, _ in world["kb"]))
print("shared names:", {k: v for k, v in world["aliases"].items() if len(v) > 1}.get("linlo"))
train = make_sentences(world, 2000, seed=0)
test = make_sentences(world, 1000, seed=1, unseen_share=0.3)
for s in train[:5]:
    print(f"{str(s['relation']):17} {s['text']}")
print("relation share in train:", np.mean([s["relation"] is not None for s in train]))
```

Expected output:

```text
triples: 710 Counter({'born_in': 300, 'works_for': 300, 'founded': 40, 'headquartered_in': 40, 'located_in': 30})
shared names: ['linlo_pharma', 'linlo_bank']
born_in           born in zoro , pezothe mitorren moved abroad young .
born_in           milinzo nusanu , a native of renthe , studied law .
headquartered_in  linren ( known for drugs ) has its head office in thepe .
works_for         briren hired lokaren pethenu last year .
works_for         loro ( known for routes ) hired kabriro renbrisa last year .
relation share in train: 0.698
```

Each sentence carries its gold relation, so we can score extractors. The test set has the same kinds of sentences except that 30% of its relation sentences use phrasings never seen in training.

### Step 2: hand-written patterns

The oldest method is a list of phrases per relation, checked between the two mentions.

```python
gold = [s["relation"] for s in test]
pred = [pattern_extract(s) for s in test]
p, r, f = prf(pred, gold)
print(f"patterns: precision {p:.3f} recall {r:.3f} F1 {f:.3f}")
missed = [s["text"] for s, pr, g in zip(test, pred, gold) if g and not pr][:3]
for m in missed:
    print("missed:", m)
```

Expected output:

```text
patterns: precision 1.000 recall 0.203 F1 0.338
missed: bribripe kathedan , a native of mivel , studied law .
missed: born in thero , renbrilo kabriga moved abroad young .
missed: mibriren renbrika is an engineer at thelin .
```

Every fact the patterns extract is right, but they find only a fifth of them: one phrasing per relation, and people write each relation several ways. Real pattern systems grow the list by bootstrapping (find sentences mentioning known pairs, harvest their phrases, repeat), which raises recall at the cost of drifting into wrong patterns.

### Step 3: a trained relation classifier

Features are the words and word pairs between the mentions, their order, the entity types and the words just before. A logistic regression learns which of them signal which relation.

```python
clf = RelationClassifier().fit(world, train)
pred = clf.predict(test)
p, r, f = prf(pred, gold)
print(f"supervised: precision {p:.3f} recall {r:.3f} F1 {f:.3f}")
seen = [i for i, s in enumerate(test) if s["relation"] and not s["unseen"]]
unseen = [i for i, s in enumerate(test) if s["unseen"]]
for name, idx in [("seen phrasings", seen), ("unseen phrasings", unseen)]:
    print(f"  recall on {name}: {np.mean([pred[i] == gold[i] for i in idx]):.3f} ({len(idx)} sentences)")
```

Expected output:

```text
supervised: precision 1.000 recall 0.820 F1 0.901
  recall on seen phrasings: 1.000 (474 sentences)
  recall on unseen phrasings: 0.440 (225 sentences)
```

On phrasings it was trained on the classifier is perfect; on new phrasings it recovers 44% of the facts from the entity types and shared words, and misses the rest. That gap is the reason extraction systems need training data that covers how people actually write, and why LLMs, which have read every phrasing, are now the usual extractor.

### Step 4: distant supervision

Annotating 2,000 sentences is expensive. Distant supervision labels them from the knowledge base instead.

```python
distant = distant_labels(world, train)
wrong = [(s, d) for s, d in zip(train, distant) if d != s["relation"]]
print(f"distant labels wrong: {len(wrong) / len(train):.3f}")
for s, d in wrong[:2]:
    print(f"  labelled {d}: {s['text']}")
clf_d = RelationClassifier().fit(world, train, labels=distant)
p, r, f = prf(clf_d.predict(test), gold)
print(f"trained on distant labels: precision {p:.3f} recall {r:.3f} F1 {f:.3f}")
```

Expected output:

```text
distant labels wrong: 0.137
  labelled born_in: sabrisa gazothe flew to lobri for a conference .
  labelled works_for: gazoka sasabri and nubri ( known for loans ) were mentioned in the report .
trained on distant labels: precision 0.896 recall 0.984 F1 0.938
```

About one label in seven is wrong: sentences about related entities that do not state the relation. Trained on those labels, the classifier learns that "a person and their employer in one sentence" means works_for, whatever the words. Precision drops from 1.0 to 0.90, because it now reports relations that sentences do not express. Recall rises to 0.98 for the same reason, which on this test set (full of unseen phrasings) even gives a higher F1. Do not read that as "noise helps": the model has learned to guess from who is mentioned rather than from what is said, and every one of its false positives is a fact the text never stated, which matters when the triples feed decisions. Multi-instance learning reduces the noise by assuming only that at least one sentence per entity pair expresses the relation.

### Step 5: entity linking

A sentence says "linlo"; there are two companies by that name. The popularity prior picks the one mentioned most often in training text; context adds the sector words around the mention.

```python
counts = Counter(e for s in train for e in (s["head"], s["tail"]))
amb = [(s[k + "_text"], s["text"], s[k]) for s in test for k in ("head", "tail")
       if len(world["aliases"].get(s[k + "_text"], [])) > 1]
prior = np.mean([link_prior(world, m, counts) == g for m, t, g in amb])
ctx = np.mean([link_context(world, m, t, counts) == g for m, t, g in amb])
print(f"ambiguous mentions: {len(amb)}  prior accuracy {prior:.3f}  prior + context {ctx:.3f}")
with_cue = [(m, t, g) for m, t, g in amb if "known for" in t]
print(f"  with a sector cue: {np.mean([link_context(world, m, t, counts) == g for m, t, g in with_cue]):.3f}"
      f" ({len(with_cue)} mentions)")
```

Expected output:

```text
ambiguous mentions: 228  prior accuracy 0.561  prior + context 0.781
  with a sector cue: 1.000 (119 mentions)
```

The prior alone is close to a coin toss here, because both companies are about equally common. Context fixes every mention that carries a clue and falls back to the prior for the rest. Production linkers (and LLM-based ones) do the same with richer context: an embedding of the surrounding text compared with each candidate's description.

### Step 6: storing and querying triples

A triple store indexes triples by predicate and answers patterns with variables, the core of SPARQL. Rules derive new facts.

```python
store = TripleStore(world["kb"])
local = store.query([("?p", "works_for", "?o"), ("?o", "headquartered_in", "?c"), ("?p", "born_in", "?c")])
print("people working in their birth city:", len(local), "of", len(world["people"]))
added = store.infer([([("?p", "born_in", "?c"), ("?c", "located_in", "?k")], ("?p", "born_in_country", "?k")),
                     ([("?f", "founded", "?o")], ("?f", "works_for", "?o"))])
print("facts added by rules:", added)
b = sorted(local, key=lambda b: b["?p"])[0]
print("example:", b["?p"], "->", store.query([(b["?p"], "born_in_country", "?k")])[0]["?k"])
```

Expected output:

```text
people working in their birth city: 181 of 300
facts added by rules: 338
example: bridanbri_nuthero -> brithega
```

Three triple patterns joined on shared variables find the people who work in their home town; two rules add each person's country of birth and assert that founders work for their companies. Rules are exact but only as good as the facts they start from, and they cannot guess a fact that no rule implies.

### Step 7: predicting missing facts with TransE

Hide 60 works_for facts and ask the graph to rank every entity as the employer of each person.

```python
ents = sorted(world["types"])
eid = {e: i for i, e in enumerate(ents)}
rid = {r: i for i, r in enumerate(RELATIONS)}
T = [(eid[h], rid[r], eid[t]) for h, r, t in sorted(world["kb"])]
random.Random(0).shuffle(T)
held = [t for t in T if t[1] == rid["works_for"]][:60]
kept = [t for t in T if t not in set(held)]
print("popularity: MRR %.3f  Hits@1 %.3f  Hits@10 %.3f" % popularity_baseline(kept, held, T, len(ents)))
model = train_transe(kept, len(ents), len(RELATIONS), dim=32, epochs=100)
print("TransE:     MRR %.3f  Hits@1 %.3f  Hits@10 %.3f" % link_prediction(model, held, T, len(ents)))
print("TransE raw: MRR %.3f  Hits@1 %.3f  Hits@10 %.3f" % link_prediction(model, held, T, len(ents), filtered=False))
```

Expected output:

```text
popularity: MRR 0.139  Hits@1 0.033  Hits@10 0.417
TransE:     MRR 0.473  Hits@1 0.383  Hits@10 0.600
TransE raw: MRR 0.473  Hits@1 0.383  Hits@10 0.600
```

TransE ranks the true employer first for well over a third of the hidden facts, against a few percent for "the most common employer". It learned the regularity we built in (people work where they were born) purely from vectors: if born_in moves a person to their city and headquartered_in moves a company to its city, then works_for ≈ headquartered_in − born_in. Filtered and raw scores match here because each person has one employer; for one-to-many relations the raw rank penalises the model for ranking other true answers higher.

## Use it

Knowledge graphs are graphs, so the usual graph tools apply. networkx can load the triples and find how two people are connected.

```python
import networkx as nx

g = nx.MultiDiGraph()
for h, r, t in world["kb"]:
    g.add_edge(h, t, relation=r)
u = g.to_undirected(as_view=True)
a, b = world["people"][0], world["people"][1]
path = nx.shortest_path(u, a, b)
print(len(path) - 1, "hops:", " - ".join(path))
print("most connected:", sorted(g.degree, key=lambda x: (-x[1], x[0]))[:3])
```

Expected output:

```text
4 hops: zopega_brisaka - torka_airline - sagazo_renvello - zotor - rominu_lobrisa
most connected: [('nudan', 19), ('gaka', 18), ('misa', 18)]
```

At scale, triples live in an RDF store queried with SPARQL (Wikidata's public endpoint, Apache Jena, GraphDB) or a property-graph database queried with Cypher (Neo4j); KG embeddings are trained with PyKEEN or DGL-KE. Extraction today is usually an LLM asked for JSON that matches a schema ([13.2](../../13-llm-and-agent-engineering/02-structured-output/README.md)); everything in this chapter about precision and recall against gold triples, entity linking and canonical IDs, and noisy labels applies to its output unchanged.

## Common mistakes

- **Scoring "none" as a correct prediction.** Most entity pairs are unrelated, so counting correct "none"s inflates accuracy. Report precision, recall and F1 over the real relations.
- **Treating distant labels as gold.** They are wrong whenever a sentence mentions related entities without stating the relation. Evaluate on hand-checked sentences, never on distant labels.
- **Testing only on training phrasings.** A model that memorises templates scores perfectly on them; hold out phrasings or sources to measure generalisation.
- **Storing strings instead of entities.** "linlo" is two companies. Link every mention to a canonical ID before storing the triple, or the graph merges unrelated things.
- **Raw ranks for link prediction.** Without filtering, a model is penalised for ranking other true answers above the held-out one.
- **Leakage through inverse relations.** If the graph has both (a, parent_of, b) and (b, child_of, a), a test triple's inverse in training makes link prediction trivial (the FB15k and WN18 problem, fixed by FB15k-237 and WN18RR).
- **No popularity baseline.** "The most common tail" is often strong; an embedding that does not beat it has learned nothing.

## Summary

- Relation extraction maps two mentions in a sentence to a relation or none; score it with precision, recall and F1 over non-none relations.
- Patterns are precise but miss most phrasings; trained classifiers generalise to the phrasings in their training data and partly beyond.
- Distant supervision labels text from a knowledge base for free, at the cost of labels that are wrong whenever a sentence does not express the known relation.
- Entity linking combines a popularity prior with context; ambiguous names need context.
- A triple store answers conjunctive patterns and applies rules; it cannot guess what no rule implies.
- TransE learns h + r ≈ t and predicts missing facts; report filtered MRR and Hits@k against a popularity baseline.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Hearst, M. A. (1992). Automatic acquisition of hyponyms from large text corpora. *COLING 1992*. https://aclanthology.org/C92-2082/
- Brin, S. (1998). Extracting patterns and relations from the World Wide Web. *WebDB 1998*.
- Agichtein, E., Gravano, L. (2000). Snowball: extracting relations from large plain-text collections. *ACM DL 2000*.
- Bunescu, R., Paşca, M. (2006). Using encyclopedic knowledge for named entity disambiguation. *EACL 2006*. https://aclanthology.org/E06-1002/
- Milne, D., Witten, I. H. (2008). Learning to link with Wikipedia. *CIKM 2008*.
- Mintz, M., Bills, S., Snow, R., Jurafsky, D. (2009). Distant supervision for relation extraction without labeled data. *ACL 2009*. https://aclanthology.org/P09-1113/
- Riedel, S., Yao, L., McCallum, A. (2010). Modeling relations and their mentions without labeled text. *ECML PKDD 2010*.
- Bordes, A., Usunier, N., García-Durán, A., Weston, J., Yakhnenko, O. (2013). Translating embeddings for modeling multi-relational data. *NeurIPS 2013*.
- Toutanova, K., Chen, D. (2015). Observed versus latent features for knowledge base and text inference. *Workshop on Continuous Vector Space Models*. https://aclanthology.org/W15-4007/
- Hogan, A. et al. (2021). Knowledge graphs. *ACM Computing Surveys*, 54(4). https://arxiv.org/abs/2003.02320
- Jurafsky, D., Martin, J. H. (2025). *Speech and Language Processing*, 3rd ed. draft, chapter on information extraction. https://web.stanford.edu/~jurafsky/slp3/
