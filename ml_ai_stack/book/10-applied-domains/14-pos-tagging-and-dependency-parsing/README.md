# 10.14 Part-of-speech tagging and dependency parsing

> Track: **Deep** · Time: ~85 min · Prerequisites: [10.4 Classical NLP](../04-classical-nlp/README.md), [7.6 Hidden Markov models](../../07-statistical-learning-theory/06-hidden-markov-models/README.md), [6.5 Logistic regression](../../06-classical-ml/05-logistic-regression/README.md)
>
> You will be able to: tag words with their part of speech using a most-frequent baseline, an HMM with Viterbi and an averaged perceptron, explain how each handles ambiguous and unknown words, represent a sentence's syntax as a dependency tree and check that it is a projective tree, derive arc-standard transitions with the static oracle, train a greedy transition parser and an arc-factored graph parser decoded with Chu-Liu-Edmonds, score parsers with UAS and LAS, and measure the classic hard case, prepositional-phrase attachment.

**Origin.** Statistical tagging with hidden Markov models goes back to [Church 1988](#references); the averaged perceptron for tagging is [Collins 2002](#references). Dependency grammar is older than computers ([Tesnière 1959](#references)). Transition-based parsing in linear time is [Nivre 2003](#references) (arc-standard is his and Yamada and Matsumoto's system), and the neural version with dense features is [Chen and Manning 2014](#references). Graph-based parsing as a maximum spanning tree is [McDonald et al. 2005](#references), using the arborescence algorithm of [Chu and Liu 1965](#references) and [Edmonds 1967](#references). The deep biaffine parser of [Dozat and Manning 2017](#references) is the standard modern graph parser. Token tagging with encoders and named entities is in [12.21](../../12-llms/21-token-classification-and-ner/README.md).

## Why this matters

LLMs read text without an explicit grammar, so why learn tagging and parsing? Because they remain the cheapest reliable way to get structure out of text at scale: extracting who did what to whom for information extraction ([10.18](../18-information-extraction-and-knowledge-graphs/README.md)), finding the subject of a negation in clinical notes, rewriting queries, checking grammar, building features for small models that must run on a CPU, and annotating training data. Libraries such as spaCy and Stanza ship taggers and parsers trained on Universal Dependencies treebanks for over 100 languages. The algorithms here (Viterbi, structured perceptrons, transition systems with oracles, spanning-tree decoding) are also general tools for any structured prediction problem.

## Intuition

A tag says what role a word plays: "saw" is a noun in "the saw" and a verb in "she saw". A dependency tree says which word each word modifies: every word has exactly one head, and the main verb hangs from an artificial ROOT.

```mermaid
flowchart LR
  subgraph tagging["Tagging: one label per word"]
    w([Words]):::client --> amb{"Ambiguous or<br/>unknown word?"}
    amb -->|"no"| lex[Look up the<br/>usual tag]:::service
    amb -->|"ambiguous"| ctx[Use neighbouring tags:<br/>HMM / perceptron]:::service
    amb -->|"unknown"| suf[Use spelling: suffixes,<br/>capitals]:::service
    amb -->|"neither available"| err[Wrong tag, and every<br/>later step inherits it]:::risk
  end
  subgraph parsing["Parsing: one head per word"]
    tags[(Tagged sentence)]:::data --> tr[Transition parser:<br/>SHIFT / LEFT / RIGHT, greedy]:::service
    tags --> gr[Graph parser: score all arcs,<br/>maximum spanning tree]:::service
    tr --> tree[(Dependency tree)]:::data
    gr --> tree
    tr -->|"early mistake"| prop[Errors propagate<br/>through later actions]:::risk
    tree --> pp{"PP attachment:<br/>verb or noun?"}
  end
  lex --> tags
  ctx --> tags
  suf --> tags
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

Tagging resolves each word from its spelling and its neighbours; parsing then builds the tree either by a sequence of local decisions or by a global search over all trees, and prepositional-phrase attachment is where both are most often wrong.

## The idea, precisely

**Tagsets.** Universal Dependencies uses 17 coarse tags (NOUN, VERB, ADJ, ADP for prepositions, DET, PRON, PROPN, AUX, PUNCT, ...). Most word *types* have one tag, but the most frequent words are often ambiguous, so in running text a large share of *tokens* need context.

**HMM tagger.** A generative model P(t, w) = ∏ P(tᵢ | tᵢ₋₁) P(wᵢ | tᵢ). Transitions and emissions are counted and smoothed; the most probable tag sequence is found by Viterbi in O(n T²). Unknown words have no emission probability, so they need a fallback: here, the tag distribution of words seen once in training (rare words behave like unseen ones).

**Discriminative tagger.** Instead of modelling how words are generated, score each tag with a weighted sum of arbitrary *features* of the input and the previous tags (the word, its suffixes, its neighbours). The **perceptron** update after a wrong guess adds the features to the right tag's weights and subtracts them from the guessed tag's; **averaging** the weights over all steps is a cheap and strong regulariser. Greedy left-to-right decoding is usually enough; a CRF adds a global normaliser and Viterbi ([12.21](../../12-llms/21-token-classification-and-ner/README.md)).

**Dependency trees.** For n words, heads h₁..hₙ ∈ {0..n}, with 0 the ROOT, forming a tree (one root child, no cycles) with a label per arc (nsubj, obj, det, amod, case, obl, nmod, ...). A tree is **projective** if no arcs cross when drawn above the words; English is mostly projective, some languages less so.

**Arc-standard transitions.** A configuration is a stack (starting with ROOT), a buffer of words, and the arcs so far. SHIFT pushes the next word; LEFT-ARC(l) makes the top the head of the item below it and pops that item; RIGHT-ARC(l) makes the item below the head of the top and pops the top. Every projective tree corresponds to a sequence of exactly 2n transitions. The **static oracle** produces that sequence from a gold tree: LEFT if the second item's head is the top; RIGHT if the top's head is the second and the top has collected all its dependents; otherwise SHIFT. A classifier is trained to predict the oracle's action from features of the configuration and then run greedily: O(n), but an early mistake cannot be undone.

**Graph-based parsing.** Score every possible arc h → d independently (an *arc-factored* model), then find the tree with the highest total score. Taking the best head for each word separately can create cycles; the **Chu-Liu-Edmonds** algorithm finds the maximum spanning arborescence: choose the best incoming arc for every node, and if there is a cycle, contract it into one node, adjust the scores of arcs entering it by what they would replace, solve recursively, and expand. (The plain algorithm may attach several words to ROOT; when the treebank requires a single root, run it once per candidate root child.) Eisner's algorithm does the same for projective trees in O(n³).

**Evaluation.** **UAS** is the fraction of words with the right head; **LAS** requires the right label too. Punctuation is usually excluded.

**PP attachment.** In "ate the cake with a fork" the PP modifies the verb; in "ate the cake with icing" it modifies the noun. The tags are identical, so the decision needs words. "Attach to the nearest noun" (right association) is a common baseline.

## Build it

The code is in [`src/syntax_parsing.py`](src/syntax_parsing.py). Real treebanks need a licence and a download, so the data come from a small probabilistic grammar with Universal Dependencies tags and labels. It has ambiguous words (saw, duck, book, can, light), invented rare words with realistic suffixes drawn with Zipfian frequencies, and prepositional phrases whose attachment depends on the words: "with" plus an instrument attaches to the verb, "of" to the noun, places usually to the verb, and 5% of attachments are flipped to model genuine ambiguity.

### Step 1: the treebank and how ambiguous it is

```python
import numpy as np
from collections import Counter, defaultdict
from syntax_parsing import *

tb = make_treebank(2500, seed=0)
train, test = tb[:2000], tb[2000:]
w, t, h, l = tb[3]
print(to_conllu(w, t, h, l))
print("all trees:", all(is_tree(x[2]) for x in tb), "| all projective:", all(is_projective(x[2]) for x in tb))

tags_of = defaultdict(set)
for words, tags, *_ in train:
    for a, b in zip(words, tags):
        tags_of[a].add(b)
tokens = [a for words, *_ in test for a in words]
print(f"ambiguous word types: {np.mean([len(v) > 1 for v in tags_of.values()]):.3f}",
      f"| ambiguous tokens in test: {np.mean([len(tags_of.get(a, ())) > 1 for a in tokens]):.3f}",
      f"| unseen tokens in test: {np.mean([a not in tags_of for a in tokens]):.3f}")
```

Expected output:

```text
1	bob	_	PROPN	_	_	2	nsubj	_	_
2	liked	_	VERB	_	_	0	root	_	_
3	they	_	PRON	_	_	2	obj	_	_
4	with	_	ADP	_	_	6	case	_	_
5	every	_	DET	_	_	6	det	_	_
6	friend	_	NOUN	_	_	3	nmod	_	_
7	on	_	ADP	_	_	10	case	_	_
8	every	_	DET	_	_	10	det	_	_
9	young	_	ADJ	_	_	10	amod	_	_
10	picture	_	NOUN	_	_	6	nmod	_	_
11	.	_	PUNCT	_	_	2	punct	_	_
all trees: True | all projective: True
ambiguous word types: 0.007 | ambiguous tokens in test: 0.116 | unseen tokens in test: 0.015
```

Only a few word types are ambiguous, but they are frequent, so a much larger share of tokens is; and a few percent of test tokens were never seen in training, as in real text.

### Step 2: three taggers

```python
gold = [x[1] for x in test]
unseen = [[a not in tags_of for a in x[0]] for x in test]
for n in (100, 2000):
    print(f"trained on {n} sentences:")
    for name, model in [("most frequent", MostFrequentTagger()), ("HMM + Viterbi", HMMTagger()),
                        ("averaged perceptron", PerceptronTagger())]:
        model.fit(train[:n])
        seen_n = {a for x in train[:n] for a in x[0]}
        mask = [[a not in seen_n for a in x[0]] for x in test]
        pred = [model.tag(x[0]) for x in test]
        print(f"  {name:20} accuracy {tag_accuracy(pred, gold):.4f}, on unseen words {tag_accuracy(pred, gold, mask):.3f}")
```

Expected output:

```text
trained on 100 sentences:
  most frequent        accuracy 0.8563, on unseen words 0.000
  HMM + Viterbi        accuracy 0.9948, on unseen words 0.969
  averaged perceptron  accuracy 0.9851, on unseen words 0.982
trained on 2000 sentences:
  most frequent        accuracy 0.9327, on unseen words 0.000
  HMM + Viterbi        accuracy 0.9993, on unseen words 1.000
  averaged perceptron  accuracy 0.9959, on unseen words 1.000
```

The most-frequent-tag baseline is already good on known words and has no answer for unknown ones. The HMM uses the neighbouring tags and is near perfect here, because in this grammar the context almost always decides the tag; real English is messier, with HMMs around 96% and feature-based taggers around 97%. The perceptron's suffix features make it the most accurate on unseen words when training data is scarce: "-tion" says noun whatever the context.

### Step 3: from a tree to transitions and back

```python
words, tags, heads, labels = tb[3]
seq = list(oracle(heads, labels))
print("transitions:", " ".join(a if a == SHIFT else f"{a}:{lab}" for _, _, a, lab in seq))
print("count:", len(seq), "= 2n with n =", len(words))
got, gotl = [None] * len(words), [None] * len(words)
stack, buffer = [0], list(range(1, len(words) + 1))
for _, _, a, lab in seq:
    apply(a, lab, stack, buffer, got, gotl)
print("replaying them rebuilds the tree:", got == heads and gotl == labels)
print("heads [2, 0, 2, 3, 2] projective:", is_projective([2, 0, 2, 3, 2]),
      "| heads [3, 4, 0, 3] (arcs 3->1 and 4->2 cross) projective:", is_projective([3, 4, 0, 3]))
```

Expected output:

```text
transitions: SHIFT SHIFT LEFT:nsubj SHIFT SHIFT SHIFT SHIFT LEFT:det LEFT:case SHIFT SHIFT SHIFT SHIFT LEFT:amod LEFT:det LEFT:case RIGHT:nmod RIGHT:nmod RIGHT:obj SHIFT RIGHT:punct RIGHT:root
count: 22 = 2n with n = 11
replaying them rebuilds the tree: True
heads [2, 0, 2, 3, 2] projective: True | heads [3, 4, 0, 3] (arcs 3->1 and 4->2 cross) projective: False
```

The oracle turns each gold tree into a sequence of 2n decisions, which is the training data for a classifier. A tree with crossing arcs has no arc-standard derivation, which is why non-projective languages need other transition systems (swap) or graph-based parsers.

### Step 4: a greedy transition parser and a graph parser

```python
T, H, L = [x[1] for x in test], [x[2] for x in test], [x[3] for x in test]
tp = TransitionParser().fit(train[:1000])
out = [tp.parse(x[0], x[1]) for x in test]
uas, las = attachment_scores([o[0] for o in out], [o[1] for o in out], H, L, tags=T)
print(f"transition parser: UAS {uas:.3f}, LAS {las:.3f}")
gp = GraphParser().fit(train[:600])
mst = [gp.parse(x[0], x[1]) for x in test]
print(f"graph parser (MST): UAS {attachment_scores(mst, mst, H, H, tags=T)[0]:.3f}")
print("every output is a tree:", all(is_tree(o[0]) for o in out) and all(is_tree(m) for m in mst))
```

Expected output:

```text
transition parser: UAS 0.988, LAS 0.988
graph parser (MST): UAS 0.987
every output is a tree: True
```

Both parsers recover almost every head. The transition parser makes 2n cheap decisions; the graph parser scores n² arcs and searches over all trees, and both always output valid trees by construction.

### Step 5: why the spanning-tree search matters

When arc scores are uncertain, choosing each word's best head independently can create a cycle, which is not a tree.

```python
S = np.full((4, 4), -np.inf)
S[0, 1], S[0, 2], S[0, 3] = 1.0, 2.0, 0.5
S[2, 1], S[1, 2], S[3, 2], S[1, 3], S[2, 3] = 9.0, 8.0, 1.0, 3.0, 7.0
greedy = [int(S[:, d].argmax()) for d in (1, 2, 3)]
print("greedy heads:", greedy, "tree?", is_tree(greedy))
best = chu_liu_edmonds(S)
print("Chu-Liu-Edmonds heads:", best, "tree?", is_tree(best), "score", sum(S[h, d] for d, h in enumerate(best, 1)))
import itertools
trees = [hs for hs in itertools.product(range(4), repeat=3)
         if all(h != d for d, h in enumerate(hs, 1)) and is_tree(list(hs), single_root=False)]
print("brute-force best score over", len(trees), "trees:", max(sum(S[h, d] for d, h in enumerate(hs, 1)) for hs in trees))
```

Expected output:

```text
greedy heads: [2, 1, 2] tree? False
Chu-Liu-Edmonds heads: [2, 0, 2] tree? True score 18.0
brute-force best score over 16 trees: 18.0
```

Words 1 and 2 each want the other as head. The algorithm contracts that cycle, decides which arc into it to keep, and finds the best arborescence, matching an exhaustive search over all of them.

### Step 6: prepositional-phrase attachment

```python
print(f"PP attachment, nearest noun:   {pp_accuracy([attach_baseline(s, 'nearest') for s in test], test):.3f}")
print(f"PP attachment, always the verb: {pp_accuracy([attach_baseline(s, 'verb') for s in test], test):.3f}")
print(f"PP attachment, transition parser: {pp_accuracy([o[0] for o in out], test):.3f}")
print(f"PP attachment, graph parser:      {pp_accuracy(mst, test):.3f}")
n_pp = sum(len(pp_objects(x[1], x[3])) for x in test)
print(f"PP objects in test: {n_pp} of {sum(len(x[0]) for x in test)} words")
```

Expected output:

```text
PP attachment, nearest noun:   0.729
PP attachment, always the verb: 0.165
PP attachment, transition parser: 0.904
PP attachment, graph parser:      0.900
PP objects in test: 638 of 5422 words
```

Right association beats always choosing the verb, and the parsers, which see the preposition and the noun, do clearly better than both. They cannot reach 100% because 5% of attachments were flipped at random and place phrases go either way: some PP attachments are ambiguous even for people, and resolving more of them needs world knowledge, which is where pretrained encoders help.

## Use it

spaCy and Stanza ship trained pipelines (`nlp = spacy.load("en_core_web_sm"); [(t.text, t.pos_, t.dep_, t.head.i) for t in nlp(text)]`) and UDPipe covers over 100 languages; all exchange data in CoNLL-U, as printed in step 1. The modern recipe is an encoder ([12.3](../../12-llms/03-encoder-models-bert/README.md)) with a biaffine arc scorer and MST decoding. networkx implements Edmonds' algorithm, and ours must agree with it on random score matrices:

```python
import networkx as nx
rng = np.random.default_rng(0)
agree = 0
for _ in range(200):
    n = int(rng.integers(3, 9))
    S = rng.normal(size=(n + 1, n + 1))
    G = nx.DiGraph()
    G.add_weighted_edges_from((h, d, S[h, d]) for h in range(n + 1) for d in range(1, n + 1) if h != d)
    A = nx.maximum_spanning_arborescence(G)
    theirs = sum(S[h, d] for h, d in A.edges())
    ours = chu_liu_edmonds(S)
    agree += abs(sum(S[h, d] for d, h in enumerate(ours, 1)) - theirs) < 1e-9
print("same optimal tree score as networkx:", agree, "of 200")
```

Expected output:

```text
same optimal tree score as networkx: 200 of 200
```

## Common mistakes

- **Reporting token accuracy only.** Most tokens are easy; report accuracy on ambiguous and unseen words too.
- **Evaluating on sentences that share vocabulary with training only.** Unknown words are where taggers differ; keep a realistic share.
- **Running the arc-standard oracle on non-projective trees.** It has no derivation; projectivise the data or use a non-projective system.
- **Taking the best head for each word independently.** The result can contain cycles; decode with a spanning-tree algorithm.
- **Including punctuation in UAS** when comparing with published numbers that exclude it.
- **Ignoring error propagation in greedy parsers.** Beam search or dynamic oracles (training on the parser's own mistakes) reduce it.

## Summary

- Few word types are ambiguous but many tokens are; unknown words need spelling features.
- HMMs model P(tags, words) and decode with Viterbi; discriminative taggers score arbitrary features, and the averaged perceptron is a strong, simple learner.
- A dependency tree gives every word one head; arc-standard derives any projective tree in 2n transitions, and its oracle turns a treebank into classifier training data.
- Graph parsers score all arcs and decode the maximum spanning tree with Chu-Liu-Edmonds, which repairs the cycles of greedy head choice.
- UAS and LAS score parsers; PP attachment needs lexical information and is partly ambiguous.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Tesnière, L. (1959). *Éléments de syntaxe structurale*. Klincksieck.
- Chu, Y. J., Liu, T. H. (1965). On the shortest arborescence of a directed graph. *Scientia Sinica*, 14, 1396-1400.
- Edmonds, J. (1967). Optimum branchings. *Journal of Research of the National Bureau of Standards*, 71B, 233-240.
- Church, K. W. (1988). A stochastic parts program and noun phrase parser for unrestricted text. *ANLP 1988*. https://aclanthology.org/A88-1019/
- Collins, M. (2002). Discriminative training methods for hidden Markov models: theory and experiments with perceptron algorithms. *EMNLP 2002*. https://aclanthology.org/W02-1001/
- Nivre, J. (2003). An efficient algorithm for projective dependency parsing. *IWPT 2003*. https://aclanthology.org/W03-3017/
- McDonald, R., Pereira, F., Ribarov, K., Hajič, J. (2005). Non-projective dependency parsing using spanning tree algorithms. *HLT-EMNLP 2005*. https://aclanthology.org/H05-1066/
- Chen, D., Manning, C. D. (2014). A fast and accurate dependency parser using neural networks. *EMNLP 2014*. https://aclanthology.org/D14-1082/
- Dozat, T., Manning, C. D. (2017). Deep biaffine attention for neural dependency parsing. *ICLR 2017*. https://arxiv.org/abs/1611.01734
- de Marneffe, M.-C., Manning, C. D., Nivre, J., Zeman, D. (2021). Universal Dependencies. *Computational Linguistics*, 47(2). https://universaldependencies.org/
- Jurafsky, D., Martin, J. H. (2025). *Speech and Language Processing* (3rd ed. draft), chapters 17 and 19. https://web.stanford.edu/~jurafsky/slp3/
