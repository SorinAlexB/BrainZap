# 17.1 A history of AI, 1943 to 2026

> Track: **Core** · Time: ~60 min · Prerequisites: [8.1 The perceptron and artificial neurons](../../08-deep-learning-core/01-perceptron/README.md), [8.3 Backpropagation by hand](../../08-deep-learning-core/03-backpropagation-by-hand/README.md)
>
> You will be able to: place the main ideas, systems and setbacks of AI on a dated timeline with a source for each, explain what a single perceptron can and cannot compute and why hidden layers change that, and tell which changes in the field were driven by ideas and which by data and compute.

**Origin.** There is no single origin. This chapter follows the line from McCulloch and Pitts (1943) through the Dartmouth proposal (McCarthy, Minsky, Rochester and Shannon, 1955) and the deep-learning decade that began around 2012, to the large language models of the 2020s. Every dated claim below has a citation in the [references](#references), or is marked as general background. Where a date or attribution could not be stated with certainty, it was left out.

## Why this matters

A field's history tells you which claims to discount. Every decade of AI has produced confident predictions, and several were wrong in both directions: some systems were declared impossible shortly before they worked, and others were declared imminent long before they did. Knowing why a technique rose (a new idea, more data, cheaper compute, a better benchmark) helps you judge a new one. It also gives you the names and dates you need to read papers: when a paper says "following Rosenblatt" or "since the Transformer", you will know what is meant.

## Intuition

Read the history as three recurring forces:

1. **Ideas**: backpropagation, convolutions, attention.
2. **Data and compute**: ImageNet, GPUs, web-scale text.
3. **Expectations and funding**: periods of enthusiasm followed by periods of disappointment, often called "AI winters". Historians and practitioners disagree about how deep these were and what caused them, so treat the name as a convenient label rather than a precise event.

A useful habit is to ask, for any milestone, which of the three forces did most of the work. The table below is a map; the sections after it fill in the story.

| Period | Dominant approach | Representative landmarks |
|---|---|---|
| 1943 to 1969 | Neural models, symbolic reasoning | McCulloch-Pitts neurons, the Turing test, Dartmouth, the perceptron, ELIZA |
| 1970s to 1980s | Symbolic and knowledge-based systems | expert systems; the Lighthill report; the rediscovery of backpropagation |
| 1990s to 2000s | Statistical machine learning | support vector machines, boosting, random forests, LeNet |
| 2012 to 2016 | Deep learning on large data and GPUs | AlexNet, GANs, ResNet, AlphaGo |
| 2017 to today | Transformers and large-scale pretraining | BERT, GPT-3, ChatGPT, reasoning models |

## The idea, precisely

### 1943 to 1969: the first neurons and the founding of the field

McCulloch and Pitts (1943) described a neuron as a unit that outputs 1 when the weighted sum of its binary inputs exceeds a threshold, and showed that networks of such units can compute logical functions. It is a model of logic, not a learning algorithm. Hebb (1949) proposed a learning principle in which connections between co-active neurons strengthen. Turing (1950) opened "Computing machinery and intelligence" with the question "Can machines think?" and replaced it with an imitation game, now called the Turing test.

The phrase *artificial intelligence* comes from the proposal for a two-month summer workshop at Dartmouth College, written in 1955 by McCarthy, Minsky, Rochester and Shannon, which took place in 1956. Newell, Simon and Shaw's Logic Theorist, a program that proved theorems from *Principia Mathematica*, was presented there (general background; see Newell and Simon, 1956). Early AI was dominated by symbolic search and reasoning.

Rosenblatt (1958) published the **perceptron**: a threshold unit with a learning rule that adjusts weights after each mistake. You will implement it below. Widrow and Hoff (1960) trained similar adaptive units with the least-mean-squares rule. Weizenbaum (1966) published ELIZA, a pattern-matching program that imitated a conversation with a therapist; its simple rules led many users to read understanding into it, a reaction Weizenbaum criticised in *Computer Power and Human Reason* (1976).

### 1969 to the 1980s: limits, knowledge, and a way to train deeper networks

Minsky and Papert's *Perceptrons* (1969) analysed what single-layer perceptrons can and cannot represent, for example parity (of which XOR is the two-input case) and connectedness. The results are correct mathematics. How much the book itself reduced interest in neural networks is debated; funding and fashion also moved toward symbolic AI at the time.

The Lighthill report (1973), written for the UK Science Research Council, was critical of the field's progress toward its larger goals, and is commonly cited as a factor in reduced UK support for AI research.

Through the 1970s and 1980s, many systems encoded expert knowledge as rules. DENDRAL and MYCIN (Stanford) were early examples in chemistry and medicine; R1, later called XCON, configured computer orders for Digital Equipment Corporation (McDermott, 1982). Japan's Fifth Generation Computer Systems project began in 1982 (Feigenbaum and McCorduck, 1983). Hopfield (1982) published a network model of associative memory. By the end of the 1980s, commentators described a second period of disappointment as the cost of building and maintaining large rule bases became clear. The details of its causes are debated.

Meanwhile, the method that makes deep networks trainable took shape. Reverse-mode automatic differentiation, the general form of backpropagation, was described by Linnainmaa in 1970; Werbos (1974) proposed using it to train neural networks. Rumelhart, Hinton and Williams (1986) showed in *Nature* that backpropagation learns useful internal representations in hidden layers, and that paper drew wide attention.

### 1989 to 2011: convolutions, kernels and statistical learning

LeCun et al. (1989) trained a convolutional network with backpropagation to read handwritten zip-code digits; LeNet-5 (LeCun, Bottou, Bengio and Haffner, 1998) refined the design and is the ancestor of the convolutional networks of [9.1](../../09-architectures/01-convolutional-networks/README.md). Cybenko (1989) proved that a network with one hidden layer of sigmoidal units (and enough of them) can approximate any continuous function on a compact set arbitrarily well, a statement about what is representable, not about what is learnable.

In the 1990s the centre of gravity of machine learning moved to methods with clean statistical theory. Cortes and Vapnik (1995) published the support vector machine in its soft-margin form; Freund and Schapire (1997) published AdaBoost; Breiman (2001) published random forests. Hochreiter and Schmidhuber (1997) published the long short-term memory (LSTM) network, a recurrent architecture that eases the vanishing-gradient problem for sequences. In May 1997 IBM's Deep Blue defeated the world chess champion Garry Kasparov in a six-game match, 3.5 to 2.5; it did so mainly through specialised hardware and massive search with a hand-designed evaluation function, not through learning in the modern sense (Campbell, Hoane and Hsu, 2002).

Hinton, Osindero and Teh (2006) published a method for training deep belief networks layer by layer, which helped restart interest in deep networks. Deng et al. (2009) presented **ImageNet**, a database of millions of labelled images organised by the WordNet hierarchy, which later underlay an annual classification challenge.

### 2012 to 2016: deep learning on GPUs

In the 2012 ImageNet challenge, AlexNet (Krizhevsky, Sutskever and Hinton, 2012), a convolutional network trained on GPUs, reached a top-5 error of 15.3% against 26.2% for the next best entry. Within a few years deep networks became the default in vision and speech. Mikolov et al. (2013) published word2vec embeddings. Goodfellow et al. (2014) introduced generative adversarial networks. Sutskever, Vinyals and Le (2014) introduced sequence-to-sequence learning, and Bahdanau, Cho and Bengio (2014) added the attention mechanism to translation. He et al. (2015) published residual networks, which made very deep networks trainable. Mnih et al. (2015) reported a deep Q-network that learned to play many Atari games from pixels.

In March 2016, DeepMind's AlphaGo defeated the professional Go player Lee Sedol 4 games to 1 in Seoul (TechCrunch, 15 March 2016), after the system's design combining deep networks, tree search and reinforcement learning had been published (Silver et al., 2016). Go had been considered far out of reach for search alone because of its branching factor (see [4.4 Monte Carlo tree search](../../04-roots-of-ai/04-monte-carlo-tree-search/README.md)).

### 2017 to 2022: the Transformer and scale

Vaswani et al. (2017) introduced the **Transformer**, an architecture built on attention without recurrence ([9.5](../../09-architectures/05-transformer-from-scratch/README.md)). In 2018, Devlin et al. released BERT, an encoder pretrained on masked-word prediction, and Radford et al. released the first GPT, a decoder pretrained to predict the next token. In 2019 OpenAI released GPT-2 in stages (Radford et al., 2019). Kaplan et al. (2020) found that language-model loss falls as a power law in model size, data and compute, and Brown et al. (2020) reported GPT-3, with 175 billion parameters, and its ability to perform tasks from a few examples in the prompt. Hoffmann et al. (2022) argued, from experiments, that for a fixed compute budget models of the time were too large for the amount of data they were trained on. Ho et al. (2020) introduced denoising diffusion models for images, and Rombach et al. (2022) the latent diffusion approach behind Stable Diffusion. Jumper et al. (2021) described AlphaFold 2, which had achieved a large jump in accuracy of protein structure prediction at the CASP14 assessment in 2020. Ouyang et al. (2022) fine-tuned GPT-3 with human feedback ([16.5](../../16-safety-ethics-law/05-alignment/README.md) in Part 16, [12.14](../../12-llms/14-rlhf/README.md)), and OpenAI released ChatGPT on 30 November 2022, which brought chat-style language models to a very large public audience.

### 2023 to 2026

Touvron et al. released LLaMA in 2023 with weights available to researchers; OpenAI published GPT-4 in March 2023. Models that spend extra computation reasoning before answering, trained with reinforcement learning on tasks with checkable answers, appeared from 2024 (OpenAI announced o1 on 12 September 2024); DeepSeek released DeepSeek-R1 with a technical report in January 2025. The EU AI Act entered into force in August 2024 ([16.6](../../16-safety-ethics-law/06-ai-regulation/README.md)). Honours followed the technology: Bengio, Hinton and LeCun received the 2018 ACM Turing Award; the 2024 Nobel Prize in Physics went to Hopfield and Hinton, and half of the 2024 Nobel Prize in Chemistry to Hassabis and Jumper (the other half to Baker). The chapter stops listing individual events here. For the state of the field as of late 2026 and what is and is not known, read [17.4 The frontier](../04-the-frontier/README.md).

### What a single perceptron cannot do

The perceptron outputs 1 when w·x + b > 0. Try XOR, which should output 0, 1, 1, 0 for inputs (0,0), (0,1), (1,0), (1,1). We would need b ≤ 0 (from the first case), w₂ + b > 0, w₁ + b > 0, and w₁ + w₂ + b ≤ 0. Adding the middle two gives w₁ + w₂ + 2b > 0, and so w₁ + w₂ + b > −b ≥ 0, which contradicts the fourth. No weights exist. A network with a hidden layer has no such obstruction, and backpropagation (1986) is a way to find its weights.

The **perceptron convergence theorem** (Rosenblatt; the standard bound is due to Novikoff, 1962) says that on linearly separable data the rule stops after a finite number of mistakes. If every ‖x‖ ≤ R and some unit-length weight vector separates the data with margin γ (every point at distance at least γ on the correct side), the total number of mistakes, counted over all passes through the data, is at most (R/γ)².

## Build it

Code is in [`src/aihistory.py`](src/aihistory.py).

### Step 1: a queryable timeline

The module stores the milestones named above, each with a source key that appears in the references.

```python
from aihistory import TIMELINE, events_between, events_per_decade

for e in events_between(1990, 2012):
    print(e.year, e.what)
print(events_per_decade())
```

```text
1995 Cortes and Vapnik publish the soft-margin support vector machine
1997 Deep Blue defeats Kasparov
1997 Hochreiter and Schmidhuber publish the LSTM
1998 LeCun, Bottou, Bengio and Haffner publish LeNet-5
2009 ImageNet is presented at CVPR
2012 AlexNet wins the ImageNet challenge
{1940: 1, 1950: 3, 1960: 2, 1970: 1, 1980: 2, 1990: 4, 2000: 1, 2010: 5, 2020: 3}
```

The timeline is a short selection, not a census. The counts per decade reflect what this chapter chose, not how much happened.

### Step 2: Rosenblatt's learning rule on AND, OR and XOR

```python
import numpy as np
from aihistory import perceptron_train, perceptron_predict

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
for name, y in [("AND", [0, 0, 0, 1]), ("OR", [0, 1, 1, 1]), ("XOR", [0, 1, 1, 0])]:
    w, b, mistakes = perceptron_train(X, y, max_epochs=100)
    print(f"{name}: epochs run={len(mistakes)}, mistakes in last epoch={mistakes[-1]}, predictions={perceptron_predict(w, b, X)}")
```

```text
AND: epochs run=6, mistakes in last epoch=0, predictions=[0 0 0 1]
OR: epochs run=4, mistakes in last epoch=0, predictions=[0 1 1 1]
XOR: epochs run=100, mistakes in last epoch=4, predictions=[1 1 0 0]
```

AND and OR are learned in a handful of passes and stop with zero mistakes. XOR never stops: the last epoch still makes mistakes after all 100, as the argument above predicts.

### Step 3: check the mistake bound

We build separable data, compute the margin γ of a known separating direction, and compare the total mistakes with the bound. Our perceptron has a bias b, which is the same as a weight on an extra input that is always 1. That extra input raises the largest point norm from R to √(R² + 1), so the bound to check is (R² + 1)/γ².

```python
rng = np.random.default_rng(0)
pts = rng.normal(size=(300, 2))
direction = np.array([1.0, -1.0]) / np.sqrt(2)          # unit-length separator, no bias
dist = pts @ direction
pts = pts[np.abs(dist) > 0.3]                            # keep points at least 0.3 from the boundary
labels = (pts @ direction > 0).astype(int)

R = np.linalg.norm(pts, axis=1).max()
gamma = np.abs(pts @ direction).min()
w, b, mistakes = perceptron_train(pts, labels, max_epochs=1000)
print("points:", len(pts), " total mistakes:", sum(mistakes), " bound (R^2+1)/gamma^2:", round((R**2 + 1) / gamma**2, 1))
```

```text
points: 245  total mistakes: 12  bound (R^2+1)/gamma^2: 182.1
```

The bound is a worst-case guarantee, and the observed number of mistakes is far below it.

### Step 4: one hidden layer solves XOR

```python
from aihistory import train_two_layer, two_layer_predict

xor = [0, 1, 1, 0]
results = []
for seed in range(10):
    params = train_two_layer(X, xor, hidden=4, lr=0.5, steps=5000, seed=seed)
    results.append(bool((two_layer_predict(params, X) == xor).all()))
print("seeds that solve XOR:", [s for s, ok in enumerate(results) if ok])
print("solved:", sum(results), "of", len(results))
```

```text
seeds that solve XOR: [1, 2, 3, 4, 5, 6, 7, 8, 9]
solved: 9 of 10
```

A network with four hidden tanh units trained by backpropagation solves XOR for most random initialisations, but not all: some runs converge to a poor stationary point where two of the four inputs get output probability 0.5, and more steps do not help. That is a small instance of a real feature of neural network training, and part of why initialisation and optimisers got attention.

## Use it

scikit-learn includes the perceptron algorithm. On the separable data of Step 3 both implementations separate the classes perfectly.

```python
from sklearn.linear_model import Perceptron

clf = Perceptron(max_iter=1000, tol=None, shuffle=False, random_state=0).fit(pts, labels)
print("sklearn training accuracy:", clf.score(pts, labels))
print("ours   training accuracy:", float((perceptron_predict(w, b, pts) == labels).mean()))
```

```text
sklearn training accuracy: 1.0
ours   training accuracy: 1.0
```

The learned weights can differ (the separator is not unique), but both have zero training error, as the convergence theorem requires.

## Common mistakes

- **Treating "AI winter" as one clean event.** The label covers several episodes with different causes in different countries. Cite the source for a claim about causes rather than repeating the folklore.
- **Crediting one person with an idea that took many steps.** Backpropagation has roots in Linnainmaa (1970) and Werbos (1974) as well as Rumelhart, Hinton and Williams (1986). Many ideas that look sudden had earlier versions.
- **Reading Minsky and Papert as "neural networks do not work".** The book proves limits for single-layer perceptrons. It does not prove limits for networks with hidden layers.
- **Equating a landmark with an invention.** The 2012 ImageNet result combined older ideas (convolutions, backpropagation) with large labelled data and GPUs. Check which force did the work.
- **Quoting recent dates from memory.** The newest events are the ones most often misdated. Check the primary source.

## Summary

- The field began with McCulloch and Pitts (1943), Turing (1950) and the Dartmouth proposal (1955, workshop 1956), and has alternated between enthusiasm and disappointment.
- Rosenblatt's perceptron (1958) learns by correcting mistakes and converges on linearly separable data, with at most (R/γ)² mistakes; it cannot represent XOR.
- Backpropagation (Linnainmaa 1970, Werbos 1974, Rumelhart-Hinton-Williams 1986) trains hidden layers, which removes the single-layer limitation.
- The 1990s were dominated by statistical learning (SVMs, boosting, random forests); AlexNet (2012) showed the power of deep networks with GPUs and large labelled data.
- The Transformer (2017) and large-scale pretraining led to BERT, GPT-3 and chat models; ChatGPT was released on 30 November 2022.
- For each milestone ask whether ideas, data and compute, or expectations drove it.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- McCulloch, W. S., Pitts, W. (1943). A logical calculus of the ideas immanent in nervous activity. Bulletin of Mathematical Biophysics 5, 115-133.
- Hebb, D. O. (1949). The Organization of Behavior. Wiley.
- Turing, A. M. (1950). Computing machinery and intelligence. Mind 59(236), 433-460.
- McCarthy, J., Minsky, M. L., Rochester, N., Shannon, C. E. (1955). A proposal for the Dartmouth summer research project on artificial intelligence.
- Rosenblatt, F. (1958). The perceptron: a probabilistic model for information storage and organization in the brain. Psychological Review 65(6), 386-408.
- Widrow, B., Hoff, M. E. (1960). Adaptive switching circuits. IRE WESCON Convention Record, part 4, 96-104.
- Novikoff, A. B. J. (1962). On convergence proofs on perceptrons. Symposium on the Mathematical Theory of Automata, 615-622.
- Newell, A., Simon, H. A. (1956). The logic theory machine. IRE Transactions on Information Theory 2(3), 61-79.
- Weizenbaum, J. (1966). ELIZA: a computer program for the study of natural language communication between man and machine. Communications of the ACM 9(1), 36-45.
- Minsky, M., Papert, S. (1969). Perceptrons. MIT Press.
- Linnainmaa, S. (1970). The representation of the cumulative rounding error of an algorithm as a Taylor expansion of the local rounding errors. Master's thesis, University of Helsinki.
- Lighthill, J. (1973). Artificial Intelligence: A General Survey. Science Research Council, UK.
- Werbos, P. J. (1974). Beyond regression: new tools for prediction and analysis in the behavioral sciences. PhD thesis, Harvard University.
- Feigenbaum, E. A., McCorduck, P. (1983). The Fifth Generation. Addison-Wesley.
- Weizenbaum, J. (1976). Computer Power and Human Reason. W. H. Freeman.
- Hopfield, J. J. (1982). Neural networks and physical systems with emergent collective computational abilities. PNAS 79(8), 2554-2558.
- McDermott, J. (1982). R1: a rule-based configurer of computer systems. Artificial Intelligence 19(1), 39-88.
- Rumelhart, D. E., Hinton, G. E., Williams, R. J. (1986). Learning representations by back-propagating errors. Nature 323, 533-536.
- Cybenko, G. (1989). Approximation by superpositions of a sigmoidal function. Mathematics of Control, Signals and Systems 2, 303-314.
- LeCun, Y. et al. (1989). Backpropagation applied to handwritten zip code recognition. Neural Computation 1(4), 541-551.
- Cortes, C., Vapnik, V. (1995). Support-vector networks. Machine Learning 20, 273-297.
- Freund, Y., Schapire, R. E. (1997). A decision-theoretic generalization of on-line learning and an application to boosting. Journal of Computer and System Sciences 55(1), 119-139.
- Campbell, M., Hoane, A. J., Hsu, F.-h. (2002). Deep Blue. Artificial Intelligence 134, 57-83.
- Hochreiter, S., Schmidhuber, J. (1997). Long short-term memory. Neural Computation 9(8), 1735-1780.
- LeCun, Y., Bottou, L., Bengio, Y., Haffner, P. (1998). Gradient-based learning applied to document recognition. Proceedings of the IEEE 86(11), 2278-2324.
- Breiman, L. (2001). Random forests. Machine Learning 45(1), 5-32.
- Hinton, G. E., Osindero, S., Teh, Y.-W. (2006). A fast learning algorithm for deep belief nets. Neural Computation 18(7), 1527-1554.
- Deng, J. et al. (2009). ImageNet: a large-scale hierarchical image database. CVPR 2009.
- Krizhevsky, A., Sutskever, I., Hinton, G. E. (2012). ImageNet classification with deep convolutional neural networks. NeurIPS 2012.
- Mikolov, T. et al. (2013). Efficient estimation of word representations in vector space. arXiv:1301.3781.
- Goodfellow, I. et al. (2014). Generative adversarial nets. NeurIPS 2014.
- Sutskever, I., Vinyals, O., Le, Q. V. (2014). Sequence to sequence learning with neural networks. NeurIPS 2014.
- Bahdanau, D., Cho, K., Bengio, Y. (2014). Neural machine translation by jointly learning to align and translate. arXiv:1409.0473 (ICLR 2015).
- He, K., Zhang, X., Ren, S., Sun, J. (2015). Deep residual learning for image recognition. arXiv:1512.03385 (CVPR 2016).
- Mnih, V. et al. (2015). Human-level control through deep reinforcement learning. Nature 518, 529-533.
- Silver, D. et al. (2016). Mastering the game of Go with deep neural networks and tree search. Nature 529, 484-489.
- Vaswani, A. et al. (2017). Attention is all you need. NeurIPS 2017.
- Radford, A. et al. (2019). Language models are unsupervised multitask learners. OpenAI technical report.
- Radford, A., Narasimhan, K., Salimans, T., Sutskever, I. (2018). Improving language understanding by generative pre-training. OpenAI.
- Devlin, J., Chang, M.-W., Lee, K., Toutanova, K. (2018). BERT: pre-training of deep bidirectional transformers for language understanding. arXiv:1810.04805.
- Ho, J., Jain, A., Abbeel, P. (2020). Denoising diffusion probabilistic models. NeurIPS 2020.
- Kaplan, J. et al. (2020). Scaling laws for neural language models. arXiv:2001.08361.
- Brown, T. et al. (2020). Language models are few-shot learners. NeurIPS 2020.
- Jumper, J. et al. (2021). Highly accurate protein structure prediction with AlphaFold. Nature 596, 583-589.
- Hoffmann, J. et al. (2022). Training compute-optimal large language models. arXiv:2203.15556.
- Rombach, R. et al. (2022). High-resolution image synthesis with latent diffusion models. CVPR 2022.
- Ouyang, L. et al. (2022). Training language models to follow instructions with human feedback. NeurIPS 2022.
- OpenAI (2024). Learning to reason with LLMs (o1). Blog post, 12 September 2024.
- TechCrunch (2016). Google AI beats Go world champion again to complete historic 4-1 series victory. 15 March 2016.
- OpenAI (2022). Introducing ChatGPT. Blog post, 30 November 2022.
- Touvron, H. et al. (2023). LLaMA: open and efficient foundation language models. arXiv:2302.13971.
- OpenAI (2023). GPT-4 technical report. arXiv:2303.08774.
- DeepSeek-AI (2025). DeepSeek-R1: incentivizing reasoning capability in LLMs via reinforcement learning. arXiv:2501.12948.
- Regulation (EU) 2024/1689 (Artificial Intelligence Act).
- The Nobel Prize in Physics 2024 and the Nobel Prize in Chemistry 2024, nobelprize.org.
- ACM A.M. Turing Award 2018 (Bengio, Hinton, LeCun), awards.acm.org.
