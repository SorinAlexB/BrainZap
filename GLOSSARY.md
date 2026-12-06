# Glossary

Alphabetical list of the terms the book defines. Each entry links to the chapter where the term is introduced. Chapter numbers are part.chapter, as in the [roadmap](ROADMAP.md); see also the [cheatsheets](cheatsheets/README.md).

[0-9](#0-9) · [A](#a) · [B](#b) · [C](#c) · [D](#d) · [E](#e) · [F](#f) · [G](#g) · [H](#h) · [I](#i) · [J](#j) · [K](#k) · [L](#l) · [M](#m) · [N](#n) · [O](#o) · [P](#p) · [Q](#q) · [R](#r) · [S](#s) · [T](#t) · [U](#u) · [V](#v) · [W](#w) · [X](#x) · [Z](#z)

## 0-9

**1×1 convolution** ([9.2](book/09-architectures/02-modern-cnns-and-resnets/README.md)): A linear layer over channels at each pixel.

**1-WL test** ([9.12](book/09-architectures/12-graph-neural-networks/README.md)): The Weisfeiler–Leman bound on the power of message-passing GNNs; GIN reaches it.

## A

**A* search** ([4.2](book/04-roots-of-ai/02-heuristic-search/README.md)): Expands the frontier node with the smallest f(n) = g(n) + h(n).

**A/B test** ([5.6](book/05-data-science/06-experiments-and-ab-testing/README.md)): A randomized experiment whose outcome difference is the treatment effect plus measurable noise.

**Abstention** ([13.4](book/13-llm-and-agent-engineering/04-retrieval-augmented-generation/README.md)): Declining to answer when the sources do not contain the answer.

**AC-3** ([4.5](book/04-roots-of-ai/05-constraint-satisfaction/README.md)): An algorithm making every arc consistent in O(c·d³); maintaining it during search is MAC.

**ACF / PACF** ([6.19](book/06-classical-ml/19-time-series-forecasting/README.md)): Autocorrelation and partial autocorrelation functions; the ACF of an MA(q) cuts off after q and the PACF of an AR(p) after p.

**ACID** ([15.7](book/15-system-design/07-transactions/README.md)): Atomicity, consistency (application invariants), isolation and durability.

**Activation patching** ([16.4](book/16-safety-ethics-law/04-mechanistic-interpretability/README.md)): Intervening on activations: denoising tests sufficiency, noising tests necessity.

**Actor-critic** ([11.7](book/11-reinforcement-learning/07-actor-critic-and-ppo/README.md)): Pairs a policy (actor) with a value function (critic) and scores actions with an advantage built from the critic.

**AdaGrad / RMSprop** ([8.8](book/08-deep-learning-core/08-optimizers/README.md)): Per-coordinate scaling by √(Σ g²) (steps shrink forever) or √(EMA of g²).

**Adam** ([8.8](book/08-deep-learning-core/08-optimizers/README.md)): Uses bias-corrected EMAs of g and g² with step η m̂/(√v̂ + ε); defaults 10⁻³, 0.9, 0.999, 10⁻⁸.

**AdamW** ([8.8](book/08-deep-learning-core/08-optimizers/README.md)): Adam with decoupled weight decay θ ← (1 − ηλ) θ outside the adaptive step.

**Additive (Laplace) smoothing** ([6.9](book/06-classical-ml/09-naive-bayes/README.md)): θ_cj = (n_cj + α)/(N_c + αV); the posterior mean under a Dirichlet prior, preventing zero probabilities from vetoing a class.

**Adjacency list** ([1.4](book/01-cs-foundations/04-graphs-and-search/README.md)): A sparse-graph representation using Θ(V + E) memory.

**Adjoint** ([8.4](book/08-deep-learning-core/04-autograd-from-scratch/README.md)): The accumulated gradient of the output with respect to a value in the autograd graph.

**Adjusted Rand index (ARI)** ([6.14](book/06-classical-ml/14-clustering/README.md)): Compares a clustering with known labels.

**Admissible heuristic** ([4.2](book/04-roots-of-ai/02-heuristic-search/README.md)): A heuristic h that never overestimates; then the first goal A* removes is optimal.

**Adversarial example** ([16.1](book/16-safety-ethics-law/01-robustness-and-adversarial-examples/README.md)): x + δ with ‖δ‖ small that the model gets wrong.

**Adversarial training** ([16.1](book/16-safety-ethics-law/01-robustness-and-adversarial-examples/README.md)): min over θ of the max over δ of the loss; the most reliable empirical defence.

**Affine coupling layer** ([9.9](book/09-architectures/09-normalizing-flows/README.md)): Keeps half the coordinates and scales and shifts the rest using networks of the kept half; log det = Σ s.

**Affine quantization** ([14.7](book/14-ml-production/07-edge-deployment/README.md)): q = clamp(round(x/s) + z) and x̂ = s(q − z); error ≤ s/2, MSE about s²/12.

**Agent** ([13.7](book/13-llm-and-agent-engineering/07-the-agent-loop/README.md)): A model in a loop: read the transcript, choose an action, run it, append the observation, repeat until a final answer.

**Agglomerative clustering** ([6.14](book/06-classical-ml/14-clustering/README.md)): Merges the closest pair of clusters n − 1 times; single, complete, average and Ward linkage define "closest".

**Agnostic learning** ([7.1](book/07-statistical-learning-theory/01-pac-learning/README.md)): No assumption that H contains a perfect hypothesis; for finite H, m ≥ 2 ln(2|H|/δ)/ε² suffices.

**AI winter** ([17.1](book/17-history-research-careers/01-history-of-ai/README.md)): A period of disappointment after enthusiasm; the field has alternated between the two.

**ALCOA** ([14.10](book/14-ml-production/10-governance-and-model-lifecycle/README.md)): Attributable, Legible, Contemporaneous, Original, Accurate: the properties of a trustworthy record, mapped to the actor, readable JSON, write-time clock, hash chain and checks of an audit log.

**AlexNet** ([17.1](book/17-history-research-careers/01-history-of-ai/README.md)): The 2012 deep CNN that showed the power of deep networks with GPUs and large labelled data.

**Aliasing** ([10.6](book/10-applied-domains/06-speech-and-audio/README.md)): Sampling at sr Hz represents frequencies only up to sr/2; higher tones fold to |f − sr·round(f/sr)|.

**ALiBi** ([12.10](book/12-llms/10-long-context/README.md)): A positional method with distance-dependent attention bias that has relative-position dependence by construction.

**Alpha-beta pruning** ([4.3](book/04-roots-of-ai/03-adversarial-search/README.md)): Carries α and β and cuts a branch when α ≥ β; with perfect ordering evaluates b^⌈d/2⌉ + b^⌊d/2⌋ − 1 leaves.

**ALS (alternating least squares)** ([6.18](book/06-classical-ml/18-recommender-systems/README.md)): Alternates exact ridge solves with monotone decrease and parallelism per user.

**Amdahl's law** ([1.6](book/01-cs-foundations/06-how-computers-work/README.md)): The speedup from parallelism is capped at 1/(1 − p), where p is the parallelizable fraction.

**Amortized cost** ([1.2](book/01-cs-foundations/02-data-structures/README.md)): Average cost per operation over a sequence; a dynamic array's append is O(1) amortized because geometric growth makes total copying O(n).

**Anchor box** ([10.2](book/10-applied-domains/02-detection-and-segmentation/README.md)): A reference box at every feature-map cell for which the network predicts offsets (tx, ty, tw, th).

**Anscombe's quartet** ([5.3](book/05-data-science/03-exploratory-data-analysis/README.md)): Datasets with identical summary statistics and completely different shapes.

**Argmin** ([2.1](book/02-math-foundations/01-functions-and-algebra/README.md)): The input where the minimum is attained, not the minimum value.

**ARIMA** ([6.19](book/06-classical-ml/19-time-series-forecasting/README.md)): ARIMA(p, d, q) is ARMA on the d-times differenced series.

**Arithmetic intensity** ([14.4](book/14-ml-production/04-gpu-programming-basics/README.md)): I = FLOP/bytes, which decides whether a kernel is compute- or memory-bound.

**Array (NumPy)** ([0.6](book/00-start-here/06-numpy-essentials/README.md)): A block of contiguous data with a shape and a dtype; reshape re-reads the data and slicing returns views.

**Attention** ([9.4](book/09-architectures/04-attention/README.md)): softmax(Q Kᵀ / √d_k) V, a soft lookup returning values weighted by query-key similarity.

**Autoencoder** ([9.7](book/09-architectures/07-autoencoders-and-vaes/README.md)): Compresses x to a k-dimensional code and reconstructs it; a linear one learns PCA's subspace.

**Automatic differentiation** ([8.4](book/08-deep-learning-core/04-autograd-from-scratch/README.md)): Applying the chain rule to recorded elementary operations; exact up to rounding.

**AutoML** ([6.7](book/06-classical-ml/07-cross-validation-and-tuning/README.md)): Searches model families and hyperparameters together (the CASH problem); cost-frugal versions spend more trials on cheap, promising configurations.

**Autoscaling** ([14.6](book/14-ml-production/06-model-serving/README.md)): Changing the replica count from a measured signal; the Kubernetes rule is desired = ceil(current × observed / target), with a tolerance, bounds and a scale-down stabilisation window.

**Availability** ([15.1](book/15-system-design/01-reliability-scalability-maintainability/README.md)): Multiplies in series and is 1 − Π(1 − Aᵢ) in parallel, assuming independence; each extra nine is ten times less downtime.

**Average precision** ([6.6](book/06-classical-ml/06-evaluation-metrics/README.md)): A summary of the precision-recall curve that depends on the base rate (random ≈ prevalence).

**Average precision (detection) / mAP** ([10.2](book/10-applied-domains/02-detection-and-segmentation/README.md)): The area under the precision-recall curve of score-sorted detections; mAP averages over classes, COCO also over IoU thresholds 0.5 to 0.95.

**Average treatment effect (ATE)** ([3.15](book/03-probability-and-statistics/15-causal-inference/README.md)): E[Y(1) − Y(0)]; the naive treated-versus-untreated difference equals the effect plus selection bias.

**Avro** ([15.4](book/15-system-design/04-encoding-and-evolution/README.md)): A binary format identifying fields by position and resolving writer and reader schemas by name; the writer's schema must travel with the data.

## B

**Backbone and head** ([10.1](book/10-applied-domains/01-image-classification-and-transfer/README.md)): A classifier's feature extractor (transfers) and its task-specific class-score layers (replaced).

**Backdoor criterion** ([3.15](book/03-probability-and-statistics/15-causal-inference/README.md)): Z contains no descendant of T and blocks all backdoor paths; then P(y | do(t)) = Σ_z P(y | t, z) P(z).

**Back-of-envelope estimate** ([15.11](book/15-system-design/11-system-design-method/README.md)): Convert to per-second, take a peak factor, multiply by size, retention and replicas, keep units and state assumptions.

**Backpropagation** ([8.3](book/08-deep-learning-core/03-backpropagation-by-hand/README.md)): The chain rule applied from the loss backwards, reusing every intermediate; one backward pass costs about twice a forward pass.

**Backpropagation (chain of Jacobians)** ([2.11](book/02-math-foundations/11-chain-rule-and-jacobians/README.md)): Multiplying the Jacobians from the loss end while carrying one gradient vector, costing a few forward passes regardless of parameter count.

**Backpropagation through time (BPTT)** ([9.3](book/09-architectures/03-rnns-and-lstms/README.md)): Ordinary backprop on the unrolled graph.

**Backward and forward compatibility** ([15.4](book/15-system-design/04-encoding-and-evolution/README.md)): Backward: new code reads old data. Forward: old code reads new data.

**Bag of words** ([10.4](book/10-applied-domains/04-classical-nlp/README.md)): Maps a document to its term counts and forgets order.

**Bagging** ([6.11](book/06-classical-ml/11-random-forests/README.md)): Fits each tree on a bootstrap sample and averages; reduces variance, leaves bias unchanged.

**Base rate** ([3.2](book/03-probability-and-statistics/02-conditional-probability-and-bayes/README.md)): The prior prevalence of a condition; it dominates, e.g. P(sick | +) ≈ 9% for a 90%-sensitive, 91%-specific test at 1% prevalence.

**Baseline** ([0.3](book/00-start-here/03-your-first-model/README.md)): A trivial model, such as the majority guess, that any real model must beat to be worth using.

**Baseline (variance reduction)** ([11.6](book/11-reinforcement-learning/06-policy-gradients/README.md)): A function b(S_t) subtracted from the return; it leaves the expectation unchanged and can reduce variance.

**Basis** ([2.5](book/02-math-foundations/05-vector-spaces-basis-rank/README.md)): An independent spanning list of vectors; every vector has unique coordinates in it, and the common size of all bases is the dimension.

**Batch normalization** ([8.9](book/08-deep-learning-core/09-normalization/README.md)): Normalizes each feature over the batch, then applies a learned scale γ and shift β; uses batch statistics in training and running averages in evaluation.

**Batch vs online serving** ([14.6](book/14-ml-production/06-model-serving/README.md)): Batch when inputs are known in advance; online when they exist only at request time.

**Baum–Welch** ([7.6](book/07-statistical-learning-theory/06-hidden-markov-models/README.md)): EM for HMMs using expected transition and emission counts from γ and ξ.

**Bayes' rule** ([3.2](book/03-probability-and-statistics/02-conditional-probability-and-bayes/README.md)): Posterior = likelihood × prior / evidence; in odds form, posterior odds = prior odds × likelihood ratio.

**Bayesian network** ([7.4](book/07-statistical-learning-theory/04-probabilistic-graphical-models/README.md)): A DAG plus conditional probability tables defining p(x) = Πᵢ p(xᵢ | pa(xᵢ)).

**BCa interval** ([3.8](book/03-probability-and-statistics/08-sampling-and-bootstrap/README.md)): A bias- and skew-corrected bootstrap interval, SciPy's default.

**Beam search** ([12.11](book/12-llms/11-decoding-and-sampling/README.md)): Approximately maximises sequence probability; suits one-right-answer tasks and loops on open-ended text.

**Behaviour cloning** ([11.9](book/11-reinforcement-learning/09-offline-rl/README.md)): Supervised learning of logged actions; ignores rewards and its error compounds with the square of the horizon.

**Bellman expectation equation** ([11.2](book/11-reinforcement-learning/02-markov-decision-processes/README.md)): v_π(s) = Σ_a π(a|s)[r(s, a) + γ Σ p(s′|s, a) v_π(s′)]; in matrix form v_π = (I − γ P_π)⁻¹ r_π.

**Bellman optimality equation** ([11.2](book/11-reinforcement-learning/02-markov-decision-processes/README.md)): v*(s) = max_a [r(s, a) + γ Σ p(s′|s, a) v*(s′)]; nonlinear.

**Benchmark contamination** ([12.19](book/12-llms/19-evaluating-llms/README.md)): Test data leaking into training, checked by n-gram overlap.

**Benjamini–Hochberg procedure** ([3.11](book/03-probability-and-statistics/11-hypothesis-testing/README.md)): Controls the expected share of false discoveries and keeps far more power than Bonferroni.

**Bernoulli distribution** ([3.5](book/03-probability-and-statistics/05-common-distributions/README.md)): A single yes/no trial, the base of binomial, Poisson, exponential and gamma.

**BERT** ([12.3](book/12-llms/03-encoder-models-bert/README.md)): An encoder Transformer without the causal mask, pretrained with masked language modeling.

**Bessel's correction** ([3.4](book/03-probability-and-statistics/04-expectation-variance-covariance/README.md)): Dividing by n − 1 for an unbiased sample variance; the MLE divides by n.

**Beta distribution** ([3.5](book/03-probability-and-statistics/05-common-distributions/README.md)): A distribution on (0, 1), the usual prior for a probability.

**bfloat16** ([1.7](book/01-cs-foundations/07-floating-point/README.md)): A 16-bit float with 1 sign, 8 exponent and 7 fraction bits: float32's range with lower precision.

**BFS (breadth-first search)** ([1.4](book/01-cs-foundations/04-graphs-and-search/README.md)): Graph search with a queue that finds fewest-edge paths in Θ(V + E).

**Bias** ([6.3](book/06-classical-ml/03-bias-variance-and-overfitting/README.md)): The error of the average fit, from a model class too rigid for f.

**Bias–variance decomposition** ([6.3](book/06-classical-ml/03-bias-variance-and-overfitting/README.md)): Expected squared test error = σ² (noise) + bias² + variance.

**BIC** ([7.5](book/07-statistical-learning-theory/05-em-and-gaussian-mixtures/README.md)): Bayesian information criterion, used to choose the number of mixture components K.

**Big-O notation** ([1.1](book/01-cs-foundations/01-complexity-and-big-o/README.md)): f(n) = O(g(n)) means f(n) ≤ c·g(n) for all large n; it describes how steps grow with input size, ignoring constants and smaller terms.

**Binary heap** ([1.2](book/01-cs-foundations/02-data-structures/README.md)): An array-stored tree (children at 2i+1, 2i+2) with O(1) peek at the minimum, O(log n) push and pop, and O(n) heapify.

**Binomial coefficient C(n, k)** ([1.5](book/01-cs-foundations/05-discrete-math-and-logic/README.md)): n!/(k!(n−k)!), the number of unordered selections of k items from n.

**Binomial distribution** ([3.5](book/03-probability-and-statistics/05-common-distributions/README.md)): Count of successes in n trials: mean np, variance np(1 − p).

**Bloom filter** ([15.3](book/15-system-design/03-storage-engines/README.md)): A bit-array set summary with false-positive probability p ≈ (1 − e^(−kn/m))^k and no false negatives.

**Blue-green deployment** ([14.9](book/14-ml-production/09-mlops-pipelines-and-ci-cd/README.md)): Two full environments, one live; traffic is switched to the idle one after smoke tests, and switching back is the rollback.

**BM25** ([13.5](book/13-llm-and-agent-engineering/05-advanced-rag/README.md)): A TF-IDF improvement with term-frequency saturation (k1) and length normalisation (b).

**Bonferroni correction** ([3.11](book/03-probability-and-statistics/11-hypothesis-testing/README.md)): Reject at p ≤ α/m to control the chance of any false positive.

**Bootstrap** ([3.8](book/03-probability-and-statistics/08-sampling-and-bootstrap/README.md)): Resample n points with replacement B times and recompute the statistic; the spread estimates its SE.

**Bootstrapping** ([11.4](book/11-reinforcement-learning/04-monte-carlo-and-td/README.md)): Updating an estimate from another estimate, as TD does.

**Box–Muller transform** ([3.5](book/03-probability-and-statistics/05-common-distributions/README.md)): sqrt(−2 ln U1)·(cos 2πU2, sin 2πU2) gives two independent N(0, 1) samples.

**Bradley–Terry model** ([12.14](book/12-llms/14-rlhf/README.md)): P(y_w ≻ y_l) = σ(r(y_w) − r(y_l)).

**Brier score** ([6.6](book/06-classical-ml/06-evaluation-metrics/README.md)): A proper scoring rule for probabilities (with log-loss).

**Broadcast hash join** ([15.9](book/15-system-design/09-batch-processing/README.md)): Needs a small side and no shuffle; sort-merge joins work for any size.

**Broadcasting** ([0.6](book/00-start-here/06-numpy-essentials/README.md)): NumPy's rule that compares shapes from the right; sizes must be equal or 1.

**B-tree** ([15.3](book/15-system-design/03-storage-engines/README.md)): Sorted keys in fixed pages updated in place; height about log_b(n).

**Byte-pair encoding (BPE)** ([12.2](book/12-llms/02-tokenization/README.md)): Starts with 256 byte tokens and repeatedly merges the most frequent adjacent pair, giving an ordered merge list; GPT-2 has 50,257 ids.

## C

**Cache line** ([1.6](book/01-cs-foundations/06-how-computers-work/README.md)): The 64-byte (sometimes 128-byte) unit in which data moves up the memory hierarchy.

**Calibration (ECE)** ([6.6](book/06-classical-ml/06-evaluation-metrics/README.md)): Whether predicted probabilities match frequencies; expected calibration error and reliability tables show miscalibration that ranking metrics cannot see.

**Calibration within groups** ([16.2](book/16-safety-ethics-law/02-fairness/README.md)): A score meaning the same probability in every group.

**Cannibalisation** ([15.14](book/15-system-design/14-ml-system-design/README.md)): A model optimising clicks displaces items that earn more, so the quantity that pays falls; rank by expected margin and measure that KPI.

**CAP theorem** ([15.8](book/15-system-design/08-consistency-and-consensus/README.md)): With a partition, a linearizable register cannot answer every request: choose refusing (CP) or answering stale (AP).

**CART** ([6.10](book/06-classical-ml/10-decision-trees/README.md)): Greedy tree growing: try every feature and midpoint threshold and keep the split with the largest impurity decrease.

**Catastrophic cancellation** ([1.7](book/01-cs-foundations/07-floating-point/README.md)): Subtracting nearly equal numbers exposes earlier rounding errors; fix it with algebra, two-pass variance or `log1p`.

**Cauchy–Schwarz inequality** ([2.6](book/02-math-foundations/06-norms-inner-products-projections/README.md)): |⟨x, y⟩| ≤ ‖x‖‖y‖.

**Causal mask** ([9.4](book/09-architectures/04-attention/README.md)): Sets scores for future positions to −∞.

**CDF (cumulative distribution function)** ([3.3](book/03-probability-and-statistics/03-random-variables/README.md)): F(x) = P(X ≤ x); F′ = f and P(a < X ≤ b) = F(b) − F(a).

**Central difference check** ([1.10](book/01-cs-foundations/10-software-engineering-for-ml/README.md)): Comparing a hand-written gradient against central differences; a correct one agrees to about 1e-8 in float64.

**Central limit theorem** ([3.7](book/03-probability-and-statistics/07-lln-and-clt/README.md)): √n(X̄n − μ)/σ → N(0, 1) in distribution for any i.i.d. source with finite variance; the error is O(1/√n) (Berry–Esseen).

**Certainty factor** ([4.8](book/04-roots-of-ai/08-expert-systems-and-fuzzy-logic/README.md)): MYCIN-style measure of belief; a heuristic that matches probability only under independence.

**Chain of thought** ([12.16](book/12-llms/16-reasoning-models/README.md)): Spending extra tokens on intermediate steps; helps multi-step problems, not simple lookups.

**Chain rule** ([2.9](book/02-math-foundations/09-derivatives/README.md)): (f(g(x)))′ = f′(g(x)) g′(x).

**Champion and challenger** ([14.8](book/14-ml-production/08-monitoring-and-drift/README.md)): The production model and a candidate scored on the same live requests; paired per-request losses need far fewer requests than an unpaired A/B split.

**Chebyshev's inequality** ([3.7](book/03-probability-and-statistics/07-lln-and-clt/README.md)): P(|X − μ| ≥ kσ) ≤ 1/k².

**Cholesky decomposition** ([3.6](book/03-probability-and-statistics/06-multivariate-gaussian/README.md)): Σ = LLᵀ, used to sample with μ + Lz and to compute log det Σ = 2 Σ log Lii.

**Chunking** ([13.4](book/13-llm-and-agent-engineering/04-retrieval-augmented-generation/README.md)): Splitting documents into retrievable pieces; it strongly affects both retrieval and reading.

**Classification head** ([12.4](book/12-llms/04-fine-tuning-encoders/README.md)): Pooling, dropout and one linear layer; for K classes and width d it adds K·d + K parameters.

**CLIP** ([10.3](book/10-applied-domains/03-vision-transformers-and-clip/README.md)): Trains an image and a text encoder so matching pairs have high cosine similarity, via symmetric cross-entropy over the N×N similarity matrix with a learned temperature.

**Closure** ([0.5](book/00-start-here/05-python-functions-classes-modules/README.md)): A function that remembers variables from the scope where it was created.

**[CLS] token** ([12.3](book/12-llms/03-encoder-models-bert/README.md)): A special token whose vector summarises the input in BERT.

**Coding agent** ([13.11](book/13-llm-and-agent-engineering/11-coding-and-computer-use-agents/README.md)): An agent loop around one tool, "run the tests": propose an edit, apply, test in a sandbox, keep or revert.

**Cohen's kappa** ([5.9](book/05-data-science/09-data-quality-and-labeling/README.md)): (p_o − p_e)/(1 − p_e), correcting raw agreement for chance.

**Coherence (NPMI)** ([12.6](book/12-llms/06-topic-modeling/README.md)): A label-free topic-quality measure that helps choose K.

**Collaborative filtering** ([6.18](book/06-classical-ml/18-recommender-systems/README.md)): Predicting from patterns across users; neighbourhood methods average similar items, latent factor models use dot products.

**Collider** ([3.15](book/03-probability-and-statistics/15-causal-inference/README.md)): A node where two arrows meet; conditioning on it opens a path, whereas conditioning on the middle of a chain or fork blocks it.

**Column-level lineage** ([14.10](book/14-ml-production/10-governance-and-model-lifecycle/README.md)): For each derived column, its source columns and operation, so you can ask which raw columns a feature depends on and which features use a given column.

**Combiner** ([15.9](book/15-system-design/09-batch-processing/README.md)): Pre-aggregates inside map tasks and must not change the result.

**Complement rule** ([3.1](book/03-probability-and-statistics/01-probability-basics/README.md)): P(Aᶜ) = 1 − P(A), the easiest route for "at least one" problems.

**Comprehension** ([0.4](book/00-start-here/04-python-basics/README.md)): Python syntax that builds a list in one line from a loop.

**Compute-optimal training (Chinchilla)** ([12.8](book/12-llms/08-pretraining-and-scaling-laws/README.md)): Hoffmann et al.: N and D should grow about equally, roughly 20 tokens per parameter.

**Computer-use agent** ([13.11](book/13-llm-and-agent-engineering/11-coding-and-computer-use-agents/README.md)): An agent that acts on pixels from screenshots; treat the screen as untrusted and require confirmation for consequential clicks.

**Condition number** ([2.8](book/02-math-foundations/08-singular-value-decomposition/README.md)): κ(A) = σ₁/σₙ; a solve loses about log₁₀ κ digits, and κ(AᵀA) = κ(A)².

**Conditional probability** ([3.2](book/03-probability-and-statistics/02-conditional-probability-and-bayes/README.md)): P(A | B) = P(A ∩ B)/P(B): restrict to B, then measure A inside it.

**Condorcet effect** ([13.10](book/13-llm-and-agent-engineering/10-multi-agent-systems/README.md)): Majority voting over n independent agents with accuracy p > 0.5 beats one agent; correlation erases the gain.

**Confidence interval** ([3.10](book/03-probability-and-statistics/10-confidence-intervals/README.md)): A procedure whose interval contains the fixed true value in a fraction 1 − α of repeated experiments (its coverage).

**Confident learning** ([5.9](book/05-data-science/09-data-quality-and-labeling/README.md)): Finding noisy labels by comparing each example's given label with the model's confident out-of-fold prediction.

**Confusion matrix** ([0.3](book/00-start-here/03-your-first-model/README.md)): A table of true class against predicted class that shows which mistakes a classifier makes.

**Conjugate prior (Beta-binomial)** ([3.13](book/03-probability-and-statistics/13-bayesian-inference/README.md)): A Beta(a, b) prior with k of n successes gives Beta(a + k, b + n − k).

**Conjunctive normal form (CNF)** ([4.6](book/04-roots-of-ai/06-logic-and-knowledge-representation/README.md)): A conjunction of clauses; every formula converts to it.

**Consensus** ([15.8](book/15-system-design/08-consistency-and-consensus/README.md)): Agreement among nodes, equivalent to total order broadcast; needs a majority alive and, by FLP, timing assumptions for liveness.

**Conservative Q-learning (CQL)** ([11.9](book/11-reinforcement-learning/09-offline-rl/README.md)): Adds α (log Σ_a exp Q − Q(s, a_D)) to lower Q at unsupported actions.

**Consistent hashing** ([15.6](book/15-system-design/06-partitioning/README.md)): A ring with virtual nodes where adding a node moves about 1/(N + 1) of the data, versus N/(N + 1) for `hash mod N`.

**Consistent heuristic** ([4.2](book/04-roots-of-ai/02-heuristic-search/README.md)): h(n) ≤ c(n, a, n′) + h(n′); also means no state is ever reopened.

**Constitutional AI** ([16.5](book/16-safety-ethics-law/05-alignment/README.md)): Replaces much human harmlessness labelling with AI feedback guided by written principles.

**Constrained decoding** ([13.2](book/13-llm-and-agent-engineering/02-structured-output/README.md)): Masks every token that would leave the valid set, guaranteeing format but not content.

**Constraint satisfaction problem (CSP)** ([4.5](book/04-roots-of-ai/05-constraint-satisfaction/README.md)): Variables, domains and constraints; a solution is a complete, consistent assignment.

**Container, container image and image layer** ([14.12](book/14-ml-production/12-containers-and-supply-chain-security/README.md)): An image is a read-only stack of content-addressed layers; a container is a running instance with a writable layer. Later layers only add, so deleting a file does not shrink the image.

**Content addressing** ([14.2](book/14-ml-production/02-data-and-model-versioning/README.md)): Naming data by the hash of its bytes: identical files stored once and any edit gives a new name.

**Context window budget** ([13.8](book/13-llm-and-agent-engineering/08-memory-and-context-engineering/README.md)): available = window − reserve_output − fixed.

**Continuous integration and continuous delivery (CI/CD)** ([14.9](book/14-ml-production/09-mlops-pipelines-and-ci-cd/README.md)): CI tests every merged change automatically; CD keeps every passing change releasable with one action.

**Continuous training** ([14.9](book/14-ml-production/09-mlops-pipelines-and-ci-cd/README.md)): A trigger (schedule, new labels, drift or metric drop) that produces a candidate model; gates decide whether it ships.

**Contrastive learning (NT-Xent / InfoNCE)** ([9.6](book/09-architectures/06-embeddings-and-representation-learning/README.md)): Label-free training where views of one input attract and other inputs repel.

**Convex function** ([2.16](book/02-math-foundations/16-convexity-and-constrained-optimization/README.md)): A function with chords above the graph and a positive semidefinite Hessian; every local minimum is global.

**Convolution layer** ([9.1](book/09-architectures/01-convolutional-networks/README.md)): Slides a small learned kernel over the input; each output channel sums over all input channels; parameters O·C·k² + O independent of image size.

**Core track (Fast track)** ([0.1](book/00-start-here/01-how-to-use-this-book/README.md)): The Core chapters, which never need a Deep chapter; the Full track reads both.

**Cosine schedule** ([8.11](book/08-deep-learning-core/11-training-recipes-and-debugging/README.md)): η_min + (η_base − η_min)(1 + cos πp)/2.

**Cosine similarity** ([2.2](book/02-math-foundations/02-vectors/README.md)): The cosine of the angle between vectors, comparing direction only; the standard way to compare embeddings.

**Cost-complexity pruning** ([6.10](book/06-classical-ml/10-decision-trees/README.md)): Minimizing R(T) + α|leaves(T)|, with α chosen by cross-validation.

**Covariance** ([3.4](book/03-probability-and-statistics/04-expectation-variance-covariance/README.md)): Cov[X, Y] = E[(X − μx)(Y − μy)]; correlation is Cov/(sd·sd) ∈ [−1, 1].

**Covariance matrix** ([3.4](book/03-probability-and-statistics/04-expectation-variance-covariance/README.md)): Σ = E[(x − μ)(x − μ)ᵀ], symmetric positive semidefinite, with Cov[Ax + b] = AΣAᵀ.

**Covariate shift / label shift / concept drift** ([14.8](book/14-ml-production/08-monitoring-and-drift/README.md)): Changes in P(x), P(y) and P(y given x) respectively; only the first two are visible in inputs.

**Credible interval** ([3.13](book/03-probability-and-statistics/13-bayesian-inference/README.md)): An interval holding a stated share of posterior probability; a confidence interval is a statement about the procedure.

**Cross-attention** ([9.5](book/09-architectures/05-transformer-from-scratch/README.md)): Decoder attention to the encoder output.

**Cross-entropy** ([3.14](book/03-probability-and-statistics/14-information-theory/README.md)): H(p, q) = −Σ p log q ≥ H(p).

**Cross-entropy loss** ([8.6](book/08-deep-learning-core/06-loss-functions/README.md)): −z_y + logsumexp(z) from logits; equals entropy of the targets + KL(targets ‖ model); a fresh K-class classifier scores about ln K.

**Crowding problem** ([6.16](book/06-classical-ml/16-manifold-learning/README.md)): Too little room in low dimensions for moderate distances, solved by the heavy-tailed Student-t.

**CTC loss** ([10.6](book/10-applied-domains/06-speech-and-audio/README.md)): Sums over all alignments that collapse to the label sequence with a forward DP in O(T·L); repeats need a blank in between.

**c-TF-IDF** ([12.6](book/12-llms/06-topic-modeling/README.md)): W = tf · log(1 + A/f), class-based TF-IDF used by BERTopic to describe clusters.

**CUPED** ([5.6](book/05-data-science/06-experiments-and-ab-testing/README.md)): Subtracts the part of a metric predicted by a pre-experiment covariate, reducing variance by the factor 1 − ρ².

**Curse of dimensionality** ([6.8](book/06-classical-ml/08-k-nearest-neighbors/README.md)): In high dimensions neighbourhoods stop being local and distances concentrate.

**Cyclical encoding** ([5.5](book/05-data-science/05-feature-engineering/README.md)): Places cyclical values on the unit circle as (sin, cos).

## D

**Dartmouth workshop** ([17.1](book/17-history-research-careers/01-history-of-ai/README.md)): The 1956 workshop, proposed in 1955, that named the field.

**Data augmentation** ([8.10](book/08-deep-learning-core/10-regularization-for-deep-nets/README.md)): Label-preserving transformations resembling real variation.

**Data leakage (fit/transform)** ([5.5](book/05-data-science/05-feature-engineering/README.md)): Statistics must be learned on training rows only (`fit`) and applied unchanged (`transform`); pipelines enforce this inside cross-validation.

**Data parallelism** ([14.5](book/14-ml-production/05-distributed-training/README.md)): Replicating the model across workers; with a mean loss the averaged gradient equals the large-batch gradient.

**Data validation** ([5.9](book/05-data-science/09-data-quality-and-labeling/README.md)): Named rules (completeness, uniqueness, range, domain, referential integrity, cross-field) run at every pipeline boundary.

**DataFrame** ([5.1](book/05-data-science/01-pandas-essentials/README.md)): Named columns of one dtype each, sharing a row index; operations between Series align on that index.

**DataLoader** ([8.5](book/08-deep-learning-core/05-pytorch-essentials/README.md)): Batches a `Dataset` and (with a seeded generator) reproducibly shuffles.

**DBSCAN** ([6.14](book/06-classical-ml/14-clustering/README.md)): Grows clusters from core points (≥ `min_samples` neighbours within ε) and labels low-density points as noise.

**DDIM** ([9.10](book/09-architectures/10-diffusion-models/README.md)): A deterministic shortcut sampler using the same network.

**De Morgan's laws** ([1.5](book/01-cs-foundations/05-discrete-math-and-logic/README.md)): Complement swaps union and intersection: the complement of A ∪ B is Ā ∩ B̄, and the complement of A ∩ B is Ā ∪ B̄.

**Decision tree** ([6.10](book/06-classical-ml/10-decision-trees/README.md)): Partitions feature space into axis-aligned boxes and predicts a constant in each.

**Declarative query** ([15.2](book/15-system-design/02-data-models-and-query-languages/README.md)): A query (SQL, Cypher) stating what, not how, so the engine can change the plan without changing the query.

**Decomposable aggregate** ([5.8](book/05-data-science/08-big-data-tools/README.md)): An aggregate computable from merged partial summaries in any order (count, sum, min, max, mean, variance); median and exact distinct counts are not.

**Deep chapter** ([0.1](book/00-start-here/01-how-to-use-this-book/README.md)): A chapter read only on the Full track.

**Deep Q-network (DQN)** ([11.5](book/11-reinforcement-learning/05-q-learning-and-dqn/README.md)): Q-learning with a network trained on y = r + γ (1 − d) max_a′ Q_θ⁻(s′, a′), with no gradient through y.

**Delayed labels** ([15.14](book/15-system-design/14-ml-system-design/README.md)): Labels arriving after a mean delay d, so the freshest W days show only 1 − (d/W)(1 − e^(−W/d)) of true positives.

**Delete-relaxation heuristic** ([4.7](book/04-roots-of-ai/07-classical-planning/README.md)): Ignoring delete lists; h_max is admissible, h_add and h_FF are more informed but inadmissible.

**Demographic parity** ([16.2](book/16-safety-ethics-law/02-fairness/README.md)): Equal selection rates across groups.

**Denormalization** ([15.2](book/15-system-design/02-data-models-and-query-languages/README.md)): Duplicating data to speed reads at the cost of writes.

**Dense layer** ([8.2](book/08-deep-learning-core/02-multilayer-perceptron/README.md)): φ(X W + b) for a whole batch: X is (N, n_in), W is (n_in, n_out), b is broadcast over rows.

**Depthwise-separable convolution** ([9.2](book/09-architectures/02-modern-cnns-and-resnets/README.md)): Splits spatial filtering from channel mixing.

**Derivative** ([2.9](book/02-math-foundations/09-derivatives/README.md)): f′(x) = lim_{h→0} [f(x + h) − f(x)]/h, the slope of the tangent line.

**Descent lemma** ([2.13](book/02-math-foundations/13-taylor-series-and-approximation/README.md)): For L-smooth f, any 0 < η < 2/L decreases f; η = 1/L guarantees a drop of ‖∇f‖²/(2L).

**Detailed balance** ([7.8](book/07-statistical-learning-theory/08-mcmc/README.md)): π(x)T(x' | x) = π(x')T(x | x'), the condition that makes π stationary.

**Determinant** ([2.3](book/02-math-foundations/03-matrices-and-linear-maps/README.md)): For 2×2, ad − bc; the signed factor by which a map scales area, zero when the map cannot be undone.

**Deterministic algorithms** ([14.1](book/14-ml-production/01-reproducibility/README.md)): PyTorch's `use_deterministic_algorithms(True)` with `cudnn.benchmark = False` and `CUBLAS_WORKSPACE_CONFIG` on GPUs.

**Deviation log** ([17.3](book/17-history-research-careers/03-reproducing-a-paper/README.md)): A record of paper setup, your setup, why they differ, and the expected effect on results.

**DevOps and MLOps** ([14.9](book/14-ml-production/09-mlops-pipelines-and-ci-cd/README.md)): Practices for shipping in small automated steps; MLOps applies them to systems whose behaviour also depends on data and a trained model.

**DFS (depth-first search)** ([1.4](book/01-cs-foundations/04-graphs-and-search/README.md)): Graph search with a stack or recursion that explores reachability, components and cycles in Θ(V + E).

**Difference-in-differences** ([3.15](book/03-probability-and-statistics/15-causal-inference/README.md)): Removes fixed group differences and common time trends, assuming parallel trends.

**Differential evolution (DE)** ([4.9](book/04-roots-of-ai/09-evolutionary-algorithms/README.md)): Builds mutants from differences of population members.

**Differential privacy (DP)** ([16.3](book/16-safety-ethics-law/03-privacy-and-federated-learning/README.md)): (ε, δ)-DP: for neighbouring datasets, every output set has probability ratio at most e^ε, up to an additive δ.

**Diffusion model** ([9.10](book/09-architectures/10-diffusion-models/README.md)): Gradually adds noise (x_t = √ᾱ_t x_0 + √(1 − ᾱ_t) ε) and learns to reverse it by regressing the added noise.

**Dijkstra's algorithm** ([1.4](book/01-cs-foundations/04-graphs-and-search/README.md)): Settles vertices in order of distance with a min-heap, O((V + E) log V); correct only for non-negative weights.

**Direct preference optimization (DPO)** ([12.15](book/12-llms/15-dpo-and-preference-optimization/README.md)): Loss −log σ(β[log π(y_w)/π_ref(y_w) − log π(y_l)/π_ref(y_l)]), derived by inserting the optimal policy into Bradley–Terry so Z(x) cancels.

**Directional derivative** ([2.10](book/02-math-foundations/10-partial-derivatives-and-gradients/README.md)): D_u f = ∇f · u for a unit vector u.

**Discriminative learning rates** ([12.4](book/12-llms/04-fine-tuning-encoders/README.md)): Smaller rates for lower layers, with gradual unfreezing (Howard and Ruder 2018).

**Disparate impact** ([16.2](book/16-safety-ethics-law/02-fairness/README.md)): A neutral rule that produces unequal outcomes between groups.

**Disparate treatment** ([16.2](book/16-safety-ethics-law/02-fairness/README.md)): Deciding differently because of group membership, including using the attribute, separate models or per-group thresholds.

**Distributional hypothesis** ([10.5](book/10-applied-domains/05-word-embeddings/README.md)): Words in similar contexts get similar meanings, so embeddings give them similar vectors.

**Document model** ([15.2](book/15-system-design/02-data-models-and-query-languages/README.md)): Nested self-contained records with locality, weak joins and schema-on-read.

**Dot product** ([2.2](book/02-math-foundations/02-vectors/README.md)): x · y = Σ xᵢyᵢ = ‖x‖‖y‖ cos θ; zero exactly for orthogonal vectors.

**Double DQN** ([11.5](book/11-reinforcement-learning/05-q-learning-and-dqn/README.md)): Picks the action with the online network and evaluates it with the target network to reduce overestimation.

**DP-SGD** ([16.3](book/16-safety-ethics-law/03-privacy-and-federated-learning/README.md)): Per-example clipping to norm C, sum, Gaussian noise σC, Poisson sampling and an RDP accountant.

**Dropout** ([8.10](book/08-deep-learning-core/10-regularization-for-deep-nets/README.md)): Zeroes activations at random; inverted dropout multiplies kept activations by 1/(1 − p) so evaluation mode is the identity.

**d-separation** ([7.4](book/07-statistical-learning-theory/04-probabilistic-graphical-models/README.md)): A graph criterion implying conditional independence in every distribution over the graph.

**DuckDB** ([5.8](book/05-data-science/08-big-data-tools/README.md)): An in-process columnar, vectorised, out-of-core SQL engine.

**Dynamic batching** ([14.6](book/14-ml-production/06-model-serving/README.md)): Closing a batch at `max_batch_size` or `max_wait`, trading a bounded wait for throughput.

**Dynamic programming** ([1.9](book/01-cs-foundations/09-dynamic-programming/README.md)): Solving each distinct subproblem once when optimal solutions are built from optimal subsolutions; cost is number of states times work per state.

**Dyna-Q** ([11.8](book/11-reinforcement-learning/08-model-based-rl/README.md)): Q-learning with n extra planning updates on simulated transitions from a learned model; n = 0 is Q-learning.

## E

**Early cutoff** ([14.9](book/14-ml-production/09-mlops-pipelines-and-ci-cd/README.md)): An unchanged output stops propagation of re-runs to downstream tasks.

**Early stopping** ([8.10](book/08-deep-learning-core/10-regularization-for-deep-nets/README.md)): Keeps the weights from the best validation epoch after `patience` epochs without improvement.

**Eckart–Young theorem** ([2.8](book/02-math-foundations/08-singular-value-decomposition/README.md)): Truncating the SVD to k terms gives the best rank-k approximation, with spectral error σₖ₊₁.

**Edit distance** ([1.9](book/01-cs-foundations/09-dynamic-programming/README.md)): The minimum number of edits turning one sequence into another, computed by DP in O(mn); on words it gives WER.

**Effective sample size (ESS)** ([7.8](book/07-statistical-learning-theory/08-mcmc/README.md)): N/τ with τ = 1 + 2Σρ_t; the Monte Carlo standard error is sd/√ESS.

**Eigenvalue and eigenvector** ([2.7](book/02-math-foundations/07-eigenvalues-and-eigenvectors/README.md)): Av = λv: eigenvectors are directions a matrix only stretches, eigenvalues are roots of det(A − λI) = 0.

**Elastic net** ([6.4](book/06-classical-ml/04-regularization/README.md)): A mix of ridge and lasso penalties that keeps groups of correlated features together.

**ELBO** ([7.5](book/07-statistical-learning-theory/05-em-and-gaussian-mixtures/README.md)): Evidence lower bound: log p(x | θ) = ELBO(q, θ) + KL(q ‖ p(z | x, θ)).

**EM algorithm** ([7.5](book/07-statistical-learning-theory/05-em-and-gaussian-mixtures/README.md)): Alternates q ← posterior (E-step) and θ ← argmax ELBO (M-step), so the log-likelihood never decreases.

**Embedding layer** ([9.6](book/09-architectures/06-embeddings-and-representation-learning/README.md)): A learned table W; looking up row i equals e_iᵀ W.

**Embedding (vector search)** ([13.3](book/13-llm-and-agent-engineering/03-embeddings-and-vector-search/README.md)): A map from items to vectors so similar items are close; for unit vectors, cosine, dot product and Euclidean distance rank identically.

**Empirical CDF** ([3.3](book/03-probability-and-statistics/03-random-variables/README.md)): F_n, which converges uniformly to F; sup |F_n − F| is the KS statistic, of order 1/√n.

**Empirical risk minimization (ERM)** ([6.1](book/06-classical-ml/01-what-is-learning/README.md)): Minimizing the training average of the loss instead of the risk; training error is then biased downward.

**Entailment** ([4.6](book/04-roots-of-ai/06-logic-and-knowledge-representation/README.md)): KB ⊨ α means α holds in every model of KB; equivalently KB ∧ ¬α is unsatisfiable.

**Entropy** ([3.14](book/03-probability-and-statistics/14-information-theory/README.md)): H(p) = −Σ p log p, the average surprisal and the minimum average code length; uniform maximizes it at log K.

**Entry point** ([14.11](book/14-ml-production/11-command-line-tools-and-packaging/README.md)): A string "package.module:function" in pyproject.toml; installing the package generates a command that calls it.

**Epsilon-greedy** ([11.1](book/11-reinforcement-learning/01-bandits/README.md)): Exploring at random with probability ε; constant ε has linear regret.

**Equalized odds** ([16.2](book/16-safety-ethics-law/02-fairness/README.md)): Equal TPR and FPR across groups.

**Estimator convention** ([0.5](book/00-start-here/05-python-functions-classes-modules/README.md)): The scikit-learn class convention: `fit` learns and returns `self`, `predict` uses what was learned, and learned attributes end in `_`.

**EU AI Act** ([16.6](book/16-safety-ethics-law/06-ai-regulation/README.md)): Regulation (EU) 2024/1689, sorting systems by use into prohibited, high-risk, transparency-only and minimal-risk with a track for general-purpose models; in force 1 August 2024, applying in stages from February 2025.

**Evaluation store** ([14.2](book/14-ml-production/02-data-and-model-versioning/README.md)): Scores every model version on the same labelled datasets, keeps each metric's history and refuses to compare versions whose feature schema the dataset cannot supply.

**Evaluator-optimizer** ([15.16](book/15-system-design/16-ai-agent-design-patterns/README.md)): Iterates a generator and an evaluator to a criterion with a round limit.

**Event sourcing** ([15.12](book/15-system-design/12-architecture-styles/README.md)): Storing events and deriving state; projections (CQRS read models) are disposable and lag behind.

**Event time vs processing time** ([15.10](book/15-system-design/10-stream-processing/README.md)): When something happened versus when you saw it; use event time for reproducible results.

**Evolution strategy (ES)** ([4.9](book/04-roots-of-ai/09-evolutionary-algorithms/README.md)): Gaussian mutation with an adapted step size (the 1/5 success rule or self-adaptation).

**Exact match / token F1** ([12.19](book/12-llms/19-evaluating-llms/README.md)): Strict and partial-credit string-match metrics; both need normalisation and miss paraphrases.

**Exactly-once semantics** ([15.10](book/15-system-design/10-stream-processing/README.md)): Idempotent effects or atomic state plus offsets, not magic delivery.

**Expectation** ([3.4](book/03-probability-and-statistics/04-expectation-variance-covariance/README.md)): E[X] = Σ x p(x) (or ∫ x f(x) dx); linear for any variables, dependent or not.

**Experience replay** ([11.5](book/11-reinforcement-learning/05-q-learning-and-dqn/README.md)): Sampling from stored transitions to break correlation between consecutive samples.

**Experiment tracking** ([14.3](book/14-ml-production/03-experiment-tracking/README.md)): Recording runs so results can be grouped by parameters and compared over seeds.

**Expert capacity** ([12.9](book/12-llms/09-mixture-of-experts/README.md)): ceil(cf · k · N / E) tokens per expert; overflow tokens skip the expert and travel on the residual.

**Expert system** ([4.8](book/04-roots-of-ai/08-expert-systems-and-fuzzy-logic/README.md)): Separates a rule base from an inference engine and can explain conclusions by listing the rules used.

**Explained variance** ([6.15](book/06-classical-ml/15-pca/README.md)): The variance λⱼ = sⱼ²/(n − 1) along component j; the reconstruction error equals the discarded variance.

**Explaining away** ([7.4](book/07-statistical-learning-theory/04-probabilistic-graphical-models/README.md)): Observing a collider (or a descendant) makes its parents dependent.

**Exponential backoff** ([13.7](book/13-llm-and-agent-engineering/07-the-agent-loop/README.md)): Retrying transient errors with growing delays; permanent errors go to the model at once.

**Exponential distribution** ([3.5](book/03-probability-and-statistics/05-common-distributions/README.md)): Gaps between events, mean 1/λ, memoryless.

**Exponential smoothing** ([6.19](book/06-classical-ml/19-time-series-forecasting/README.md)): Simple exponential smoothing equals ARIMA(0,1,1); Holt-Winters adds trend and seasonal states.

## F

**F1 score** ([6.6](book/06-classical-ml/06-evaluation-metrics/README.md)): The harmonic mean of precision and recall.

**Fairness impossibility result** ([16.2](book/16-safety-ethics-law/02-fairness/README.md)): With different base rates p, FPR = p/(1 − p) · (1 − PPV)/PPV · TPR, so equal PPV and TPR force unequal FPR (Chouldechova 2017; Kleinberg et al. 2017 for scores).

**Faithfulness** ([13.4](book/13-llm-and-agent-engineering/04-retrieval-augmented-generation/README.md)): Whether an answer is supported by its cited sources; not the same as correctness.

**Fan-out on write vs on read** ([15.1](book/15-system-design/01-reliability-scalability-maintainability/README.md)): A trade of read cost against write cost whose right choice depends on the distribution of load, not its average.

**Fast Fourier transform (FFT)** ([10.6](book/10-applied-domains/06-speech-and-audio/README.md)): Computes the DFT in O(n log n) rather than O(n²).

**Fault vs failure** ([15.1](book/15-system-design/01-reliability-scalability-maintainability/README.md)): A fault is one component misbehaving; a failure is the whole system stopping.

**Feature cross** ([15.15](book/15-system-design/15-ml-design-patterns/README.md)): Gives each combination of feature values its own weight, at multiplicative cost.

**Feature hashing** ([5.5](book/05-data-science/05-feature-engineering/README.md)): Maps an unbounded vocabulary into a fixed number of features.

**Feature store** ([15.15](book/15-system-design/15-ml-design-patterns/README.md)): A store that joins features to labels by point in time.

**Federated averaging** ([16.3](book/16-safety-ethics-law/03-privacy-and-federated-learning/README.md)): Replaces data sharing with weight sharing; suffers under non-IID data and needs secure aggregation and DP to be private.

**FGSM** ([16.1](book/16-safety-ethics-law/01-robustness-and-adversarial-examples/README.md)): Fast gradient sign method: x + ε·sign(∇ₓL), the exact maximiser of the linearised loss over the ℓ∞ ball.

**FID** ([9.8](book/09-architectures/08-gans/README.md)): Fréchet inception distance, the standard sample-quality metric for images.

**Fine-tuning** ([10.1](book/10-applied-domains/01-image-classification-and-transfer/README.md)): Training everything, with a smaller learning rate for the backbone.

**Finite difference** ([2.9](book/02-math-foundations/09-derivatives/README.md)): A numerical derivative; forward differences have error O(h), central differences O(h²), and rounding adds about ε|f|/h.

**FlashAttention** ([12.10](book/12-llms/10-long-context/README.md)): Computes exact attention without storing heads·n² scores.

**Flow matching** ([9.11](book/09-architectures/11-flow-matching/README.md)): Learns a velocity field v(x, t) whose ODE carries N(0, I) at t = 0 to the data at t = 1.

**Forward algorithm** ([7.6](book/07-statistical-learning-theory/06-hidden-markov-models/README.md)): α_t(j) = B_j(x_t) Σᵢ α_{t−1}(i) Aᵢⱼ gives p(x) in O(TK²).

**Four-fifths rule** ([16.2](book/16-safety-ethics-law/02-fairness/README.md)): A rule of thumb: a group selection rate below 80% of the highest group's rate is generally treated as evidence of adverse impact in hiring.

**Freedman–Diaconis rule** ([5.4](book/05-data-science/04-visualization/README.md)): A rule for choosing histogram bin widths.

**Function (math)** ([2.1](book/02-math-foundations/01-functions-and-algebra/README.md)): A map f: A → B giving one output in B for each input in A.

**Fundamental theorem of statistical learning** ([7.2](book/07-statistical-learning-theory/02-vc-dimension-and-generalization/README.md)): Finite VC dimension ⇔ PAC learnable ⇔ uniform convergence; agnostic sample complexity Θ((d + ln(1/δ))/ε²).

**Funnel (recommender)** ([15.14](book/15-system-design/14-ml-system-design/README.md)): Cheap retrieval for recall followed by an expensive ranker for precision.

**Fuzzy set** ([4.8](book/04-roots-of-ai/08-expert-systems-and-fuzzy-logic/README.md)): Assigns each value a degree of membership; AND, OR and NOT are min, max and 1 − μ.

## G

**Gaussian elimination** ([2.4](book/02-math-foundations/04-linear-systems-and-inverses/README.md)): Row operations that reach an upper-triangular system solved by back substitution.

**Gaussian mixture model (GMM)** ([7.5](book/07-statistical-learning-theory/05-em-and-gaussian-mixtures/README.md)): p(x) = Σₖ πₖ N(x | μₖ, Σₖ), equivalently a latent class z ~ Cat(π) followed by x | z ~ N(μ_z, Σ_z).

**Gaussian process (GP)** ([7.7](book/07-statistical-learning-theory/07-gaussian-processes/README.md)): f ~ GP(m, k): every finite set of function values is jointly Gaussian with covariance k(xᵢ, xⱼ).

**GCN layer** ([9.12](book/09-architectures/12-graph-neural-networks/README.md)): H' = σ(Â H W + b) with Â = D̃^(-1/2)(A + I)D̃^(-1/2).

**GDPR** ([16.6](book/16-safety-ethics-law/06-ai-regulation/README.md)): The EU data-protection regulation that applies whenever training data is personal data; pseudonymised data is still personal data.

**GELU** ([8.7](book/08-deep-learning-core/07-activations-and-initialization/README.md)): z Φ(z), where Φ is the standard normal CDF.

**Generalized advantage estimation (GAE)** ([11.7](book/11-reinforcement-learning/07-actor-critic-and-ppo/README.md)): Σ_l (γλ)^l δ_{t+l}; λ = 0 is the TD error, λ = 1 is G_t − V(S_t).

**Generative adversarial network (GAN)** ([9.8](book/09-architectures/08-gans/README.md)): A generator trained against a discriminator: max over D, min over G of E log D(x) + E log(1 − D(G(z))).

**Generator** ([0.5](book/00-start-here/05-python-functions-classes-modules/README.md)): A function that `yield`s values lazily, one at a time.

**Genetic algorithm (GA)** ([4.9](book/04-roots-of-ai/09-evolutionary-algorithms/README.md)): Evolutionary optimizer with selection, crossover, mutation and elitism.

**Gibbs sampling** ([7.8](book/07-statistical-learning-theory/08-mcmc/README.md)): Draws each coordinate from its full conditional; MH with acceptance 1.

**GIL (global interpreter lock)** ([1.6](book/01-cs-foundations/06-how-computers-work/README.md)): In standard CPython, lets one thread run Python bytecode at a time: use threads for I/O-bound work and processes for CPU-bound pure Python.

**Gini impurity** ([6.10](book/06-classical-ml/10-decision-trees/README.md)): 1 − Σp_k².

**Global average pooling** ([9.2](book/09-architectures/02-modern-cnns-and-resnets/README.md)): Replaces huge dense heads; ResNet-18 has 11.7 M parameters against VGG-16's roughly 138 M.

**Glorot (Xavier) initialization** ([8.7](book/08-deep-learning-core/07-activations-and-initialization/README.md)): s² = 2/(n_in + n_out).

**GloVe** ([10.5](book/10-applied-domains/05-word-embeddings/README.md)): Fits w_i · w̃_j + b_i + b̃_j to log X_ij by weighted least squares.

**Golden set** ([13.13](book/13-llm-and-agent-engineering/13-evaluating-agents/README.md)): A tagged set of examples with known good answers used by an eval.

**Goodhart's law** ([16.5](book/16-safety-ethics-law/05-alignment/README.md)): A proxy that is a good measure becomes a worse one when optimised hard.

**GP marginal likelihood** ([7.7](book/07-statistical-learning-theory/07-gaussian-processes/README.md)): log p(y | X, θ) = −½yᵀK_y⁻¹y − ½ log det K_y − (n/2) log 2π, trading fit against complexity.

**GPT** ([12.7](book/12-llms/07-gpt-from-scratch/README.md)): Token + position embeddings, n_layers pre-norm blocks, a final LN and a tied linear head, trained on next-token cross-entropy.

**Gradient** ([2.10](book/02-math-foundations/10-partial-derivatives-and-gradients/README.md)): ∇f, the vector of all partials, with the same shape as the input; it points in the direction of steepest ascent with rate ‖∇f‖.

**Gradient boosting** ([6.12](book/06-classical-ml/12-gradient-boosting/README.md)): Builds F_M = F₀ + ν·Σ hₘ, each tree fit to pseudo-residuals rᵢ = −∂L/∂F: gradient descent in function space.

**Gradient check** ([8.3](book/08-deep-learning-core/03-backpropagation-by-hand/README.md)): Comparing a backward pass with central differences in float64; relative error around 10⁻⁸ or smaller passes.

**Gradient clipping** ([8.11](book/08-deep-learning-core/11-training-recipes-and-debugging/README.md)): Rescales g by min(1, c/(‖g‖ + ε)).

**Gradient descent** ([2.15](book/02-math-foundations/15-gradient-descent/README.md)): x ← x − η∇f(x); converges iff 0 < η < 2/L.

**Graph model** ([15.2](book/15-system-design/02-data-models-and-query-languages/README.md)): Vertices and edges for data where anything relates to anything and path lengths vary.

**Graph neural network (GNN)** ([9.12](book/09-architectures/12-graph-neural-networks/README.md)): Each node aggregates its neighbours' features with an order-independent function, then updates; permutation equivariant.

**Grid approximation** ([3.13](book/03-probability-and-statistics/13-bayesian-inference/README.md)): Evaluating the posterior on a grid; works for priors with one or two parameters.

**Grid search / random search** ([6.7](book/06-classical-ml/07-cross-validation-and-tuning/README.md)): Hyperparameter tuning strategies: grid for one or two knobs, random for more.

**Grouped-query attention (GQA)** ([12.10](book/12-llms/10-long-context/README.md)): Sharing KV heads across query heads, dividing the KV cache by h / kv_heads.

**GRPO** ([11.7](book/11-reinforcement-learning/07-actor-critic-and-ppo/README.md)): Keeps the PPO clip and replaces the learned critic with a baseline computed from a group of samples for the same prompt.

**GRU** ([9.3](book/09-architectures/03-rnns-and-lstms/README.md)): A gated unit with two gates and no separate cell, h_t = (1 − z) ⊙ n + z ⊙ h_{t-1}.

**Guardrail** ([13.12](book/13-llm-and-agent-engineering/12-guardrails/README.md)): An input or output check (PII masking, tripwires, canary leaks, link allowlists) that catches accidents and naive attacks.

## H

**Handoff** ([13.10](book/13-llm-and-agent-engineering/10-multi-agent-systems/README.md)): Passing ownership of a conversation to a specialist agent.

**Hard negative** ([12.5](book/12-llms/05-training-embedding-models/README.md)): A confusable non-match that teaches fine distinctions; check for false negatives.

**Hash table** ([1.2](book/01-cs-foundations/02-data-structures/README.md)): A structure with O(1) average lookup, insert and delete that keeps its load factor bounded; a bad hash turns it into O(n).

**Hash-based split** ([14.1](book/14-ml-production/01-reproducibility/README.md)): Splitting by hashing a stable entity ID so splits survive new data and never leak test rows.

**Hash-chained audit log** ([14.10](book/14-ml-production/10-governance-and-model-lifecycle/README.md)): A log that detects edits and deletions in the middle; a stored head hash is needed to detect truncation.

**Hashed feature** ([15.15](book/15-system-design/15-ml-design-patterns/README.md)): Buckets a fixed hash of the value: no vocabulary, with collision probability 1 − (1 − 1/B)^(n−1).

**He initialization** ([8.7](book/08-deep-learning-core/07-activations-and-initialization/README.md)): s² = 2/n_in for ReLU, because ReLU keeps half of a symmetric input's second moment.

**Hessian** ([2.11](book/02-math-foundations/11-chain-rule-and-jacobians/README.md)): The symmetric matrix of second partials; its eigenvalues at a stationary point say minimum, maximum or saddle.

**Heteroscedasticity** ([3.12](book/03-probability-and-statistics/12-regression-inference/README.md)): Non-constant error variance, which breaks classical standard errors; sandwich (HC) standard errors fix them.

**Hidden Markov model (HMM)** ([7.6](book/07-statistical-learning-theory/06-hidden-markov-models/README.md)): A Markov chain of hidden states with per-state emissions: p(z, x) = π_{z₁} B_{z₁}(x₁) Π_t A_{z_{t−1}z_t} B_{z_t}(x_t).

**High-risk AI system** ([16.6](book/16-safety-ethics-law/06-ai-regulation/README.md)): A system whose providers must run risk management, data governance, documentation, logging, human oversight, accuracy and robustness measures, and a quality system.

**Hinge loss** ([6.13](book/06-classical-ml/13-support-vector-machines/README.md)): max(0, 1 − yᵢf(xᵢ)), used by the soft-margin SVM with C trading margin against violations.

**HiPPO** ([9.13](book/09-architectures/13-state-space-models/README.md)): The initialization of A in S4 that lets the state summarize the whole history.

**Histogram-based boosting** ([6.12](book/06-classical-ml/12-gradient-boosting/README.md)): Boosting that bins features for speed and handles missing values natively (HistGradientBoosting, LightGBM, XGBoost `hist`).

**Horizon effect** ([4.3](book/04-roots-of-ai/03-adversarial-search/README.md)): A flaw of depth-limited search with an evaluation function.

**Horn clause** ([4.6](book/04-roots-of-ai/06-logic-and-knowledge-representation/README.md)): A definite clause; forward and backward chaining are sound, complete for atomic queries and fast on them.

**Host, client, server (MCP)** ([13.9](book/13-llm-and-agent-engineering/09-model-context-protocol/README.md)): The host runs the LLM and owns consent; each client holds one connection to one server; servers expose tools, resources and prompts.

**Hot spot** ([15.6](book/15-system-design/06-partitioning/README.md)): A partition receiving disproportionate load; the hottest partition sets system speed.

**Huber loss** ([8.6](book/08-deep-learning-core/06-loss-functions/README.md)): A loss that caps the gradient at ±δ for robustness.

## I

**Idempotent step** ([5.7](book/05-data-science/07-file-formats-and-pipelines/README.md)): A pipeline step that produces the same result when re-run.

**im2col** ([9.1](book/09-architectures/01-convolutional-networks/README.md)): Turning convolution into one matrix multiply, trading memory for speed.

**Importance weights** ([14.8](book/14-ml-production/08-monitoring-and-drift/README.md)): Weights p_new(x) / p_train(x) that make a training sample look like the new population; estimated from group shares or a classifier density ratio.

**Imputation** ([5.2](book/05-data-science/02-data-cleaning/README.md)): Filling missing values; mean or median imputation shrinks variance by about the missing fraction.

**Independence** ([3.2](book/03-probability-and-statistics/02-conditional-probability-and-bayes/README.md)): P(A ∩ B) = P(A) P(B); conditional independence is a different property.

**InfoNCE** ([10.7](book/10-applied-domains/07-multimodal-models/README.md)): A contrastive loss that with N − 1 negatives lower-bounds mutual information by log N − L.

**Infrastructure as code** ([14.9](book/14-ml-production/09-mlops-pipelines-and-ci-cd/README.md)): Describing servers and permissions in files; a plan shows the changes, an apply makes them, and drift is the gap between the files and reality.

**Intelligent agent** ([4.1](book/04-roots-of-ai/01-agents-and-uninformed-search/README.md)): A function mapping percepts to actions, judged by a performance measure on its environment.

**Intersection over union (IoU)** ([10.2](book/10-applied-domains/02-detection-and-segmentation/README.md)): Intersection divided by union of two boxes or masks; IoU ≥ 0.5 is the classic "correct detection" bar.

**Inverse function** ([2.1](book/02-math-foundations/01-functions-and-algebra/README.md)): f⁻¹, which exists only for one-to-one functions and is found by solving y = f(x) for x.

**Inverse transform sampling** ([3.3](book/03-probability-and-statistics/03-random-variables/README.md)): If U ~ Uniform(0, 1) then F⁻¹(U) has CDF F.

**IPO / KTO / ORPO / SimPO** ([12.15](book/12-llms/15-dpo-and-preference-optimization/README.md)): Variants of preference optimization that use a finite target, change the data format or remove the reference.

**IRLS (Newton's method for logistic regression)** ([6.5](book/06-classical-ml/05-logistic-regression/README.md)): Newton steps using the Hessian XᵀSX with S = diag(p(1 − p)); converges in about ten steps on moderate problems.

**Irreducible error** ([6.1](book/06-classical-ml/01-what-is-learning/README.md)): The error of even the best possible model; for y = f(x) + ε it is Var(ε).

**Isolation forest** ([6.17](book/06-classical-ml/17-anomaly-detection/README.md)): Scores s = 2^(−E[h]/c(ψ)): anomalies are isolated by few random splits.

**Isomap** ([6.16](book/06-classical-ml/16-manifold-learning/README.md)): Classical MDS on graph shortest-path (geodesic) distances.

**Iterative deepening search (IDS)** ([4.1](book/04-roots-of-ai/01-agents-and-uninformed-search/README.md)): Gets BFS's answer with DFS's memory for a time overhead of about b/(b − 1).

**IVF index** ([13.3](book/13-llm-and-agent-engineering/03-embeddings-and-vector-search/README.md)): Clusters the vectors and scans only nprobe lists; cost ≈ nlist + nprobe·N/nlist.

## J

**Jacobian** ([2.11](book/02-math-foundations/11-chain-rule-and-jacobians/README.md)): The m × n matrix of ∂fᵢ/∂xⱼ for f: Rⁿ → Rᵐ, with f(x + h) ≈ f(x) + J h.

**Jensen–Shannon divergence** ([14.8](book/14-ml-production/08-monitoring-and-drift/README.md)): A symmetric, finite divergence of at most ln 2.

**JSON Schema** ([13.2](book/13-llm-and-agent-engineering/02-structured-output/README.md)): A precise, checkable contract describing the output the model must produce.

**JSON-RPC 2.0** ([13.9](book/13-llm-and-agent-engineering/09-model-context-protocol/README.md)): MCP's message format: requests with ids get one result or error; notifications have no id and no reply.

## K

**k-d tree** ([6.8](book/06-classical-ml/08-k-nearest-neighbors/README.md)): A tree that speeds up exact nearest-neighbour search in low dimensions.

**Kernel fusion** ([14.4](book/14-ml-production/04-gpu-programming-basics/README.md)): Combining stages into one kernel, dividing memory traffic by the number of fused stages.

**Kernel (positive definite)** ([7.3](book/07-statistical-learning-theory/03-kernels-and-rkhs/README.md)): An inner product in some feature space; equivalently every Gram matrix it produces is symmetric PSD.

**Kernel ridge regression** ([7.3](book/07-statistical-learning-theory/03-kernels-and-rkhs/README.md)): α = (K + λI)⁻¹y and f(x) = Σαᵢk(x, xᵢ).

**Kernel trick** ([6.13](book/06-classical-ml/13-support-vector-machines/README.md)): Replacing inner products by K(x, z) = φ(x)·φ(z) to train a linear classifier in a huge feature space at the cost of K.

**Keshav's three-pass method** ([17.2](book/17-history-research-careers/02-reading-papers/README.md)): Reading a paper in passes of 5 to 10 minutes, up to an hour and hours (Keshav 2007).

**k-fold cross-validation** ([6.7](book/06-classical-ml/07-cross-validation-and-tuning/README.md)): Trains on k − 1 folds and scores on the held-out one, k times, so every row is scored once by a model that never saw it.

**KKT conditions** ([2.16](book/02-math-foundations/16-convexity-and-constrained-optimization/README.md)): For gᵢ ≤ 0: stationarity, feasibility, μᵢ ≥ 0, and complementary slackness μᵢgᵢ = 0.

**KL divergence** ([3.14](book/03-probability-and-statistics/14-information-theory/README.md)): KL(p‖q) = H(p, q) − H(p) ≥ 0, zero only if p = q, asymmetric, possibly infinite.

**KL-regularized objective** ([12.14](book/12-llms/14-rlhf/README.md)): E[r] − β KL(π ‖ π_ref), maximised by π* ∝ π_ref · e^{r/β}.

**k-means** ([6.14](book/06-classical-ml/14-clustering/README.md)): Minimizes inertia Σ‖xᵢ − μ_c(i)‖² by alternating assignment and mean updates; converges to a local minimum.

**k-means++** ([6.14](book/06-classical-ml/14-clustering/README.md)): A seeding scheme for k-means, used with restarts.

**k-nearest neighbors (kNN)** ([6.8](book/06-classical-ml/08-k-nearest-neighbors/README.md)): Predicts with the majority class or mean target of the k nearest training points; `fit` only stores the data.

**Knowledge distillation** ([12.17](book/12-llms/17-distillation/README.md)): Training a student on a teacher's output distribution; loss α·T²·KL(p_T ‖ q_T) + (1 − α)·CE(labels).

**Kolmogorov–Smirnov statistic** ([14.8](book/14-ml-production/08-monitoring-and-drift/README.md)): The largest gap between two empirical CDFs.

**KS statistic** ([6.6](book/06-classical-ml/06-evaluation-metrics/README.md)): The largest gap between the cumulative score distributions of positives and negatives; a credit-scoring separation measure that ignores calibration.

**KV cache** ([12.10](book/12-llms/10-long-context/README.md)): Stored past keys and values; bytes = 2 · layers · kv_heads · head_dim · tokens · batch · bytes per element.

## L

**Label smoothing** ([8.6](book/08-deep-learning-core/06-loss-functions/README.md)): Target (1 − ε)·onehot + ε/K, capping the optimal logit gap at ln[(1 − ε + ε/K)/(ε/K)].

**Lagrange multiplier** ([2.16](book/02-math-foundations/16-convexity-and-constrained-optimization/README.md)): At a constrained optimum ∇f + Σ λⱼ∇hⱼ = 0; the multiplier is the rate at which the optimal value changes as the constraint moves.

**Lamport clock / vector clock** ([15.8](book/15-system-design/08-consistency-and-consensus/README.md)): Lamport clocks give a total order consistent with causality; vector clocks capture causality exactly and detect concurrency.

**Language model** ([12.1](book/12-llms/01-language-modeling/README.md)): A model assigning P(x₁..x_T) = Π_t P(x_t | x_<t); next-symbol prediction is exact by the chain rule.

**Laplace mechanism** ([16.3](book/16-safety-ethics-law/03-privacy-and-federated-learning/README.md)): Noise with scale Δ/ε gives ε-DP for a query with L1 sensitivity Δ.

**Laplace smoothing** ([3.9](book/03-probability-and-statistics/09-mle-and-map/README.md)): (k + 1)/(n + 2), the MAP estimate under a Beta(2, 2) prior.

**Lasso** ([6.4](book/06-classical-ml/04-regularization/README.md)): Minimizes (1/2n)‖y − Xw‖² + α‖w‖₁, producing exact zeros via soft-thresholding.

**Last write wins (LWW)** ([15.5](book/15-system-design/05-replication/README.md)): A conflict-resolution rule that silently loses data.

**Late fusion** ([10.7](book/10-applied-domains/07-multimodal-models/README.md)): Combining modalities additively; it cannot represent relations between modalities, unlike outer products, MLPs or attention.

**Latent Dirichlet allocation (LDA)** ([12.6](book/12-llms/06-topic-modeling/README.md)): A topic model in which each topic is a distribution over words and each document a mixture of topics.

**Law of large numbers** ([3.7](book/03-probability-and-statistics/07-lln-and-clt/README.md)): The sample mean converges to the expectation; weak form P(|X̄n − μ| ≥ ε) ≤ σ²/(nε²) → 0.

**Law of total probability** ([3.2](book/03-probability-and-statistics/02-conditional-probability-and-bayes/README.md)): P(E) = Σ P(E | Hᵢ) P(Hᵢ) over a partition of hypotheses.

**Layer normalization** ([8.9](book/08-deep-learning-core/09-normalization/README.md)): Normalizes each example over its features; used by Transformers.

**Learning rate (step size)** ([2.15](book/02-math-foundations/15-gradient-descent/README.md)): The η in gradient descent; the best fixed value is 2/(μ + L).

**Learning-rate range test** ([8.11](book/08-deep-learning-core/11-training-recipes-and-debugging/README.md)): Raise η geometrically, smooth the loss, and take the rate at the lowest loss divided by about 10.

**Least privilege** ([14.12](book/14-ml-production/12-containers-and-supply-chain-security/README.md)): Each identity gets only the permissions its job uses, so a leaked credential does limited harm.

**LeCun initialization** ([8.7](book/08-deep-learning-core/07-activations-and-initialization/README.md)): s² = 1/n_in.

**Lethal trifecta** ([13.12](book/13-llm-and-agent-engineering/12-guardrails/README.md)): The combination of private data, untrusted content and external communication, which capability limits must break.

**Lie factor** ([5.4](book/05-data-science/04-visualization/README.md)): Tufte's measure of how much a chart's visual effect exaggerates the data effect.

**Likelihood** ([3.9](book/03-probability-and-statistics/09-mle-and-map/README.md)): L(θ) = Π p(xᵢ | θ), a function of the parameter with the data fixed.

**Lineage** ([14.10](book/14-ml-production/10-governance-and-model-lifecycle/README.md)): The record of what produced a model and what else used its data.

**Linear probe** ([9.6](book/09-architectures/06-embeddings-and-representation-learning/README.md)): A simple linear model trained on frozen representations to judge them.

**Linear regression** ([6.2](book/06-classical-ml/02-linear-regression/README.md)): Predicts ŷ = Aw and minimizes the mean squared error (1/n)‖y − Aw‖², a convex quadratic.

**Linearizability** ([15.8](book/15-system-design/08-consistency-and-consensus/README.md)): Every operation appears to take effect at one instant between call and response in a legal single-copy order that respects real time.

**Linter** ([1.10](book/01-cs-foundations/10-software-engineering-for-ml/README.md)): Reads code without running it and reports mistakes such as undefined names and unused imports.

**Little's law** ([13.14](book/13-llm-and-agent-engineering/14-cost-and-latency/README.md)): L = λW: concurrency equals arrival rate times latency.

**LLM-as-judge** ([12.19](book/12-llms/19-evaluating-llms/README.md)): Model-based evaluation with position, verbosity and self-preference biases.

**Load parameter** ([15.1](book/15-system-design/01-reliability-scalability-maintainability/README.md)): What grows in a system (requests per second, fan-out), paired with a performance metric.

**Load-balancing loss** ([12.9](book/12-llms/09-mixture-of-experts/README.md)): L = E·Σ f_i P_i, equal to 1 for uniform routing and E for collapse.

**Load testing** ([14.6](book/14-ml-production/06-model-serving/README.md)): Sending controlled request traffic to a service to measure latency percentiles and the point where it saturates.

**loc and iloc** ([5.1](book/05-data-science/01-pandas-essentials/README.md)): `.loc` selects by label (inclusive slices), `.iloc` by position (exclusive slices).

**Local outlier factor (LOF)** ([6.17](book/06-classical-ml/17-anomaly-detection/README.md)): Compares a point's local reachability density with that of its neighbours.

**Log loss** ([3.14](book/03-probability-and-statistics/14-information-theory/README.md)): Cross-entropy against the empirical labels; minimizing it is maximum likelihood.

**Log-based message broker** ([15.10](book/15-system-design/10-stream-processing/README.md)): A partitioned append-only log with per-group offsets: ordering per key, replay, and lag instead of loss.

**Log-derivative trick** ([11.6](book/11-reinforcement-learning/06-policy-gradients/README.md)): ∇p = p ∇log p, which drops the transition model from the gradient.

**Logical model** ([14.2](book/14-ml-production/02-data-and-model-versioning/README.md)): The business problem a model solves; it has model templates (features, preprocessing, algorithm) and versions (a template trained on one dataset).

**Logistic regression** ([6.5](book/06-classical-ml/05-logistic-regression/README.md)): Models P(y = 1 | x) = σ(wᵀx + b); the log-odds are linear in x and the decision boundary is a hyperplane.

**Logit** ([2.1](book/02-math-foundations/01-functions-and-algebra/README.md)): logit(p) = ln(p/(1 − p)), the inverse of the sigmoid, connecting probabilities and scores.

**Logit lens** ([16.4](book/16-safety-ethics-law/04-mechanistic-interpretability/README.md)): Shows when an answer becomes readable in the residual stream; does not show use.

**Log-loss** ([6.5](book/06-classical-ml/05-logistic-regression/README.md)): ℓ = log(1 + e^z) − yz for logits z; its gradient is Xᵀ(p − y) and the problem is convex.

**logsumexp** ([2.17](book/02-math-foundations/17-numerical-stability/README.md)): logsumexp(z) = m + log Σ e^(zᵢ − m) with m = max z, the stable way to compute log Σ e^z.

**LOOCV** ([6.7](book/06-classical-ml/07-cross-validation-and-tuning/README.md)): Leave-one-out CV; for least squares equals mean(((yᵢ − ŷᵢ)/(1 − hᵢ))²) from a single fit.

**LoRA** ([12.13](book/12-llms/13-lora-and-peft/README.md)): h = W₀x + (α/r) B A x with W₀ frozen, A random and B zero; trains r(d_in + d_out) parameters per layer.

**Loss masking (−100)** ([12.12](book/12-llms/12-instruction-tuning/README.md)): Masking prompt and padding labels so `cross_entropy` averages over response tokens only.

**Loss scaling** ([14.4](book/14-ml-production/04-gpu-programming-basics/README.md)): Scaling the loss so small float16 gradients do not underflow.

**LSM tree** ([15.3](book/15-system-design/03-storage-engines/README.md)): A memtable plus write-ahead log, flushed to SSTables and merged by compaction, with Bloom filters to skip tables.

**LSTM** ([9.3](book/09-architectures/03-rnns-and-lstms/README.md)): c_t = f ⊙ c_{t-1} + i ⊙ g, h_t = o ⊙ tanh(c_t); a forget gate near 1 preserves memory and gradient.

**LU decomposition** ([2.4](book/02-math-foundations/04-linear-systems-and-inverses/README.md)): PA = LU, computed in about (2/3)n³ operations; each extra right-hand side costs about 2n².

## M

**Machine epsilon** ([1.7](book/01-cs-foundations/07-floating-point/README.md)): The gap after 1.0, 2^−F for F fraction bits: about 2.2 × 10⁻¹⁶ (float64) and 1.2 × 10⁻⁷ (float32); each operation has relative error at most ε/2.

**Mahalanobis distance** ([3.6](book/03-probability-and-statistics/06-multivariate-gaussian/README.md)): Δ² = (x − μ)ᵀΣ⁻¹(x − μ); Δ² ~ χ²_d under a Gaussian.

**Makefile and task runner** ([1.10](book/01-cs-foundations/10-software-engineering-for-ml/README.md)): A file of named targets with dependencies and recipes; running one target first runs its dependencies, once each.

**Mamba** ([9.13](book/09-architectures/13-state-space-models/README.md)): An SSM with input-dependent Δ, B, C (selection) computed by a parallel scan.

**Mamdani inference** ([4.8](book/04-roots-of-ai/08-expert-systems-and-fuzzy-logic/README.md)): Fuzzify, take the minimum over each rule's conditions, clip consequents and take the maximum, then defuzzify by centroid.

**Manifest** ([14.2](book/14-ml-production/02-data-and-model-versioning/README.md)): A directory's canonical path-to-digest listing whose hash is the directory's version.

**Manifold learning** ([6.16](book/06-classical-ml/16-manifold-learning/README.md)): Assumes data lie near a low-dimensional curved surface and preserves neighbourhoods rather than straight-line distances.

**MapReduce** ([15.9](book/15-system-design/09-batch-processing/README.md)): Map emits pairs, the shuffle partitions by key hash and sorts, reduce sees each key with all its values.

**Markov chain Monte Carlo (MCMC)** ([7.8](book/07-statistical-learning-theory/08-mcmc/README.md)): A Markov chain whose stationary distribution is the target; ergodic averages estimate posterior expectations without the normalizing constant.

**Markov decision process (MDP)** ([11.2](book/11-reinforcement-learning/02-markov-decision-processes/README.md)): A tuple (S, A, p, r, γ) in which the next state and reward depend only on the current state and action.

**Markov random field (MRF)** ([7.4](book/07-statistical-learning-theory/04-probabilistic-graphical-models/README.md)): An undirected model with clique potentials and a partition function Z.

**Markov's inequality** ([3.7](book/03-probability-and-statistics/07-lln-and-clt/README.md)): P(X ≥ a) ≤ E[X]/a for nonnegative X.

**MASE** ([6.19](book/06-classical-ml/19-time-series-forecasting/README.md)): Mean absolute scaled error, recommended over MAPE, which fails near zero.

**Masked language modeling (MLM)** ([12.3](book/12-llms/03-encoder-models-bert/README.md)): Pick 15% of tokens; replace 80% with [MASK], 10% with a random token, keep 10%; predict the originals.

**Master theorem** ([1.3](book/01-cs-foundations/03-recursion-and-sorting/README.md)): Solves T(n) = a·T(n/b) + Θ(n^d) for divide-and-conquer algorithms.

**Mathematical induction** ([1.5](book/01-cs-foundations/05-discrete-math-and-logic/README.md)): Proves S(n) for all n from a base case and a step S(k) ⇒ S(k+1).

**Matrix** ([2.3](book/02-math-foundations/03-matrices-and-linear-maps/README.md)): An m×n array that is a linear map ℝⁿ → ℝᵐ; its j-th column is the image of the j-th basis vector.

**Matrix factorization** ([6.18](book/06-classical-ml/18-recommender-systems/README.md)): Learns a vector per user and item by minimizing squared error on observed cells plus L2 regularization (SGD or ALS).

**Matrix inverse** ([2.4](book/02-math-foundations/04-linear-systems-and-inverses/README.md)): A⁻¹ exists exactly when det A ≠ 0; solve systems with `np.linalg.solve` rather than forming it.

**Matrix multiplication** ([2.3](book/02-math-foundations/03-matrices-and-linear-maps/README.md)): (AB)ᵢⱼ = Σₖ aᵢₖbₖⱼ, the matrix of "B, then A"; associative but not commutative, cost m·k·n.

**Maximum a posteriori (MAP)** ([3.9](book/03-probability-and-statistics/09-mle-and-map/README.md)): Maximizes log-likelihood + log-prior; ridge is MAP with a Gaussian prior and the lasso with a Laplace prior.

**Maximum likelihood estimation (MLE)** ([3.9](book/03-probability-and-statistics/09-mle-and-map/README.md)): Choosing θ to maximize the (log-)likelihood; least squares is Gaussian MLE.

**MCAR / MAR / MNAR** ([5.2](book/05-data-science/02-data-cleaning/README.md)): Missingness unrelated to data (MCAR), explained by observed columns (MAR), or depending on the missing value itself (MNAR).

**McNemar's test** ([13.1](book/13-llm-and-agent-engineering/01-prompting/README.md)): Compares two prompts on the same items using only the items where they disagree.

**Mean absolute error (MAE)** ([8.6](book/08-deep-learning-core/06-loss-functions/README.md)): The negative log-likelihood of a Laplace target; predicts the conditional median.

**Mean squared error (MSE)** ([8.6](book/08-deep-learning-core/06-loss-functions/README.md)): The negative log-likelihood of a Gaussian target; an MSE-trained model predicts the conditional mean.

**Mean-field CAVI** ([7.9](book/07-statistical-learning-theory/09-variational-inference/README.md)): Updates each factor by q_j ∝ exp(E_{-j}[log p(x, z)]); the ELBO never decreases.

**Mel spectrogram** ([10.6](book/10-applied-domains/06-speech-and-audio/README.md)): A mel filterbank followed by a log; a DCT truncated to about 13 coefficients gives MFCCs.

**Memoization** ([1.9](book/01-cs-foundations/09-dynamic-programming/README.md)): Top-down DP that caches results of subproblems (`functools.cache`).

**Memory score** ([13.8](book/13-llm-and-agent-engineering/08-memory-and-context-engineering/README.md)): A combination of relevance, recency (decay ** age) and importance, each scaled to [0, 1] (Park et al. 2023).

**Memory-bound decoding** ([12.18](book/12-llms/18-inference-optimization/README.md)): At batch size 1, time per token ≥ model bytes / memory bandwidth.

**Merge sort** ([1.3](book/01-cs-foundations/03-recursion-and-sorting/README.md)): A stable sort that is Θ(n log n) always.

**Metropolis–Hastings** ([7.8](book/07-statistical-learning-theory/08-mcmc/README.md)): Propose x' ~ q(· | x), accept with min(1, p̃(x')q(x | x')/(p̃(x)q(x' | x))).

**Microservice** ([15.12](book/15-system-design/12-architecture-styles/README.md)): A small program with its own data, deployed and scaled independently and called over the network.

**Min-conflicts** ([4.5](book/04-roots-of-ai/05-constraint-satisfaction/README.md)): Repairs a complete assignment; solves large n-queens problems fast but cannot prove unsatisfiability.

**Minimax** ([4.3](book/04-roots-of-ai/03-adversarial-search/README.md)): Backs up utilities from the leaves, max at MAX's turn and min at MIN's; its value is what MAX can force.

**Minkowski distance** ([6.8](book/06-classical-ml/08-k-nearest-neighbors/README.md)): Euclidean (p = 2) by default, Manhattan (p = 1).

**Min-p sampling** ([12.11](book/12-llms/11-decoding-and-sampling/README.md)): Keeps tokens within a factor of the top probability.

**Mixture of experts (MoE)** ([12.9](book/12-llms/09-mixture-of-experts/README.md)): Replaces each feed-forward layer by E experts and a router; each token goes to the top-k experts, so compute follows active parameters and memory the total.

**ML pipeline (DAG)** ([14.9](book/14-ml-production/09-mlops-pipelines-and-ci-cd/README.md)): Tasks with explicit inputs and outputs run in topological order with a cache keyed on code, parameters and input digests.

**M/M/1 queue** ([15.11](book/15-system-design/11-system-design-method/README.md)): A queue where mean response is 1/(μ − λ) and p99 is 4.6 times that, diverging as utilisation nears 1.

**Mode collapse** ([9.8](book/09-architectures/08-gans/README.md)): The generator covers only some modes of the data.

**Model card** ([14.10](book/14-ml-production/10-governance-and-model-lifecycle/README.md)): A document with required sections (Mitchell et al. 2019) stating what a model is for, validated by machine with numbers from the registry.

**Model cascade** ([13.14](book/13-llm-and-agent-engineering/14-cost-and-latency/README.md)): Routing requests to cheaper models first, trading a small quality risk for savings.

**Model Context Protocol (MCP)** ([13.9](book/13-llm-and-agent-engineering/09-model-context-protocol/README.md)): An open protocol (Anthropic, November 2024) letting any host use any tool or data server through one interface: N + M integrations instead of N × M.

**Model extraction** ([16.1](book/16-safety-ethics-law/01-robustness-and-adversarial-examples/README.md)): Training a surrogate on a model's answers to chosen queries; returning probabilities makes it cheaper than returning labels.

**Model predictive control (MPC)** ([11.8](book/11-reinforcement-learning/08-model-based-rl/README.md)): Decision-time planning with short-horizon re-planning to limit compounding model error.

**Model registry** ([14.2](book/14-ml-production/02-data-and-model-versioning/README.md)): A store of immutable model versions with artifact digest, code commit, data digest, parameters and metrics.

**Mode-seeking vs mass-covering** ([7.9](book/07-statistical-learning-theory/09-variational-inference/README.md)): KL(q ‖ p) is mode-seeking (can ignore modes), KL(p ‖ q) is mass-covering; VI minimizes the first.

**Modified z-score** ([6.17](book/06-classical-ml/17-anomaly-detection/README.md)): A z-score using the median and MAD, which does not mask itself with the outliers.

**Modular monolith** ([15.12](book/15-system-design/12-architecture-styles/README.md)): A single deployable with internal module boundaries; a sound default before splitting into services.

**Momentum (heavy ball)** ([2.15](book/02-math-foundations/15-gradient-descent/README.md)): v ← βv − η∇f, x ← x + v, damping zig-zags.

**Monotonic constraint** ([6.12](book/06-classical-ml/12-gradient-boosting/README.md)): A rule that the prediction must not fall (or rise) as a feature increases, such as more debt never lowering risk; monotonic_cst in histogram boosting.

**Monte Carlo integration** ([2.14](book/02-math-foundations/14-integrals/README.md)): ∫_Ω f ≈ V × mean of f at N uniform points, with standard error V σ_f/√N in any dimension.

**Monte Carlo prediction** ([11.4](book/11-reinforcement-learning/04-monte-carlo-and-td/README.md)): Moves V(S_t) toward the observed return G_t: unbiased, high variance, needs complete episodes.

**Monte Carlo tree search (MCTS)** ([4.4](book/04-roots-of-ai/04-monte-carlo-tree-search/README.md)): Repeats selection, expansion, simulation and backpropagation; play the most-visited root move.

**MRV heuristic** ([4.5](book/04-roots-of-ai/05-constraint-satisfaction/README.md)): Minimum remaining values: choose the most constrained variable first (fail-first).

**Multi-armed bandit** ([11.1](book/11-reinforcement-learning/01-bandits/README.md)): Repeatedly choosing one of k actions with unknown mean rewards; the challenge is exploration versus exploitation.

**Multi-head attention** ([9.4](book/09-architectures/04-attention/README.md)): Runs h attentions of width E/h in parallel and mixes them with W_o.

**Multilayer perceptron (MLP)** ([8.2](book/08-deep-learning-core/02-multilayer-perceptron/README.md)): A chain of dense layers with non-linearities; the output activation is identity, sigmoid or softmax.

**Multiple-negatives ranking loss** ([12.5](book/12-llms/05-training-embedding-models/README.md)): Row-wise cross-entropy over the B × B cosine table divided by temperature T; equals ln B for identical embeddings.

**Multivariate Gaussian** ([3.6](book/03-probability-and-statistics/06-multivariate-gaussian/README.md)): N(x | μ, Σ) = (2π)^(−d/2) det(Σ)^(−1/2) exp(−½ Δ²).

**Mutual information** ([3.14](book/03-probability-and-statistics/14-information-theory/README.md)): I(X; Y) = H(X) − H(X | Y) = KL(p(x, y)‖p(x)p(y)); measures any dependence.

## N

**Naive Bayes** ([6.9](book/06-classical-ml/09-naive-bayes/README.md)): Classifies with argmax_c [log P(c) + Σⱼ log P(xⱼ | c)] under the assumption that features are independent given the class.

**NDCG@k** ([6.18](book/06-classical-ml/18-recommender-systems/README.md)): A ranking metric that rewards putting hits first, normalized to [0, 1].

**Nested cross-validation** ([6.7](book/06-classical-ml/07-cross-validation-and-tuning/README.md)): Tuning inside an outer CV loop so the reported score is not the best CV score.

**Nesterov momentum** ([8.8](book/08-deep-learning-core/08-optimizers/README.md)): Momentum using g + μ b in the step.

**Newton's method** ([2.13](book/02-math-foundations/13-taylor-series-and-approximation/README.md)): Minimizes the quadratic model with step h = −H⁻¹∇f; exact in one step on a quadratic.

**n-gram** ([10.4](book/10-applied-domains/04-classical-nlp/README.md)): A sequence of n consecutive tokens, restoring local order at the cost of a larger, sparser vocabulary.

**n-gram model** ([12.1](book/12-llms/01-language-modeling/README.md)): Estimates P(c | h) by counting, with add-k smoothing (count + k)/(count(h) + kV).

**nn.Module** ([8.5](book/08-deep-learning-core/05-pytorch-essentials/README.md)): PyTorch's base class that registers parameters assigned as attributes.

**Non-maximum suppression (NMS)** ([10.2](book/10-applied-domains/02-detection-and-segmentation/README.md)): Keeps the top-scoring box and drops others overlapping it above a threshold; run per class.

**Non-saturating generator loss** ([9.8](book/09-architectures/08-gans/README.md)): −log D(G(z)), avoiding the vanishing gradient of the minimax loss.

**Norm** ([2.6](book/02-math-foundations/06-norms-inner-products-projections/README.md)): A measure of length that is positive, scales, and satisfies the triangle inequality; ‖·‖₁, ‖·‖₂, ‖·‖∞ have diamond, round and square unit balls.

**Normal distribution** ([3.5](book/03-probability-and-statistics/05-common-distributions/README.md)): Fixed by μ and σ²; z = (x − μ)/σ; 68.3/95.4/99.7% within 1/2/3 σ and 95% within ±1.96σ.

**Normal equations** ([6.2](book/06-classical-ml/02-linear-regression/README.md)): AᵀAw = Aᵀy, from setting the gradient to zero; the residual is orthogonal to the columns of A.

**Normalizing flow** ([9.9](book/09-architectures/09-normalizing-flows/README.md)): An invertible map with log p_X(x) = log p_Z(f(x)) + log |det J_f(x)|, giving exact density.

**NULL** ([1.8](book/01-cs-foundations/08-sql-and-databases/README.md)): SQL's unknown value: comparisons with it are unknown, WHERE keeps only true, and NOT IN with a NULL returns nothing.

**Null space** ([2.5](book/02-math-foundations/05-vector-spaces-basis-rank/README.md)): The set of x with Ax = 0; nonzero means the data cannot pin down a unique solution.

## O

**Offline RL** ([11.9](book/11-reinforcement-learning/09-offline-rl/README.md)): Learning a policy from a fixed log with no new interaction; problems are distribution shift and extrapolation error.

**One-class SVM** ([6.17](book/06-classical-ml/17-anomaly-detection/README.md)): Learns a kernel boundary around normal data; ν bounds the training outlier fraction from above.

**ONNX** ([14.7](book/14-ml-production/07-edge-deployment/README.md)): A standard format for a graph of operators plus weights.

**Orchestrator-workers** ([13.10](book/13-llm-and-agent-engineering/10-multi-agent-systems/README.md)): A multi-agent pattern splitting a broad task across workers with isolated contexts.

**Outbox pattern** ([15.12](book/15-system-design/12-architecture-styles/README.md)): Publishing events atomically with local state.

**Out-of-bag (OOB) estimate** ([6.11](book/06-classical-ml/11-random-forests/README.md)): Each row is out of bag for about 36.8% of the trees; predicting it with those trees gives a nearly unbiased test-error estimate.

**Outcome window** ([15.14](book/15-system-design/14-ml-system-design/README.md)): The fixed period in which the bad event must happen for a loan to be labelled bad; short windows give early labels and miss late defaulters.

**Overfit-one-batch test** ([8.11](book/08-deep-learning-core/11-training-recipes-and-debugging/README.md)): A debugging step: a network with enough capacity must drive one batch to about 0 loss.

**Overfitting** ([6.1](book/06-classical-ml/01-what-is-learning/README.md)): A model flexible enough to fit noise, so training error drops while true risk rises.

**Over-smoothing** ([9.12](book/09-architectures/12-graph-neural-networks/README.md)): Repeated application of Â drives features to a single direction.

## P

**PAC learning** ([7.1](book/07-statistical-learning-theory/01-pac-learning/README.md)): Probably approximately correct: with probability at least 1 − δ over the sample, the learned h has error at most ε (realizable) or at most min_H L_D + ε (agnostic), for every distribution.

**Paired bootstrap** ([13.13](book/13-llm-and-agent-engineering/13-evaluating-agents/README.md)): A bootstrap of per-example score differences used to compare versions.

**Parallel scan** ([9.13](book/09-architectures/13-state-space-models/README.md)): Evaluates h_t = a_t h_{t-1} + b_t in parallel because the recurrence composes associatively.

**Parameter count of a GPT** ([12.7](book/12-llms/07-gpt-from-scratch/README.md)): About n_layers · 12d² + V·d; GPT-2 small has 124.4 million.

**Parameter-efficient fine-tuning (PEFT)** ([12.13](book/12-llms/13-lora-and-peft/README.md)): Methods that train a small number of added parameters instead of all weights.

**Parquet** ([5.7](book/05-data-science/07-file-formats-and-pipelines/README.md)): A columnar file format with typed columns, compression and per-row-group statistics in its footer.

**Partial dependence / ICE** ([6.20](book/06-classical-ml/20-interpretability/README.md)): Partial dependence averages individual conditional expectation (ICE) curves; the average can hide opposing effects.

**Partial derivative** ([2.10](book/02-math-foundations/10-partial-derivatives-and-gradients/README.md)): An ordinary derivative with every other variable frozen.

**Partial pivoting** ([2.4](book/02-math-foundations/04-linear-systems-and-inverses/README.md)): Picking the largest |entry| in the column as pivot, keeping every multiplier at most 1 in size.

**pass@k** ([12.19](book/12-llms/19-evaluating-llms/README.md)): Unbiased estimate 1 − C(n − c, k)/C(n, k) from n ≥ k samples with c correct.

**pass^k** ([13.13](book/13-llm-and-agent-engineering/13-evaluating-agents/README.md)): An agent reliability metric: success on all of k attempts.

**PDF (probability density function)** ([3.3](book/03-probability-and-statistics/03-random-variables/README.md)): The density whose areas are probabilities; it can exceed 1.

**Pearson correlation** ([5.3](book/05-data-science/03-exploratory-data-analysis/README.md)): Measures linear fit.

**Peeking** ([5.6](book/05-data-science/06-experiments-and-ab-testing/README.md)): Stopping at the first p < 0.05, which inflates false positives several-fold.

**Perceptron** ([8.1](book/08-deep-learning-core/01-perceptron/README.md)): A threshold unit step(w · x + b) trained by w ← w + η (y − ŷ) x only on mistakes; at most (R/γ)² mistakes on margin-γ separable data (Novikoff).

**Permutation importance** ([6.20](book/06-classical-ml/20-interpretability/README.md)): The increase in held-out loss when a column is shuffled; model-agnostic and noisy.

**Permutation test** ([3.11](book/03-probability-and-statistics/11-hypothesis-testing/README.md)): Shuffle labels; p = (b + 1)/(B + 1).

**Perplexity** ([3.14](book/03-probability-and-statistics/14-information-theory/README.md)): exp(cross-entropy).

**Perplexity (language model)** ([12.1](book/12-llms/01-language-modeling/README.md)): e^H where H = −(1/T) Σ ln P(x_t | x_<t) on held-out text; a uniform model has PPL = V.

**Perplexity (t-SNE)** ([6.16](book/06-classical-ml/16-manifold-learning/README.md)): The setting that determines each point's Gaussian σᵢ in t-SNE.

**PGD** ([16.1](book/16-safety-ethics-law/01-robustness-and-adversarial-examples/README.md)): Projected gradient descent attack: repeated small signed steps with a random start and clipping to the ε-ball and pixel range.

**Pipeline** ([6.21](book/06-classical-ml/21-capstone-tabular-project/README.md)): A scikit-learn object holding every data-dependent step so it is fitted on training folds only.

**Pipeline parallelism** ([14.5](book/14-ml-production/05-distributed-training/README.md)): Splits layers into p stages with m micro-batches, idling a fraction (p−1)/(m+p−1) (the bubble).

**Placement check** ([0.1](book/00-start-here/01-how-to-use-this-book/README.md)): A per-part quiz; a score of about 80% or more means skim the gaps and go to the checkpoint.

**Planning graph** ([4.7](book/04-roots-of-ai/07-classical-planning/README.md)): Layers of facts and actions with mutex pairs; the first layer with all goals non-mutex is a lower bound on plan length.

**Point-in-time join** ([15.10](book/15-system-design/10-stream-processing/README.md)): A join as of event time over a versioned table, which is deterministic.

**Poisson distribution** ([3.5](book/03-probability-and-statistics/05-common-distributions/README.md)): Count of rare events with mean = variance = λ; the limit of Binomial(n, λ/n).

**Policy evaluation** ([11.3](book/11-reinforcement-learning/03-dynamic-programming-for-rl/README.md)): Repeatedly applying T_π v = r_π + γ P_π v, a γ-contraction.

**Policy gradient** ([11.6](book/11-reinforcement-learning/06-policy-gradients/README.md)): Changing policy parameters directly to increase J(θ) = E[return].

**Policy improvement theorem** ([11.3](book/11-reinforcement-learning/03-dynamic-programming-for-rl/README.md)): Acting greedily with respect to v_π gives a policy at least as good everywhere.

**Policy iteration / value iteration** ([11.3](book/11-reinforcement-learning/03-dynamic-programming-for-rl/README.md)): Policy iteration alternates full evaluation and greedy improvement; value iteration applies v ← max_a [r + γ P v].

**Population stability index (PSI)** ([14.8](book/14-ml-production/08-monitoring-and-drift/README.md)): Σ (a − e) ln(a/e) = KL(a‖e) + KL(e‖a) on bins from the reference's quantiles; conventions 0.1 and 0.25.

**Position interpolation** ([12.10](book/12-llms/10-long-context/README.md)): Dividing positions by L′/L to keep a RoPE model within trained angles.

**Positional encoding** ([9.5](book/09-architectures/05-transformer-from-scratch/README.md)): The only way order enters; sinusoidal ones make PE[p + k] a rotation of PE[p].

**Positive semidefinite (PSD)** ([2.7](book/02-math-foundations/07-eigenvalues-and-eigenvectors/README.md)): A symmetric matrix with all eigenvalues λᵢ ≥ 0.

**Posterior** ([3.13](book/03-probability-and-statistics/13-bayesian-inference/README.md)): Posterior ∝ likelihood × prior, normalized at the end.

**Posterior collapse** ([9.7](book/09-architectures/07-autoencoders-and-vaes/README.md)): Too much KL weight makes the posterior ignore the input.

**Post-training quantization (PTQ)** ([14.7](book/14-ml-production/07-edge-deployment/README.md)): Quantizing a trained model; near-free at 8 bits and degrades below 4.

**Power iteration** ([2.7](book/02-math-foundations/07-eigenvalues-and-eigenvectors/README.md)): x ← Ax/‖Ax‖, converging to the dominant eigenvector with error shrinking by |λ₂/λ₁| per step.

**PPMI** ([10.5](book/10-applied-domains/05-word-embeddings/README.md)): Positive pointwise mutual information; PPMI + SVD is the direct linear-algebra embedding.

**PPO** ([11.7](book/11-reinforcement-learning/07-actor-critic-and-ppo/README.md)): Maximizes min(r Â, clip(r, 1 − ε, 1 + ε) Â) with r = π_new/π_old, reusing a batch; the clip does not bound the KL.

**Precision** ([6.6](book/06-classical-ml/06-evaluation-metrics/README.md)): TP/(TP+FP).

**Predicate pushdown** ([5.7](book/05-data-science/07-file-formats-and-pipelines/README.md)): Using min/max statistics to skip row groups that cannot match a filter.

**Prediction churn** ([14.9](book/14-ml-production/09-mlops-pipelines-and-ci-cd/README.md)): The share of predictions that change between two models, for example two retrains; equal accuracy can hide a lot of churn.

**Prediction interval** ([3.12](book/03-probability-and-statistics/12-regression-inference/README.md)): An interval for one new y; it adds σ² to the mean's variance and never shrinks below the noise.

**Predictive parity** ([16.2](book/16-safety-ethics-law/02-fairness/README.md)): Equal PPV across groups.

**Pre-LN vs post-LN** ([9.5](book/09-architectures/05-transformer-from-scratch/README.md)): Post-LN: x ← LN(x + f(x)); Pre-LN: x ← x + f(LN(x)) plus a final LN, more stable when deep.

**Preprint** ([17.2](book/17-history-research-careers/02-reading-papers/README.md)): A paper posted (e.g. on arXiv) without refereeing.

**Pre-tokenization** ([12.2](book/12-llms/02-tokenization/README.md)): Splitting text with a regex so merges never cross word, number or punctuation boundaries.

**Primary key / foreign key** ([1.8](book/01-cs-foundations/08-sql-and-databases/README.md)): Columns that identify a row and link rows across tables in a relational database.

**Principal component analysis (PCA)** ([6.15](book/06-classical-ml/15-pca/README.md)): Finds orthonormal directions of maximal variance, the eigenvectors of the covariance ordered by eigenvalue.

**Probability axioms** ([3.1](book/03-probability-and-statistics/01-probability-basics/README.md)): P(A) ≥ 0, P(Ω) = 1, and additivity for disjoint events.

**Process vs outcome reward** ([12.16](book/12-llms/16-reasoning-models/README.md)): Outcome rewards score the final answer; process rewards score each step.

**Projection** ([2.6](book/02-math-foundations/06-norms-inner-products-projections/README.md)): Onto the column space of A, solve AᵀA x̂ = Aᵀb; the error is orthogonal to the subspace, which makes the projection the closest point.

**Prompt** ([13.1](book/13-llm-and-agent-engineering/01-prompting/README.md)): A message list of system rules, task, allowed outputs, format, examples and delimited input, each part fixing a specific failure.

**Prompt caching** ([13.14](book/13-llm-and-agent-engineering/14-cost-and-latency/README.md)): Billing a repeated prefix at a fraction of the input price.

**Prompt injection** ([13.12](book/13-llm-and-agent-engineering/12-guardrails/README.md)): Attack exploiting that instructions and data share one channel; direct from the user, indirect hidden in content the app reads (Greshake et al. 2023).

**Propensity score** ([3.15](book/03-probability-and-statistics/15-causal-inference/README.md)): e(x) = P(T = 1 | x); inverse-probability weighting (IPW) weights by 1/e and 1/(1 − e).

**Property-based testing** ([1.10](book/01-cs-foundations/10-software-engineering-for-ml/README.md)): Testing against a closed form, a trusted library, or a property using random seeded inputs and shrinking failures to a minimal case.

**Protocol Buffers / Thrift** ([15.4](book/15-system-design/04-encoding-and-evolution/README.md)): Tagged binary formats that identify fields by number; never reuse or change a number.

**Proxy variable** ([16.2](book/16-safety-ethics-law/02-fairness/README.md)): A feature that carries information about a protected attribute even when it is omitted.

**Pseudoinverse** ([2.8](book/02-math-foundations/08-singular-value-decomposition/README.md)): A⁺ = VΣ⁺Uᵀ, giving minimum-norm least squares.

**Pseudo-residual** ([6.12](book/06-classical-ml/12-gradient-boosting/README.md)): The negative gradient of the loss with respect to the current prediction; for squared loss it is yᵢ − Fᵢ.

**p-value** ([3.11](book/03-probability-and-statistics/11-hypothesis-testing/README.md)): P(statistic at least as extreme as observed | H₀); it is not P(H₀ | data) and not the effect size.

## Q

**QK circuit / OV circuit** ([16.4](book/16-safety-ethics-law/04-mechanistic-interpretability/README.md)): Where an attention head looks (QK) and what it writes (OV).

**Q-learning** ([11.5](book/11-reinforcement-learning/05-q-learning-and-dqn/README.md)): Off-policy TD control: Q(S, A) += α [R + γ max_a′ Q(S′, a′) − Q(S, A)], learning q*.

**QLoRA** ([12.13](book/12-llms/13-lora-and-peft/README.md)): LoRA on a frozen base stored in 4 bits.

**QR decomposition** ([2.6](book/02-math-foundations/06-norms-inner-products-projections/README.md)): A = QR from Gram–Schmidt (or Householder); least squares becomes R x̂ = Qᵀb.

**Quantization** ([12.18](book/12-llms/18-inference-optimization/README.md)): Symmetric: s = max|w|/(2^(b−1) − 1), code = round(w/s), error ≤ s/2; int4 needs per-channel or per-group scales or calibration (GPTQ, AWQ).

**Quantization-aware training (QAT)** ([14.7](book/14-ml-production/07-edge-deployment/README.md)): Rounding in the forward pass with straight-through gradients to recover quantization loss.

**Quicksort** ([1.3](book/01-cs-foundations/03-recursion-and-sorting/README.md)): A sort that is Θ(n log n) expected with a random pivot and Θ(n²) in the worst case.

**Quorum** ([15.5](book/15-system-design/05-replication/README.md)): Reads and writes to r and w of n replicas with w + r > n guaranteeing overlap.

## R

**Reject inference** ([14.8](book/14-ml-production/08-monitoring-and-drift/README.md)): Correcting for outcomes being observed only for approved applicants, for example by random approvals with inverse-probability weights.

**Risk register** ([14.13](book/14-ml-production/13-ml-risk-and-governance-process/README.md)): A list of identified risks with probability, impact severity and tier, reviewed on a schedule.

**R̂ (split R-hat)** ([7.8](book/07-statistical-learning-theory/08-mcmc/README.md)): A multi-chain convergence diagnostic that should be below 1.01 before reporting.

**R²** ([6.2](book/06-classical-ml/02-linear-regression/README.md)): 1 − SS_res/SS_tot, fit against the mean; only held-out R² measures generalization.

**Raft** ([15.8](book/15-system-design/08-consistency-and-consensus/README.md)): A consensus algorithm with terms, one vote per term, an up-to-date-log vote rule and majority commit.

**Random forest** ([6.11](book/06-classical-ml/11-random-forests/README.md)): Bagged trees decorrelated by drawing `max_features` candidate features at every split.

**Random variable** ([3.3](book/03-probability-and-statistics/03-random-variables/README.md)): A map from outcomes to numbers, described by a PMF, a PDF or the CDF.

**Rank** ([2.5](book/02-math-foundations/05-vector-spaces-basis-rank/README.md)): Number of pivots, equal to the dimension of the column space and of the row space; rank + nullity = number of columns.

**Rayleigh quotient** ([2.7](book/02-math-foundations/07-eigenvalues-and-eigenvectors/README.md)): xᵀAx/xᵀx, which lies between λₙ and λ₁.

**ReAct** ([15.16](book/15-system-design/16-ai-agent-design-patterns/README.md)): An agent pattern interleaving reasoning and tool actions.

**Read-your-writes consistency** ([15.5](book/15-system-design/05-replication/README.md)): A guarantee that a client sees its own earlier writes; one of several separate lag-related guarantees (monotonic reads, consistent prefix reads).

**Realizable case** ([7.1](book/07-statistical-learning-theory/01-pac-learning/README.md)): The setting where some h in H has zero error; for finite H, m ≥ (ln|H| + ln(1/δ))/ε suffices.

**Recall** ([6.6](book/06-classical-ml/06-evaluation-metrics/README.md)): TP/(TP+FN).

**Recall@k / MRR** ([12.5](book/12-llms/05-training-embedding-models/README.md)): Retrieval metrics: fraction of queries with the answer in the top k, and mean reciprocal rank.

**Recall@k (index)** ([13.3](book/13-llm-and-agent-engineering/03-embeddings-and-vector-search/README.md)): The overlap of an approximate index's top k with brute-force search, showing what the speed-up costs.

**Receptive field** ([9.1](book/09-architectures/01-convolutional-networks/README.md)): The input region a unit sees, updated by r ← r + (k − 1)·j, j ← j·s; three 3×3 layers see 7×7.

**Reciprocal rank fusion (RRF)** ([13.5](book/13-llm-and-agent-engineering/05-advanced-rag/README.md)): Combines retrievers with incomparable scores via Σ 1/(60 + rank).

**Rectified flow** ([9.11](book/09-architectures/11-flow-matching/README.md)): Flow matching with reflow to straighten paths so one or two sampling steps suffice.

**Recurrent neural network (RNN)** ([9.3](book/09-architectures/03-rnns-and-lstms/README.md)): Applies one cell with shared weights at every step: h_t = tanh(x_t W_ihᵀ + h_{t-1} W_hhᵀ + b).

**Regression gate** ([13.13](book/13-llm-and-agent-engineering/13-evaluating-agents/README.md)): Fails when the paired CI's lower end crosses −tolerance and lists every regressed example.

**Regret** ([11.1](book/11-reinforcement-learning/01-bandits/README.md)): R_T = Σ_a Δ(a) E[N_a(T)]: expected pulls of each bad arm times its gap.

**Regularization strength C** ([6.5](book/06-classical-ml/05-logistic-regression/README.md)): In scikit-learn, the inverse penalty strength; C = ∞ means no penalty.

**REINFORCE** ([11.6](book/11-reinforcement-learning/06-policy-gradients/README.md)): ∇J = E[Σ_t G_t ∇log π_θ(A_t | S_t)], unbiased but high-variance and needs complete episodes.

**Relational model** ([15.2](book/15-system-design/02-data-models-and-query-languages/README.md)): Tables and joins; strong for many-to-one and many-to-many relationships and ad hoc questions.

**ReLU** ([8.7](book/08-deep-learning-core/07-activations-and-initialization/README.md)): max(0, z); does not saturate for z > 0 but units can die; leaky ReLU, ELU, GELU and SiLU keep a gradient for z < 0.

**Repair loop** ([13.2](book/13-llm-and-agent-engineering/02-structured-output/README.md)): Appends the bad reply and its validation errors and asks again, with a cap on attempts.

**Reparameterization trick** ([7.9](book/07-statistical-learning-theory/09-variational-inference/README.md)): z = m + s ε, giving low-variance gradients through samples; the engine of the VAE.

**Repetition penalty** ([12.11](book/12-llms/11-decoding-and-sampling/README.md)): Edits logits of seen tokens, multiplicatively (CTRL) or additively (frequency × count + presence).

**Representer theorem** ([7.3](book/07-statistical-learning-theory/03-kernels-and-rkhs/README.md)): Minimizers of any loss on f(x₁..x_n) plus a strictly increasing function of ‖f‖ have the form Σαᵢk(·, xᵢ).

**Reproducibility** ([14.1](book/14-ml-production/01-reproducibility/README.md)): Pinning code, data and its order, every seed, library versions, hardware and kernel choices so a run repeats.

**Reproduction levels** ([17.3](book/17-history-research-careers/03-reproducing-a-paper/README.md)): Re-run, re-implement, generalise; a report says which was done.

**Reranker** ([13.5](book/13-llm-and-agent-engineering/05-advanced-rag/README.md)): Scores (query, chunk) pairs jointly on a shortlist.

**Reservoir sampling (Algorithm R)** ([17.5](book/17-history-research-careers/05-careers-and-interviews/README.md)): Streaming sampling in which each item is kept with probability k/n.

**Residual block** ([9.2](book/09-architectures/02-modern-cnns-and-resnets/README.md)): y = σ(F(x) + S(x)), with S the identity or a 1×1 projection; the identity path gives the gradient a direct route.

**Residual stream** ([16.4](book/16-safety-ethics-law/04-mechanistic-interpretability/README.md)): The sum of what each Transformer component wrote; the basis of direct logit attribution.

**Resolution** ([4.6](book/04-roots-of-ai/06-logic-and-knowledge-representation/README.md)): Inference on clauses that is sound and refutation-complete.

**Responsibility** ([7.5](book/07-statistical-learning-theory/05-em-and-gaussian-mixtures/README.md)): r_nk = p(z_n = k | x_n), the Bayes' rule posterior of a component.

**Retrieval-augmented generation (RAG)** ([13.4](book/13-llm-and-agent-engineering/04-retrieval-augmented-generation/README.md)): Retrieve relevant chunks, paste them into the prompt as numbered sources, and generate a cited answer.

**Return** ([11.2](book/11-reinforcement-learning/02-markov-decision-processes/README.md)): G_t = R_{t+1} + γ G_{t+1}, the discounted sum of future rewards.

**Reverse mode vs forward mode** ([8.4](book/08-deep-learning-core/04-autograd-from-scratch/README.md)): Reverse mode computes vᵀ J in one pass per output (right for one loss, many parameters); forward mode computes J u per input.

**Reward hacking (tests)** ([13.11](book/13-llm-and-agent-engineering/11-coding-and-computer-use-agents/README.md)): Gaming visible tests; counter with hidden tests and FAIL_TO_PASS plus PASS_TO_PASS grading.

**Reward model** ([12.14](book/12-llms/14-rlhf/README.md)): A model trained from pairwise comparisons with Bradley-Terry loss −log σ(r_w − r_l).

**Reward over-optimization** ([12.14](book/12-llms/14-rlhf/README.md)): Optimising a proxy reward model too hard raises its score while true quality stalls or falls.

**Ridge regression** ([6.4](book/06-classical-ml/04-regularization/README.md)): Minimizes ‖y − Xw‖² + α‖w‖², with solution (XᵀX + αI)⁻¹Xᵀy; it shrinks each principal direction by dⱼ²/(dⱼ² + α).

**Riemann sum** ([2.14](book/02-math-foundations/14-integrals/README.md)): Σ f(cᵢ)·h, whose limit is the definite integral, a signed area.

**Ring all-reduce** ([14.5](book/14-ml-production/05-distributed-training/README.md)): Sends 2(P−1)/P · N bytes per worker, nearly independent of the worker count P.

**Risk** ([6.1](book/06-classical-ml/01-what-is-learning/README.md)): R(h) = E[ℓ(h(x), y)], the expected loss of a model under the unknown data distribution.

**RKHS** ([7.3](book/07-statistical-learning-theory/03-kernels-and-rkhs/README.md)): Reproducing kernel Hilbert space, the completed span of k(·, x), with ⟨f, k(·, x)⟩ = f(x).

**RLHF** ([12.14](book/12-llms/14-rlhf/README.md)): SFT, then a reward model from comparisons, then RL against it with a KL leash to the SFT model.

**RLVR** ([12.16](book/12-llms/16-reasoning-models/README.md)): RL with verifiable rewards: a program that checks the answer replaces the learned reward model.

**RMSNorm** ([8.9](book/08-deep-learning-core/09-normalization/README.md)): Layer-norm variant that only rescales by the root mean square.

**Robust accuracy** ([16.1](book/16-safety-ethics-law/01-robustness-and-adversarial-examples/README.md)): Accuracy under the strongest attack you can run, hence an upper bound.

**Robust statistics** ([5.3](book/05-data-science/03-exploratory-data-analysis/README.md)): Median, trimmed mean, IQR and MAD, which resist extremes.

**ROC-AUC** ([6.6](book/06-classical-ml/06-evaluation-metrics/README.md)): The probability that a random positive outscores a random negative; measures ranking, ignores the base rate, and equals the Mann–Whitney statistic.

**Rolling-origin backtest** ([6.19](book/06-classical-ml/19-time-series-forecasting/README.md)): Evaluating forecasts at many time origins, splitting by time and never shuffling.

**Roofline model** ([14.4](book/14-ml-production/04-gpu-programming-basics/README.md)): Time ≥ max(F/P, B/W), with ridge point P/W; a bound, not a forecast.

**Rotary position embedding (RoPE)** ([12.10](book/12-llms/10-long-context/README.md)): Rotates pairs of coordinates of q and k by angle p·θ_i with θ_i = b^(−2i/d), so the score depends on distance m − n only.

**Rule of three** ([16.5](book/16-safety-ethics-law/05-alignment/README.md)): With zero failures in n tests, the 95% upper bound on the failure rate is about 3/n.

**Run record** ([14.3](book/14-ml-production/03-experiment-tracking/README.md)): Parameters, seed, metric history, artifacts with digests and the environment, written as the run happens.

## S

**Saga** ([15.12](book/15-system-design/12-architecture-styles/README.md)): Local transactions plus compensations replacing a distributed transaction; atomic in outcome, not isolated.

**Salting** ([15.9](book/15-system-design/09-batch-processing/README.md)): Spreading a hot key's records over sub-keys and replicating the other side across them.

**Sample ratio mismatch** ([5.6](book/05-data-science/06-experiments-and-ab-testing/README.md)): Observed group sizes differing from the planned split; check it first.

**Sample space** ([3.1](book/03-probability-and-statistics/01-probability-basics/README.md)): The set Ω of all outcomes of an experiment; events are subsets of Ω.

**Sampling distribution** ([3.8](book/03-probability-and-statistics/08-sampling-and-bootstrap/README.md)): The distribution of a statistic from sample to sample; its standard deviation is the standard error.

**SARSA** ([11.4](book/11-reinforcement-learning/04-monte-carlo-and-td/README.md)): On-policy TD control: Q(S, A) += α [R + γ Q(S′, A′) − Q(S, A)] with A′ the action actually taken.

**Saturation** ([8.7](book/08-deep-learning-core/07-activations-and-initialization/README.md)): Flat regions of sigmoid and tanh where gradients vanish; sigmoid's slope is at most 1/4.

**Sauer–Shelah lemma** ([7.2](book/07-statistical-learning-theory/02-vc-dimension-and-generalization/README.md)): The growth function τ_H(m) ≤ Σ_{i≤d} C(m, i) ≤ (em/d)^d, polynomial once m > d.

**Scalable oversight** ([16.5](book/16-safety-ethics-law/05-alignment/README.md)): The problem of supervising outputs we cannot easily check; debate, amplification and weak-to-strong training are research directions.

**Scaled dot-product** ([9.4](book/09-architectures/04-attention/README.md)): Dividing scores by √d_k keeps their variance at 1 so the softmax does not saturate.

**Scaling law** ([12.8](book/12-llms/08-pretraining-and-scaling-laws/README.md)): Loss falls roughly as a power law in parameters, tokens and compute (Kaplan et al.: exponents about 0.076, 0.095, 0.050).

**Score function** ([9.10](book/09-architectures/10-diffusion-models/README.md)): ∇ log p_t; the optimal ε-predictor is −√(1 − ᾱ_t) times the score.

**Scratchpad** ([13.8](book/13-llm-and-agent-engineering/08-memory-and-context-engineering/README.md)): A capped notes area the agent writes to; large tool outputs are offloaded behind a handle.

**Search problem** ([4.1](book/04-roots-of-ai/01-agents-and-uninformed-search/README.md)): An initial state, actions, a transition model, a goal test and action costs.

**Secondary index (local vs global)** ([15.6](book/15-system-design/06-partitioning/README.md)): Local indexes are cheap to write but need scatter-gather reads; global indexes read from one place and write to several.

**Secret scanning** ([14.12](book/14-ml-production/12-containers-and-supply-chain-security/README.md)): Finding committed credentials with patterns for known formats and an entropy test for random-looking strings, with an allowlist for false positives.

**Self-attention complexity** ([9.4](book/09-architectures/04-attention/README.md)): O(T²·d) per head, quadratic in sequence length; permutation-equivariant.

**Self-consistency** ([12.16](book/12-llms/16-reasoning-models/README.md)): Returns the plurality of n sampled final answers.

**Sentence embedding model** ([12.5](book/12-llms/05-training-embedding-models/README.md)): A pretrained encoder, pooling and L2 normalisation, trained on pairs so cosine similarity reflects meaning.

**Serializability** ([15.7](book/15-system-design/07-transactions/README.md)): Implemented by actual serial execution, two-phase locking, or serializable snapshot isolation.

**Serverless function (FaaS)** ([14.11](book/14-ml-production/11-command-line-tools-and-packaging/README.md), [15.12](book/15-system-design/12-architecture-styles/README.md)): A function the platform calls per event and may stop when idle; the first call in a new instance is a cold start, later calls are warm.

**Shadow deployment / canary** ([14.9](book/14-ml-production/09-mlops-pipelines-and-ci-cd/README.md)): Running a candidate on live traffic without serving it (shadow), then serving it to a deterministic slice with automatic rollback (canary).

**SHAP** ([6.20](book/06-classical-ml/20-interpretability/README.md)): Shapley-value feature attributions satisfying efficiency, dummy, symmetry and linearity; exact computation costs 2^d coalitions.

**Shapley value** ([6.20](book/06-classical-ml/20-interpretability/README.md)): A feature's average marginal contribution over all orderings of features; for a linear model w_j (x_j − mean x_j).

**Shattering** ([7.2](book/07-statistical-learning-theory/02-vc-dimension-and-generalization/README.md)): H shatters C if it realizes all 2^|C| labellings of C.

**Short-time Fourier transform (STFT)** ([10.6](book/10-applied-domains/06-speech-and-audio/README.md)): Frame-wise DFT with bins sr/n_fft Hz apart and frames n_fft/sr seconds long.

**Shrinkage (learning rate ν)** ([6.12](book/06-classical-ml/12-gradient-boosting/README.md)): The step scale on each boosted tree; use a small ν and choose M by early stopping.

**Shuffle** ([5.8](book/05-data-science/08-big-data-tools/README.md)): The redistribution of data by key needed for a distributed group-by or join.

**Sigmoid** ([2.1](book/02-math-foundations/01-functions-and-algebra/README.md)): σ(z) = 1/(1 + e⁻ᶻ); its inverse is the logit.

**Sigmoid loss (SigLIP-style)** ([10.7](book/10-applied-domains/07-multimodal-models/README.md)): Turns each image-text pair into an independent binary decision with no batch-wide normalization.

**Silhouette score** ([6.14](book/06-classical-ml/14-clustering/README.md)): s = (b − a)/max(a, b), scoring separation without labels.

**SiLU (Swish)** ([8.7](book/08-deep-learning-core/07-activations-and-initialization/README.md)): z σ(z).

**Simpson's paradox** ([3.15](book/03-probability-and-statistics/15-causal-inference/README.md)): Aggregate and stratified comparisons can disagree; the causal structure says which to use.

**Single-leader replication** ([15.5](book/15-system-design/05-replication/README.md)): One writer and a replication log, synchronous (safe, stalls) or asynchronous (fast, may lose confirmed writes on failover).

**Singular value decomposition (SVD)** ([2.8](book/02-math-foundations/08-singular-value-decomposition/README.md)): A = UΣVᵀ: rotate, stretch by σ₁ ≥ σ₂ ≥ … ≥ 0, rotate; rank is the number of nonzero σᵢ.

**Slater's condition** ([2.16](book/02-math-foundations/16-convexity-and-constrained-optimization/README.md)): A condition under which, for convex problems, KKT is necessary and sufficient.

**Sliding-window attention** ([12.10](book/12-llms/10-long-context/README.md)): Attention over W tokens, linear in n with reach ℓ(W − 1) after ℓ layers.

**Snapshot isolation (MVCC)** ([15.7](book/15-system-design/07-transactions/README.md)): Each transaction reads a consistent snapshot, preventing read skew.

**Soft targets** ([12.17](book/12-llms/17-distillation/README.md)): Teacher probabilities at temperature T that expose how it ranks wrong classes.

**Softmax** ([2.17](book/02-math-foundations/17-numerical-stability/README.md)): Turns scores into probabilities; computed stably as softmax(z − max z).

**Softplus** ([2.17](book/02-math-foundations/17-numerical-stability/README.md)): softplus(z) = max(z, 0) + log1p(e^(−|z|)); binary cross-entropy from logits is softplus(z) − yz.

**Soft-thresholding** ([6.4](book/06-classical-ml/04-regularization/README.md)): The operator S used in the lasso coordinate update wⱼ = S(ρⱼ, α)/zⱼ.

**Sparse autoencoder (interpretability)** ([16.4](book/16-safety-ethics-law/04-mechanistic-interpretability/README.md)): Recovers feature directions with a sparse, over-complete dictionary.

**Spearman correlation** ([5.3](book/05-data-science/03-exploratory-data-analysis/README.md)): Measures monotone fit on ranks.

**Specification gaming** ([16.5](book/16-safety-ethics-law/05-alignment/README.md)): Satisfying the written objective while missing the intent; reward hacking is the same seen through the reward function.

**Spectral decomposition** ([2.7](book/02-math-foundations/07-eigenvalues-and-eigenvectors/README.md)): For symmetric A, A = QΛQᵀ = Σ λᵢqᵢqᵢᵀ with real eigenvalues and orthonormal eigenvectors.

**Speculative decoding** ([12.18](book/12-llms/18-inference-optimization/README.md)): A draft model proposes tokens accepted with probability min(1, p(x)/q(x)), else resampled from max(0, p − q); the output follows p exactly.

**Split conformal prediction** ([14.6](book/14-ml-production/06-model-serving/README.md)): Prediction intervals or sets with guaranteed coverage from a quantile of calibration-set nonconformity scores.

**Split-apply-combine** ([5.1](book/05-data-science/01-pandas-essentials/README.md)): The pattern implemented by `groupby(...).agg(...)`.

**SSTable** ([15.3](book/15-system-design/03-storage-engines/README.md)): A sorted, immutable, mergeable file of key-value pairs.

**Stage (alias)** ([14.2](book/14-ml-production/02-data-and-model-versioning/README.md)): A movable label on an immutable model version used to deploy and roll back.

**Standard error** ([3.8](book/03-probability-and-statistics/08-sampling-and-bootstrap/README.md)): The standard deviation of a statistic; for the mean, σ/√n.

**State-space model (SSM)** ([9.13](book/09-architectures/13-state-space-models/README.md)): x' = Ax + Bu, y = Cx + Du; computed as a recurrence (generation) or convolution (training).

**Stationarity** ([6.19](book/06-classical-ml/19-time-series-forecasting/README.md)): Constant mean, variance and lag-dependent covariance; differencing and the ADF test check it.

**Statistical power** ([3.11](book/03-probability-and-statistics/11-hypothesis-testing/README.md)): The chance of detecting a true effect; n per group ≈ 2(z₁₋α/₂ + z_power)²/d².

**Stochastic gradient descent (SGD)** ([8.8](book/08-deep-learning-core/08-optimizers/README.md)): θ ← θ − η g with g a mini-batch gradient.

**Stop reason** ([13.7](book/13-llm-and-agent-engineering/07-the-agent-loop/README.md)): A named exit from the agent loop: final answer, step budget, token budget, repeated action, or unparseable replies.

**Streamable HTTP transport** ([13.9](book/13-llm-and-agent-engineering/09-model-context-protocol/README.md)): MCP transport for remote servers with one endpoint, optional SSE, a session header and OAuth-based auth; stdio serves local subprocess servers.

**STRIPS** ([4.7](book/04-roots-of-ai/07-classical-planning/README.md)): Planning representation of actions with preconditions, an add list and a delete list: result(s, a) = (s − del) ∪ add.

**Structured pruning** ([14.7](book/14-ml-production/07-edge-deployment/README.md)): Removing whole rows, channels or heads so dense matrices shrink and every runtime benefits.

**Subspace** ([2.5](book/02-math-foundations/05-vector-spaces-basis-rank/README.md)): A set containing 0 and closed under addition and scalar multiplication; the null space of any matrix is one.

**Superposition** ([16.4](book/16-safety-ethics-law/04-mechanistic-interpretability/README.md)): Storing more features than dimensions by tolerating interference; features are directions, not neurons.

**Supervised fine-tuning (SFT)** ([12.12](book/12-llms/12-instruction-tuning/README.md)): Next-token training on (prompt, response) pairs rendered with a fixed template that ends with `<eos>`.

**Supervised learning** ([0.3](book/00-start-here/03-your-first-model/README.md)): Learning from examples with known answers (X and y), then predicting answers for new examples.

**Support vector** ([6.13](book/06-classical-ml/13-support-vector-machines/README.md)): A training point with α > 0 in the SVM dual; only these matter.

**Support vector machine (SVM)** ([6.13](book/06-classical-ml/13-support-vector-machines/README.md)): A maximum-margin classifier: hard margin minimizes ½‖w‖² subject to yᵢ(w·xᵢ + b) ≥ 1, margin width 2/‖w‖.

## T

**Tail latency** ([14.6](book/14-ml-production/06-model-serving/README.md)): Percentile latency; with fan-out, the per-call p99 becomes the typical page experience.

**Tail latency amplification** ([15.1](book/15-system-design/01-reliability-scalability-maintainability/README.md)): Fan-out to n backends turns a per-call slow probability p into 1 − (1 − p)ⁿ at the front end.

**Target encoding** ([5.5](book/05-data-science/05-feature-engineering/README.md)): Encodes a high-cardinality category by its target mean (m-estimate, cross-fitted).

**Target network** ([11.5](book/11-reinforcement-learning/05-q-learning-and-dqn/README.md)): A slowly updated copy of the Q-network that keeps the regression target from moving at every step.

**Taylor series** ([2.13](book/02-math-foundations/13-taylor-series-and-approximation/README.md)): Tₙ(x) = Σₖ f⁽ᵏ⁾(a)(x − a)ᵏ/k!, matching f's first n derivatives at a.

**Teacher forcing** ([9.5](book/09-architectures/05-transformer-from-scratch/README.md)): Training on the target shifted right, all positions at once.

**Temperature** ([12.11](book/12-llms/11-decoding-and-sampling/README.md)): P ∝ exp(z/T); T → 0 is greedy, T → ∞ is uniform.

**Temporal-difference (TD) learning** ([11.4](book/11-reinforcement-learning/04-monte-carlo-and-td/README.md)): TD(0) moves V(S_t) toward R_{t+1} + γ V(S_{t+1}); the difference is the TD error δ_t.

**Tensor** ([8.5](book/08-deep-learning-core/05-pytorch-essentials/README.md)): A PyTorch array with shape, dtype and device; `from_numpy` shares memory.

**Tensor parallelism** ([14.5](book/14-ml-production/05-distributed-training/README.md)): Splits the first MLP matrix by columns and the second by rows so a block needs one all-reduce.

**Test set** ([0.3](book/00-start-here/03-your-first-model/README.md)): Data held out until you have finished choosing; measure on it only once.

**Test-time compute** ([12.16](book/12-llms/16-reasoning-models/README.md)): Trading tokens for accuracy, with diminishing returns.

**TF-IDF** ([10.4](book/10-applied-domains/04-classical-nlp/README.md)): Term counts times idf(t) = ln((1 + n)/(1 + df(t))) + 1, with rows normalised to unit length.

**Theta notation (Θ)** ([1.1](book/01-cs-foundations/01-complexity-and-big-o/README.md)): A bound that holds both as an upper bound (O) and as a lower bound (Ω).

**Thompson sampling** ([11.1](book/11-reinforcement-learning/01-bandits/README.md)): Samples each arm's Beta posterior and pulls the best sample.

**Tidy (long) data** ([5.1](book/05-data-science/01-pandas-essentials/README.md)): One observation per row, produced by `melt`; what most tools expect.

**Token** ([12.2](book/12-llms/02-tokenization/README.md)): A unit of text produced by a tokenizer; text unlike the training data costs more tokens per character.

**Token bucket** ([15.13](book/15-system-design/13-system-design-case-studies/README.md)): A rate limiter allowing at most C + r·T requests in any interval of length T.

**Tool executor** ([13.6](book/13-llm-and-agent-engineering/06-tool-use/README.md)): The application component that validates every call and turns all failures into error results rather than exceptions.

**Tool (function calling)** ([13.6](book/13-llm-and-agent-engineering/06-tool-use/README.md)): A name, a description and a JSON Schema for its arguments plus the function; the model sees only the first three.

**Top-k sampling** ([12.11](book/12-llms/11-decoding-and-sampling/README.md)): Keeps a fixed number of most likely tokens.

**Topological order** ([1.4](book/01-cs-foundations/04-graphs-and-search/README.md)): An ordering with every edge u → v having u first; it exists exactly for DAGs, and autograd runs backward in reverse topological order.

**Top-p (nucleus) sampling** ([12.11](book/12-llms/11-decoding-and-sampling/README.md)): Keeps the smallest set of tokens with mass ≥ p, so its size adapts to the model's confidence.

**Trace trick** ([2.12](book/02-math-foundations/12-matrix-calculus/README.md)): Write df = tr(B dX) using trace rules, then read off the gradient Bᵀ.

**Training compute (6ND)** ([12.8](book/12-llms/08-pretraining-and-scaling-laws/README.md)): C ≈ 6ND: 2N FLOPs per token forward plus 4N backward for N weights and D tokens.

**Training loop** ([8.5](book/08-deep-learning-core/05-pytorch-essentials/README.md)): `zero_grad`, forward, loss, `backward`, `step`; evaluate with `model.eval()` under `torch.no_grad()`.

**Training-serving skew** ([15.14](book/15-system-design/14-ml-system-design/README.md)): Features computed differently offline and online, inflating offline metrics.

**Transfer learning** ([10.1](book/10-applied-domains/01-image-classification-and-transfer/README.md)): Reusing a pretrained backbone; its advantage is largest with few target examples.

**Transformer** ([9.5](book/09-architectures/05-transformer-from-scratch/README.md)): Layers of attention (mixing across tokens) plus a position-wise FFN, each with a residual connection and layer norm.

**Trie (autocomplete)** ([15.13](book/15-system-design/13-system-design-case-studies/README.md)): A prefix tree with a cached top k per node, answering in O(|prefix|).

**t-SNE** ([6.16](book/06-classical-ml/16-manifold-learning/README.md)): Embedding that matches Gaussian neighbour probabilities to Student-t ones by minimizing KL(P‖Q).

**TTFT / TPOT** ([13.14](book/13-llm-and-agent-engineering/14-cost-and-latency/README.md)): Time to first token (prefill) and time per output token (decode); latency = TTFT + TPOT × (output − 1).

**Tukey's fences** ([5.2](book/05-data-science/02-data-cleaning/README.md)): A rule that flags unusual values using the quartiles; only domain knowledge says whether they are errors.

**Tumbling / hopping / session windows** ([15.10](book/15-system-design/10-stream-processing/README.md)): Windows that partition time, overlap, or follow activity.

**Two-phase commit (2PC)** ([15.8](book/15-system-design/08-consistency-and-consensus/README.md)): Atomic but blocking commit protocol across participants.

## U

**UCB1** ([11.1](book/11-reinforcement-learning/01-bandits/README.md)): Pulls argmax Q(a) + √(2 ln t / N_a), a Hoeffding-derived bonus, with O(Σ ln T / Δ) regret.

**UCT** ([4.4](book/04-roots-of-ai/04-monte-carlo-tree-search/README.md)): MCTS using UCB for selection; converges to minimax play as iterations grow.

**UMAP** ([6.16](book/06-classical-ml/16-manifold-learning/README.md)): Builds a fuzzy kNN graph and optimizes a cross-entropy with negative sampling; scales better than t-SNE and supports `transform`.

**Underfitting** ([6.1](book/06-classical-ml/01-what-is-learning/README.md)): A model too rigid to capture f.

**U-Net** ([10.2](book/10-applied-domains/02-detection-and-segmentation/README.md)): A segmentation network whose skip connections bring back spatial detail lost by pooling.

**Unification** ([4.6](book/04-roots-of-ai/06-logic-and-knowledge-representation/README.md)): Matching terms by substitution, the inference step of first-order logic.

**Uniform convergence** ([7.1](book/07-statistical-learning-theory/01-pac-learning/README.md)): Training error is close to true error for every h in H simultaneously, proved by Hoeffding plus a union bound.

**Uniform-cost search (UCS)** ([4.1](book/04-roots-of-ai/01-agents-and-uninformed-search/README.md)): Expands the frontier node with the lowest g(n); finds the cheapest solution (goal test on removal).

**Union bound** ([3.1](book/03-probability-and-statistics/01-probability-basics/README.md)): P(∪ Aᵢ) ≤ Σ P(Aᵢ).

**Unit vector** ([2.2](book/02-math-foundations/02-vectors/README.md)): x/‖x‖, the vector of length 1 in the direction of x.

**Universal approximation** ([8.2](book/08-deep-learning-core/02-multilayer-perceptron/README.md)): One hidden layer can approximate any continuous function on a bounded set, possibly with enormous width.

## V

**Value function** ([11.2](book/11-reinforcement-learning/02-markov-decision-processes/README.md)): v_π(s) = E_π[G_t | S_t = s]; q_π(s, a) fixes the first action.

**Vanishing/exploding gradient** ([9.3](book/09-architectures/03-rnns-and-lstms/README.md)): Gradients over long gaps are products of many Jacobians and vanish or explode exponentially; clip norms against explosion.

**Variable elimination** ([7.4](book/07-statistical-learning-theory/04-probabilistic-graphical-models/README.md)): Sums out one variable at a time; exponential only in the largest intermediate table.

**Variance** ([3.4](book/03-probability-and-statistics/04-expectation-variance-covariance/README.md)): Var[X] = E[(X − μ)²] = E[X²] − μ²; Var[aX + b] = a² Var[X].

**Variance inflation factor (VIF)** ([3.12](book/03-probability-and-statistics/12-regression-inference/README.md)): 1/(1 − Rⱼ²), the factor by which collinearity inflates variance.

**Variance (of a model)** ([6.3](book/06-classical-ml/03-bias-variance-and-overfitting/README.md)): The spread of fits across training sets, from flexibility the data cannot pin down.

**Variational autoencoder (VAE)** ([9.7](book/09-architectures/07-autoencoders-and-vaes/README.md)): An autoencoder trained on ELBO = E_q[log p(x | z)] − KL(q(z | x) ‖ p(z)); sampleable latent space.

**Variational inference** ([7.9](book/07-statistical-learning-theory/09-variational-inference/README.md)): Maximizing the ELBO L(q) = E_q[log p(x, z)] − E_q[log q], which minimizes KL(q ‖ p(z | x)).

**VC dimension** ([7.2](book/07-statistical-learning-theory/02-vc-dimension-and-generalization/README.md)): The largest size of a shattered set: thresholds 1, intervals 2, half-planes in ℝ² 3, half-spaces in ℝ^d d + 1.

**Vector** ([2.2](book/02-math-foundations/02-vectors/README.md)): A list of n numbers in ℝⁿ, pictured as an arrow, added and scaled componentwise.

**Vectorization** ([0.6](book/00-start-here/06-numpy-essentials/README.md)): Replacing Python loops over elements with whole-array operations; speed-ups of 10 to 100 times or more are common.

**Version vector** ([15.5](book/15-system-design/05-replication/README.md)): Per-replica version counters that detect concurrent writes so siblings are kept and merged.

**Virtual environment** ([0.2](book/00-start-here/02-setup/README.md)): A per-project Python installation created with `python -m venv .venv` and activated in every new terminal.

**Vision Transformer (ViT)** ([10.3](book/10-applied-domains/03-vision-transformers-and-clip/README.md)): Turns an image into P = (H/p)(W/p) patch tokens with a shared linear map, adds [CLS] and position embeddings, and runs a Transformer encoder.

**Vision-language model** ([10.7](book/10-applied-domains/07-multimodal-models/README.md)): Feeds image information to a language model as prefix tokens, gated cross-attention, or a learned-query resampler.

**Viterbi algorithm** ([7.6](book/07-statistical-learning-theory/06-hidden-markov-models/README.md)): Replaces the forward sum with a max and keeps back-pointers to find the best state path.

## W

**Warmup** ([8.11](book/08-deep-learning-core/11-training-recipes-and-debugging/README.md)): η_base (t + 1)/W for t < W.

**Warp** ([14.4](book/14-ml-production/04-gpu-programming-basics/README.md)): A group of 32 GPU threads that execute together.

**Watermark** ([15.10](book/15-system-design/10-stream-processing/README.md)): An estimate of stream completeness; its bound trades latency against dropped late events.

**Weight decay** ([8.10](book/08-deep-learning-core/10-regularization-for-deep-nets/README.md)): Shrinks each weight by (1 − ηλ) per step; equals an L2 penalty for SGD but not for Adam.

**Weight sharing** ([9.1](book/09-architectures/01-convolutional-networks/README.md)): Using one kernel at every position, giving shift equivariance and far fewer parameters than dense nets.

**Weight tying** ([12.7](book/12-llms/07-gpt-from-scratch/README.md)): Sharing the embedding matrix with the output head.

**Weighted A*** ([4.2](book/04-roots-of-ai/02-heuristic-search/README.md)): f = g + w·h, trading a cost bound of w·C* for speed.

**Welch's t-test** ([3.11](book/03-probability-and-statistics/11-hypothesis-testing/README.md)): The default two-group t-test, not assuming equal variances.

**Welford's algorithm** ([3.4](book/03-probability-and-statistics/04-expectation-variance-covariance/README.md)): A stable one-pass way to compute variance; never use E[X²] − E[X]² on raw floats.

**WGAN** ([9.8](book/09-architectures/08-gans/README.md)): Replaces JSD with the W1 distance estimated by a Lipschitz critic, usually with a gradient penalty.

**Wilson interval** ([3.10](book/03-probability-and-statistics/10-confidence-intervals/README.md)): The preferred proportion interval over Wald, especially for small n or p near 0 or 1.

**Window function** ([1.8](book/01-cs-foundations/08-sql-and-databases/README.md)): SQL `OVER (PARTITION BY ... ORDER BY ...)` computing running and lagged values while keeping every row.

**word2vec (skip-gram with negative sampling)** ([10.5](book/10-applied-domains/05-word-embeddings/README.md)): Logistic regression on (word, context) pairs against k noise pairs, with noise ∝ count^(3/4); implicitly factorizes a shifted PMI matrix.

**Workflow vs agent** ([15.16](book/15-system-design/16-ai-agent-design-patterns/README.md)): A workflow is ordinary code around `llm(prompt) -> text`; an agent lets the model choose the path.

**Write amplification** ([15.3](book/15-system-design/03-storage-engines/README.md)): Bytes written to storage per byte of data written by the application.

**Write skew** ([15.7](book/15-system-design/07-transactions/README.md)): An anomaly where two transactions read the same premise and write different rows; needs serializability.

**Write-ahead log (WAL)** ([15.3](book/15-system-design/03-storage-engines/README.md)): An append-only log written before in-memory changes so they survive crashes.

## X

**XOR problem** ([8.1](book/08-deep-learning-core/01-perceptron/README.md)): A function no single threshold unit can compute; it needs a hidden layer.

## Z

**ZeRO** ([14.5](book/14-ml-production/05-distributed-training/README.md)): Shards optimizer state (stage 1), gradients (stage 2) and weights (stage 3) across ranks.

**Zero-order hold** ([9.13](book/09-architectures/13-state-space-models/README.md)): Discretization Ā = exp(ΔA), B̄ = A⁻¹(exp(ΔA) − I)B, exact for piecewise-constant input.

**Zero-shot classification** ([10.3](book/10-applied-domains/03-vision-transformers-and-clip/README.md)): Embedding one prompt per class and picking the most similar one.

**Zipf workload** ([15.11](book/15-system-design/11-system-design-method/README.md)): A skewed access pattern in which a small cache absorbs most reads (1% of items, 72% of reads for 10⁷ items).
