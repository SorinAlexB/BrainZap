# Cheatsheet: Part 10, Applied domains: vision, language, speech

## Formulas (all symbols defined)
- **IoU** of two boxes or masks A and B: IoU(A, B) = |A ∩ B| / |A ∪ B|; IoU ≥ 0.5 is the classic "correct detection" bar. Dice = 2 IoU / (1 + IoU). Anchor offsets (tx, ty, tw, th) = ((x − xa)/wa, (y − ya)/ha, log(w/wa), log(h/ha)) are scale-free, with (xa, ya, wa, ha) the anchor. **AP** is the area under the precision-recall curve of detections sorted by score; COCO mAP also averages IoU thresholds 0.5 to 0.95.
- **ViT**: an H×W image with patch size p gives P = (H/p)(W/p) patch tokens from one shared linear map (a conv with kernel = stride = p), plus one [CLS] token and position embeddings.
- **CLIP loss** for a batch of N image-text pairs with unit-length embeddings u_i, v_j and logits ℓ_ij = s · u_i · v_j, where s = 1/τ is the learned scale (τ the temperature): L = ½[(1/N) Σ_i (−ℓ_ii + log Σ_j e^(ℓ_ij)) + (1/N) Σ_j (−ℓ_jj + log Σ_i e^(ℓ_ij))]. It equals log N when all logits are equal; the gradient with respect to the logit matrix is (softmax − I)/N. InfoNCE with N − 1 negatives lower-bounds mutual information by log N − L. **SigLIP** replaces the softmax with an independent logistic loss per pair: −(1/N) Σ_ij log σ(z_ij (t · u_i · v_j + b)), with z_ii = +1, z_ij = −1 otherwise, t a learned scale and b a learned bias.
- **TF-IDF**: for n documents and df(t) documents containing term t, idf(t) = ln((1 + n)/(1 + df(t))) + 1 (scikit-learn's default); rows are normalised to unit length. **Multinomial naive Bayes** weights log θ_c,t with θ_c,t = (N_c,t + α)/(N_c + αV), where N_c,t counts term t in class c, N_c is the total count in class c, V the vocabulary size and α the smoothing constant.
- **SGNS** (skip-gram with negative sampling): for center word w, true context c and k noise words n drawn from P_n ∝ count^(3/4), ℓ = −log σ(u_c · v_w) − Σ log σ(−u_n · v_w). The optimum is u_c · v_w = log [#(w, c)/(#(w) P_n(c))] − log k, where #(w, c) counts the pair and #(w) the center word. **GloVe** fits w_i · w̃_j + b_i + b̃_j to log X_ij, with X_ij the co-occurrence count, weighted by f(x) = min(1, (x/100)^(3/4)).
- **Audio**: a sampling rate sr represents frequencies up to sr/2; higher tones alias to |f − sr · round(f/sr)|. STFT bins are sr/n_fft Hz apart and frames are n_fft/sr seconds long. mel(f) = 2595 log₁₀(1 + f/700). DFT costs O(n²), FFT O(n log n). MFCC = DCT of log-mel, truncated to about 13 coefficients. **CTC** loss = −log Σ over alignments π that collapse to the label sequence l of Π_t y_t(π_t), for T frames with probabilities y_t; the forward DP costs O(T · L), L the number of labels.

## Use X when
- Few labelled images: linear probe (frozen backbone + new head = logistic regression on fixed features). A few hundred or more: fine-tune everything with a smaller backbone learning rate.
- Large pretraining data: ViT; small data: CNN's built-in assumptions help.
- Detection: run greedy NMS per class; segmentation: per-pixel classification with U-Net skip connections.
- Text baseline: TF-IDF + linear model or multinomial NB (fast, transparent); BM25-style scoring is still used in retrieval. Synonyms and unseen words: embeddings.
- Zero-shot image classification: embed one prompt per class and pick the most similar one.
- Speech without frame-level labels: CTC.
- Fusion that must capture cross-modal relations: outer products, MLPs or attention; additive/late fusion cannot.
- Feeding images to an LLM: prefix tokens (simplest, costs context), resampler / Q-Former (fixed token budget), gated cross-attention (keeps a frozen LM unchanged at the start).

## Pitfalls
- Match the pretrained model's preprocessing and freeze BatchNorm statistics when probing.
- Windowing (Hann) reduces spectral leakage; you cannot have both fine time and fine frequency (bin spacing × frame length = 1).
- CTC: repeats need a blank in between.
- Duplicates of one concept in a batch put a floor under the CLIP loss.
- Watch for bias, polysemy and unseen words in word embeddings; evaluate with the downstream task, not only analogies.
- Pretraining's advantage is largest with few examples and shrinks as data grows.

## Chapters

| Chapter | Title | Track |
|---|---|---|
| [10.1](../book/10-applied-domains/01-image-classification-and-transfer/README.md) | Image classification and transfer learning | Core |
| [10.2](../book/10-applied-domains/02-detection-and-segmentation/README.md) | Object detection and segmentation | Deep |
| [10.3](../book/10-applied-domains/03-vision-transformers-and-clip/README.md) | Vision Transformers and CLIP | Core |
| [10.4](../book/10-applied-domains/04-classical-nlp/README.md) | Classical NLP: n-grams, TF-IDF | Deep |
| [10.5](../book/10-applied-domains/05-word-embeddings/README.md) | Word embeddings: word2vec and GloVe | Core |
| [10.6](../book/10-applied-domains/06-speech-and-audio/README.md) | Speech and audio | Deep |
| [10.7](../book/10-applied-domains/07-multimodal-models/README.md) | Multimodal models | Deep |

[Part README](../book/10-applied-domains/README.md). Core = Fast track; Deep = Full track only.

