# Cheatsheet: Part 10, Applied domains: vision, language, speech

## Formulas (all symbols defined)
- **IoU** = intersection / union of two boxes or masks; IoU ≥ 0.5 is the classic "correct detection" bar. Anchor offsets (tx, ty, tw, th) are scale-free. AP is the area under the precision-recall curve of score-sorted detections; COCO mAP also averages IoU thresholds 0.5 to 0.95.
- **ViT**: P = (H/p)(W/p) patch tokens from one shared linear map (a conv with kernel = stride = p), plus [CLS] and position embeddings.
- **CLIP loss**: symmetric cross-entropy over the N×N cosine-similarity matrix with a learned temperature; about log N for a random model; logit gradient softmax − identity. InfoNCE with N − 1 negatives lower-bounds mutual information by log N − L.
- **TF-IDF**: idf(t) = ln((1 + n)/(1 + df(t))) + 1 (scikit-learn's default), rows normalised to unit length. Multinomial NB weights log θ_c,t with θ_c,t = (N_c,t + α)/(N_c + αV).
- **SGNS**: ℓ = −log σ(u_c · v_w) − Σ log σ(−u_n · v_w), noise ∝ count^(3/4); optimum u_c · v_w = log [#(w, c)/(#(w) P_n(c))] − log k. **GloVe** fits w_i · w̃_j + b_i + b̃_j to log X_ij weighted by f(x) = min(1, (x/100)^(3/4)).
- **Audio**: sampling rate sr represents frequencies up to sr/2; higher tones alias to |f − sr·round(f/sr)|. STFT bins are sr/n_fft Hz apart, frames n_fft/sr seconds long. DFT O(n²), FFT O(n log n). MFCC = DCT of log-mel truncated to about 13 coefficients. CTC forward DP is O(T·L).

## Use X when
- Few labelled images: linear probe (frozen backbone, new head; use cheap robust logistic regression on fixed features). A few hundred or more: fine-tune everything with a smaller backbone learning rate.
- Large pretraining data: ViT; small data: CNN's built-in assumptions help.
- Detection: run greedy NMS per class; segmentation: per-pixel classification with U-Net skip connections.
- Text baseline: TF-IDF + linear model or multinomial NB (fast, transparent); BM25-style scoring is still used in retrieval. Synonyms and unseen words: embeddings.
- Zero-shot image classification: embed one prompt per class and pick the most similar one.
- Speech without frame-level labels: CTC.
- Fusion that must capture cross-modal relations: outer products, MLPs or attention; additive/late fusion cannot.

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

