# Part 10: Applied domains: vision, language, speech

This part applies deep learning to images, text and speech. You learn how to reuse a pretrained image model, how detectors and segmenters locate things, how Vision Transformers and CLIP connect pixels to words, and how language was represented before and beside Transformers: bags of words, TF-IDF, naive Bayes and word2vec and GloVe embeddings. Speech and multimodal models follow: spectrograms, mel features and the CTC loss for audio, and fusion, contrastive two-tower training and the recipes for feeding images to a language model for combining modalities. The second half of the part covers the rest of computer vision: classical image processing (filters, edges, corners, warps, morphology), reading text and layout from documents, motion and video, camera geometry and 3-D (calibration, homographies, stereo, point clouds, NeRF rendering), keypoints and human pose, and metric learning for face recognition and image retrieval. The last five chapters cover the rest of NLP: part-of-speech tagging and dependency parsing, machine translation, question answering, summarisation, and information extraction with knowledge graphs. Four chapters are Core; the other fourteen are Deep.

## What you will be able to do

- Adapt a pretrained image classifier with a linear probe or fine-tuning, and match its preprocessing.
- Compute IoU, run non-maximum suppression, and read AP and mAP for detectors, and explain U-Net style segmentation.
- Explain how a Vision Transformer tokenizes an image and how CLIP trains and classifies zero-shot.
- Build TF-IDF and naive Bayes text classifiers, and say what they cannot do.
- Train word embeddings with skip-gram and negative sampling, relate them to PMI factorization, and evaluate them.
- Compute spectrograms, mel features and MFCCs, and train with the CTC loss.
- Fuse modalities with an interaction, train a two-tower contrastive model, and describe the three ways to feed images to a language model.
- Filter, equalise, warp and threshold images, and implement Canny edges, Harris corners and morphology from scratch.
- Build an OCR pipeline with a CRNN and CTC, recover reading order with XY-cut, and extract fields from a page.
- Estimate optical flow with Lucas-Kanade and Horn-Schunck, and show why video models need temporal convolutions.
- Calibrate a camera, fit homographies with RANSAC, estimate the fundamental matrix, triangulate, compute stereo depth, and render a ray as NeRF does.
- Train heatmap keypoint detectors, decode them with sub-pixel accuracy, score them with PCK and OKS, and group joints bottom-up.
- Train open-set embeddings with triplet and ArcFace losses, and evaluate verification, identification and retrieval correctly.
- Tag parts of speech with an HMM and a perceptron, and parse dependencies with a transition parser and with maximum spanning trees.
- Train a Transformer translator, decode with beam search, score with BLEU and chrF, and improve a low-resource model with back-translation.
- Build extractive QA with span prediction and unanswerable questions, and open-domain QA with BM25 retrieval.
- Implement ROUGE, the lead baseline, TextRank and MMR, and check summaries for unsupported facts.
- Extract relations with patterns, classifiers and distant supervision, link entities, query a triple store, and predict missing facts with TransE.

## Chapters

| # | Chapter | Track | Time |
| --- | --- | --- | --- |
| 10.1 | [Image classification and transfer learning](01-image-classification-and-transfer/README.md) | Core | ~75 min |
| 10.2 | [Object detection and segmentation](02-detection-and-segmentation/README.md) | Deep | ~90 min |
| 10.3 | [Vision Transformers and CLIP](03-vision-transformers-and-clip/README.md) | Core | ~75 min |
| 10.4 | [Classical NLP: n-grams, TF-IDF](04-classical-nlp/README.md) | Deep | ~80 min |
| 10.5 | [Word embeddings: word2vec and GloVe](05-word-embeddings/README.md) | Core | ~75 min |
| 10.6 | [Speech and audio](06-speech-and-audio/README.md) | Deep | ~85 min |
| 10.7 | [Multimodal models](07-multimodal-models/README.md) | Deep | ~85 min |
| 10.8 | [Image processing fundamentals](08-image-processing-fundamentals/README.md) | Core | ~80 min |
| 10.9 | [OCR and document understanding](09-ocr-and-document-understanding/README.md) | Deep | ~85 min |
| 10.10 | [Video and optical flow](10-video-and-optical-flow/README.md) | Deep | ~85 min |
| 10.11 | [Camera geometry and 3-D vision](11-camera-geometry-and-3d-vision/README.md) | Deep | ~90 min |
| 10.12 | [Keypoints and pose estimation](12-keypoints-and-pose-estimation/README.md) | Deep | ~80 min |
| 10.13 | [Metric learning, face recognition and image retrieval](13-metric-learning-and-retrieval/README.md) | Deep | ~80 min |
| 10.14 | [Part-of-speech tagging and dependency parsing](14-pos-tagging-and-dependency-parsing/README.md) | Deep | ~85 min |
| 10.15 | [Machine translation](15-machine-translation/README.md) | Deep | ~90 min |
| 10.16 | [Question answering](16-question-answering/README.md) | Deep | ~85 min |
| 10.17 | [Summarisation](17-summarization/README.md) | Deep | ~75 min |
| 10.18 | [Information extraction and knowledge graphs](18-information-extraction-and-knowledge-graphs/README.md) | Deep | ~75 min |

Times are for a first careful read with the code; exercises take about as long again. On the Fast track, skip the Deep chapters (10.2, 10.4, 10.6, 10.7, 10.9 to 10.18); nothing in a Core chapter depends on them.

## Placement check

This part assumes Part 9 (convolutions, attention, the Transformer, embeddings) and Part 8 (training recipes). If you have already fine-tuned a pretrained vision model, used CLIP, and trained or inspected word2vec vectors, take [placement.yaml](placement.yaml) (10 questions on this part's content, no preparation, answers are 0-based indexes) before reading:

- **8 or more right:** read the Deep chapters (10.2, 10.4, 10.6, 10.7, 10.9 to 10.18) whose topics you have not worked with, then take the checkpoint. The `why` of a missed question names the chapter that covers it.
- **Fewer than 8:** read the part. The `why` of each question you missed names the chapter to review first.

## Checkpoint

When you finish the part, take [checkpoint.yaml](checkpoint.yaml) from memory. It has 25 questions, one or more per chapter; the fourteen about Deep chapters are marked "(Deep track)".

- **Fast track (Core chapters only):** answer the 11 questions not marked "(Deep track)". With 9 or more right, go on to [Part 11: Reinforcement learning](../11-reinforcement-learning/01-bandits/README.md).
- **Whole part (Full track):** answer all 25. With 20 or more right, go on to Part 11.

Otherwise, reread the chapters named in the `why` of the questions you missed.

## After this part

Part 11 (Reinforcement learning) is independent of this part. [Part 12: LLMs](../12-llms/01-language-modeling/README.md) builds on the embeddings and attention seen here, and [13.3](../13-llm-and-agent-engineering/03-embeddings-and-vector-search/README.md) reuses TF-IDF and CLIP-style similarity for search.
