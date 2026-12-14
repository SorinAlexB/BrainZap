# Part 10: Applied domains: vision, language, speech

This part applies deep learning to images, text and speech. You learn how to reuse a pretrained image model, how detectors and segmenters locate things, how Vision Transformers and CLIP connect pixels to words, and how language was represented before and beside Transformers: bags of words, TF-IDF, naive Bayes and word2vec and GloVe embeddings. Speech and multimodal models close the part: spectrograms, mel features and the CTC loss for audio, and fusion, contrastive two-tower training and the recipes for feeding images to a language model for combining modalities. Three chapters are Core; the other four are Deep.

## What you will be able to do

- Adapt a pretrained image classifier with a linear probe or fine-tuning, and match its preprocessing.
- Compute IoU, run non-maximum suppression, and read AP and mAP for detectors, and explain U-Net style segmentation.
- Explain how a Vision Transformer tokenizes an image and how CLIP trains and classifies zero-shot.
- Build TF-IDF and naive Bayes text classifiers, and say what they cannot do.
- Train word embeddings with skip-gram and negative sampling, relate them to PMI factorization, and evaluate them.
- Compute spectrograms, mel features and MFCCs, and train with the CTC loss.
- Fuse modalities with an interaction, train a two-tower contrastive model, and describe the three ways to feed images to a language model.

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

Times are for a first careful read with the code; exercises take about as long again. On the Fast track, skip the Deep chapters (10.2, 10.4, 10.6, 10.7); nothing in a Core chapter depends on them.

## Placement check

This part assumes Part 9 (convolutions, attention, the Transformer, embeddings) and Part 8 (training recipes). If you have already fine-tuned a pretrained vision model, used CLIP, and trained or inspected word2vec vectors, take [placement.yaml](placement.yaml) (10 questions on this part's content, no preparation, answers are 0-based indexes) before reading:

- **8 or more right:** read the Deep chapters (10.2, 10.4, 10.6, 10.7) whose topics you have not worked with, then take the checkpoint. The `why` of a missed question names the chapter that covers it.
- **Fewer than 8:** read the part. The `why` of each question you missed names the chapter to review first.

## Checkpoint

When you finish the part, take [checkpoint.yaml](checkpoint.yaml) from memory. It has 14 questions, one or more per chapter; the four about Deep chapters are marked "(Deep track)".

- **Fast track (Core chapters only):** answer the 10 questions not marked "(Deep track)". With 8 or more right, go on to [Part 11: Reinforcement learning](../11-reinforcement-learning/01-bandits/README.md).
- **Whole part (Full track):** answer all 14. With 11 or more right, go on to Part 11.

Otherwise, reread the chapters named in the `why` of the questions you missed.

## After this part

Part 11 (Reinforcement learning) is independent of this part. [Part 12: LLMs](../12-llms/01-language-modeling/README.md) builds on the embeddings and attention seen here, and [13.3](../13-llm-and-agent-engineering/03-embeddings-and-vector-search/README.md) reuses TF-IDF and CLIP-style similarity for search.
