# 10.9 OCR and document understanding

> Track: **Deep** · Time: ~85 min · Prerequisites: [10.8 Image processing fundamentals](../08-image-processing-fundamentals/README.md), [10.6 Speech and audio](../06-speech-and-audio/README.md) (the CTC loss), [9.3 RNNs and LSTMs](../../09-architectures/03-rnns-and-lstms/README.md)
>
> You will be able to: explain why segment-then-classify OCR breaks on touching characters, train a CRNN with the CTC loss to read whole text lines, measure character error rate with edit distance, estimate and correct page skew, recover blocks and reading order with the XY-cut, and extract key-value fields from positioned OCR tokens.

**Origin.** Reading text in one pass without segmenting characters became practical with the CTC loss ([Graves et al. 2006](#references)) and the CRNN architecture that puts a recurrent network on top of convolutional features ([Shi, Bai and Yao 2017](#references)). The recursive XY-cut for page segmentation is from [Nagy and Seth 1984](#references). Tesseract, the open-source engine most pipelines still start from, is described in [Smith 2007](#references), and layout-aware document models that read text together with its position began with LayoutLM ([Xu et al. 2020](#references)).

## Why this matters

Invoices, forms, receipts, contracts, scanned books and screenshots hold much of the world's business data, and none of it is text until something reads it. Modern multimodal models can read a page directly ([10.7](../07-multimodal-models/README.md), [13.21](../../13-llm-and-agent-engineering/21-multimodal-applications/README.md)), but production document pipelines still break the problem into steps you need to understand to debug them: a skewed scan, two columns read as one, a total pulled from the wrong line, a "0" read as "O". Every one of those failures belongs to one stage of the pipeline in this chapter.

## Intuition

A document pipeline has a geometric half (where is the text, in what order) and a recognition half (what does each line say), followed by understanding (which piece of text is the invoice total).

```mermaid
flowchart LR
  scan([Scanned page]):::client -->|"pixels"| deskew[Deskew]:::service
  deskew -->|"aligned page"| layout[Layout: XY-cut into blocks and lines]:::service
  layout -->|"line images in reading order"| rec[Line recognizer: CRNN + CTC]:::service
  rec -->|"text + boxes"| kv[Field extraction]:::service
  kv -->|"total = 128.50"| db[(Structured record)]:::data
  deskew -.->|"skew left in"| e1[Lines cut across rows]:::risk
  layout -.->|"columns merged"| e2[Text read in the wrong order]:::risk
  rec -.->|"touching glyphs"| e3[Characters dropped or merged]:::risk
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

Each stage has its own typical failure, drawn dashed; when a pipeline returns nonsense, the first job is to find which stage produced it.

Our toy documents are built from the scikit-learn digits: lines of 3 to 6 handwritten digits side by side, and pages with a header and two columns of such lines. The digit images used for test lines and pages never appear in training lines.

## The idea, precisely

**Segment, then classify.** The classical approach cuts a line into characters at blank columns (a *projection profile*: the sum of ink in each column) and classifies each piece. It is simple and fails as soon as two characters touch or one character has a gap inside it, because then the cut points are wrong.

**CRNN.** A convolutional network turns a line image of height h and width W into a sequence of W feature vectors, one per column (pooling shrinks the height but not the width). A bidirectional GRU reads the sequence so each column sees its context, and a linear layer gives, for each column t, a distribution over the alphabet plus a special *blank* symbol.

**CTC.** The labels are only the character string y = (y₁, …, y_U), with U ≤ W: nobody marks which columns belong to which character. CTC defines a many-to-one map B from frame-level paths π = (π₁, …, π_W) to strings: merge repeated symbols, then delete blanks. So `33-3--` and `3-33` both map to "33" (with - the blank). The probability of the label is the sum over all paths that map to it,

```text
p(y | x) = Σ_{π : B(π) = y} Π_{t=1..W} p_t(π_t | x)
```

computed by dynamic programming in O(W · U), and the loss is −log p(y | x). Chapter [10.6](../06-speech-and-audio/README.md) derives the recursion; here we use PyTorch's implementation. *Greedy decoding* takes the most likely symbol per frame and applies B.

**Character error rate.** The Levenshtein distance d(p, r) is the minimum number of insertions, deletions and substitutions turning the prediction p into the reference r. CER = Σ d(pᵢ, rᵢ) / Σ |rᵢ|. It can exceed 1 when the prediction is much longer than the reference.

**Deskewing.** Text lines are horizontal bands of ink. When the page is rotated by an angle α, the row sums (horizontal projection profile) blur together; rotating back by the right angle makes them peak sharply. So the skew estimate is the angle that maximises the variance of the row sums of the corrected page.

**XY-cut.** Trim a region to its ink. Find blank horizontal bands (rows with no ink) and blank vertical bands (columns with no ink) wider than a minimum. Cut at the widest band and recurse on both halves, top before bottom and left before right. The leaves are text blocks or lines, and the order of the recursion is a reading order. It works for Manhattan layouts (blocks separated by straight white channels) and fails for text that wraps around figures or for tables without rulings.

**Field extraction.** After OCR every token has text and a position. A key such as "Total" is found by pattern, and its value is the nearest token to the right on the same line (or the token below, for forms laid out vertically). Layout-aware models learn such rules from data by embedding each token's text *and* box.

## Build it

The code is in [`src/ocr_documents.py`](src/ocr_documents.py).

### Step 1: synthetic text lines

```python
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from ocr_documents import *

torch.set_num_threads(1)
train_bank, test_bank = digit_bank(0)
print("glyphs for training lines:", len(train_bank[1]), " for test lines:", len(test_bank[1]))
line, label = render_line(test_bank, 4, np.random.default_rng(0))
print("line image", line.shape, "label", label)
print("inked columns:", "".join("#" if v else "." for v in column_profile(line)))
print("segments found:", segment_columns(line))
clean_test = make_lines(test_bank, 300, seed=1)
touching_test = make_lines(test_bank, 300, seed=2, overlap_frac=1.0)
```

Expected output:

```text
glyphs for training lines: 1257  for test lines: 540
line image (12, 39) label [9, 7, 4, 7]
inked columns: ...#######..######...######....#####...
segments found: [(3, 10), (12, 18), (21, 27), (31, 36)]
```

The profile shows four runs of ink, one per digit, separated by blank columns: on a clean line the cut points are obvious. Some digits, though, have a blank column inside or touch their neighbour, and then they are not.

### Step 2: segment, then classify

We train a logistic regression on the individual training glyphs, then read test lines by cutting at blank columns.

```python
clf = LogisticRegression(max_iter=2000).fit(train_bank[0].reshape(-1, 64), train_bank[1])
print(f"single-glyph accuracy: {clf.score(test_bank[0].reshape(-1, 64), test_bank[1]):.3f}")
for name, lines in (("clean lines", clean_test), ("touching characters", touching_test)):
    preds = [segment_and_classify(l, clf) for l, _ in lines]
    refs = [lab for _, lab in lines]
    print(f"{name:20s} CER {cer(preds, refs):.3f}   whole lines right {line_accuracy(preds, refs):.3f}")
l, lab = touching_test[0]
print("example:", lab, "->", segment_and_classify(l, clf), "segments", segment_columns(l))
```

Expected output:

```text
single-glyph accuracy: 0.978
clean lines          CER 0.110   whole lines right 0.593
touching characters  CER 0.416   whole lines right 0.183
example: [1, 4, 1, 0, 5, 0] -> [1, 1, 1, 0, 0] segments [(4, 8), (10, 16), (19, 24), (27, 40), (41, 47)]
```

The classifier reads 98 percent of isolated glyphs, yet even on clean lines a tenth of the characters are wrong, because some cuts split a digit or merge two. When characters touch, segmentation merges them into one wide blob (in the example, "0, 5" became one segment read as 0) and the error rate quadruples. The recognizer is fine; the segmentation is the bottleneck.

### Step 3: read whole lines with a CRNN and CTC

The CRNN never segments. It is trained on 2,000 lines, half of them with touching characters, using only the digit strings as labels. Training takes about half a minute on a CPU.

```python
train_lines = make_lines(train_bank, 2000, seed=3, overlap_frac=0.5)
crnn = train_crnn(train_lines, epochs=10)
for name, lines in (("clean lines", clean_test), ("touching characters", touching_test)):
    preds = crnn_predict(crnn, lines)
    refs = [lab for _, lab in lines]
    print(f"{name:20s} CER {cer(preds, refs):.3f}   whole lines right {line_accuracy(preds, refs):.3f}")
with torch.no_grad():
    x, widths = pad_batch([touching_test[0]])
    best = crnn(x)[0, :int(widths[0])].argmax(-1).tolist()
print("frame-by-frame best symbols (- is blank):", "".join("-" if c == BLANK else str(c) for c in best))
print("after merging repeats and removing blanks:", greedy_decode(crnn(x)[0].detach(), int(widths[0])), "true", touching_test[0][1])
```

Expected output:

```text
clean lines          CER 0.026   whole lines right 0.880
touching characters  CER 0.020   whole lines right 0.910
frame-by-frame best symbols (- is blank): -----1------44-------1------00----55------00------
after merging repeats and removing blanks: [1, 4, 1, 0, 5, 0] true [1, 4, 1, 0, 5, 0]
```

The error rate falls from 0.110 to 0.026 on clean lines and from 0.416 to 0.020 on touching ones, and the touching characters are no longer harder than clean ones. The frame-level output shows how CTC works: most columns predict blank, and each digit is emitted on one or a few columns somewhere inside its glyph. Where the network puts the character is its own choice; CTC only asks that the merged sequence be right.

### Step 4: deskew a page

```python
page, truth = make_page(test_bank, seed=0)
print("page", page.shape, "with", len(truth), "lines")
for angle in (-6.0, 3.0, 7.5):
    tilted = ndi.rotate(page, angle, reshape=False, order=1)
    est = estimate_skew(tilted)
    fixed = ndi.rotate(tilted, -est, reshape=False, order=1)
    print(f"true skew {angle:+.2f}  estimated {est:+.2f}  row-profile variance tilted {tilted.sum(1).var():6.1f} -> fixed {fixed.sum(1).var():6.1f}")
```

Expected output:

```text
page (94, 180) with 9 lines
true skew -6.00  estimated -6.25  row-profile variance tilted   15.4 -> fixed   70.4
true skew +3.00  estimated +3.00  row-profile variance tilted   44.4 -> fixed   71.8
true skew +7.50  estimated +7.50  row-profile variance tilted   19.5 -> fixed   71.9
```

The estimate is within one step of the 0.25-degree grid we search, and correcting the page sharpens its row profile. Without this step a tilted line crosses into the rows of its neighbours, and line segmentation fails before recognition starts.

### Step 5: layout and reading order

```python
boxes = xy_cut(page)
true_corners = [(t, l) for t, l, _ in truth]
print("XY-cut blocks in reading order:")
for b in boxes:
    print("  ", b)
naive = sorted(boxes, key=lambda b: (b[0], b[1]))
print(f"reading order right: XY-cut {reading_order_accuracy(boxes, true_corners):.2f}, "
      f"sort by top then left {reading_order_accuracy(naive, true_corners):.2f}")
```

Expected output:

```text
XY-cut blocks in reading order:
   (6, 13, 14, 70)
   (26, 14, 34, 51)
   (42, 13, 50, 49)
   (58, 15, 66, 49)
   (74, 13, 82, 46)
   (26, 93, 34, 130)
   (42, 93, 50, 132)
   (58, 94, 66, 129)
   (74, 93, 82, 131)
reading order right: XY-cut 1.00, sort by top then left 0.33
```

The widest blank band on the page is the vertical channel between the columns, so XY-cut splits there first, and reads the header and left column before the right column. Sorting the lines by their top coordinate, which is what you get by reading the page row by row, interleaves the two columns: line 1 of the left column, then line 1 of the right, and so on. On a real document that turns two coherent paragraphs into nonsense, and a retrieval system built on it ([13.4](../../13-llm-and-agent-engineering/04-retrieval-augmented-generation/README.md)) retrieves nonsense.

### Step 6: read the page end to end

```python
result = ocr_page(page, crnn)
refs = ["".join(map(str, lab)) for _, _, lab in truth]
for (box, text), ref in zip(result, refs):
    print(f"{str(box):22s} read {text:8s} true {ref}")
print(f"page CER {cer([t for _, t in result], refs):.3f}")
```

Expected output:

```text
(6, 13, 14, 70)        read 977752   true 974752
(26, 14, 34, 51)       read 5776     true 5776
(42, 13, 50, 49)       read 2137     true 2137
(58, 15, 66, 49)       read 1009     true 1009
(74, 13, 82, 46)       read 5928     true 5928
(26, 93, 34, 130)      read 2394     true 2394
(42, 93, 50, 132)      read 999      true 9998
(58, 94, 66, 129)      read 3563     true 3563
(74, 93, 82, 131)      read 0914     true 0914
page CER 0.053
```

Layout, cropping and recognition compose into a reader for the whole page, in the right order. The two errors are typical of CTC: a substituted digit in the header, and a dropped repeat in "9998", where the network did not put a blank between two frames of 9 and the merge collapsed them.

### Step 7: from text to fields

OCR engines return tokens with positions. Suppose a receipt came out of OCR as the tokens below (x is the left edge and y the top of each token, in pixels). We pull the date, the invoice number and the total.

```python
tokens = [
    {"text": "ACME", "x": 10, "y": 5}, {"text": "Date:", "x": 10, "y": 30}, {"text": "2026-03-14", "x": 70, "y": 31},
    {"text": "Invoice", "x": 200, "y": 30}, {"text": "No.", "x": 260, "y": 30}, {"text": "A-1093", "x": 300, "y": 29},
    {"text": "Subtotal", "x": 10, "y": 120}, {"text": "118.00", "x": 300, "y": 121},
    {"text": "Tax", "x": 10, "y": 140}, {"text": "10.50", "x": 300, "y": 141},
    {"text": "Total", "x": 10, "y": 160}, {"text": "128.50", "x": 300, "y": 160},
]
keys = {"date": r"date:?", "invoice": r"no\.?", "total": r"total:?", "vat_id": r"vat:?"}
print(extract_fields(tokens, keys))
```

Expected output:

```text
{'date': '2026-03-14', 'invoice': 'A-1093', 'total': '128.50', 'vat_id': None}
```

The rule "nearest token to the right on the same line" handles the common case, and returns nothing for a field that is absent rather than guessing. It breaks on forms where values sit below their labels, on tables, and on synonyms ("Amount due" for "Total"); that is where learned models that embed both the text and the box of every token ([Xu et al. 2020](#references)) or a multimodal LLM with a schema ([13.2](../../13-llm-and-agent-engineering/02-structured-output/README.md)) take over.

## Use it

PyTorch's CTC loss is what we trained with. Its value should equal the brute-force sum over all frame paths that collapse to the label, which we can enumerate for a tiny case.

```python
import itertools

torch.manual_seed(0)
T, C = 4, 3                       # 4 frames, symbols {0, 1} plus blank = 2
logp = torch.log_softmax(torch.randn(T, 1, C), -1)
label = [0, 1]

def collapse(path, blank=2):
    out, prev = [], None
    for c in path:
        if c != prev and c != blank:
            out.append(c)
        prev = c
    return out

brute = sum(torch.exp(sum(logp[t, 0, c] for t, c in enumerate(p))) for p in itertools.product(range(C), repeat=T)
            if collapse(p) == label)
ctc = torch.nn.functional.ctc_loss(logp, torch.tensor([label]), torch.tensor([T]), torch.tensor([2]), blank=2,
                                   reduction="sum")
print(f"brute force -log p = {-torch.log(brute).item():.6f}, torch ctc_loss = {ctc.item():.6f}")
```

Expected output:

```text
brute force -log p = 0.885285, torch ctc_loss = 0.885285
```

For real documents, Tesseract (through the `pytesseract` wrapper) and deep-learning toolkits such as docTR and PaddleOCR provide detection, recognition and layout analysis, and return words with boxes and confidences. A sketch, not run here because it needs the Tesseract binary:

```python
# no-run
import pytesseract
from PIL import Image
data = pytesseract.image_to_data(Image.open("invoice.png"), output_type=pytesseract.Output.DICT)
tokens = [{"text": t, "x": x, "y": y} for t, x, y, conf in zip(data["text"], data["left"], data["top"], data["conf"])
          if t.strip() and float(conf) > 60]
```

The token list it produces is exactly the input of `extract_fields`.

## Common mistakes

- **Skipping deskew and binarisation.** A few degrees of skew breaks line segmentation; uneven lighting breaks thresholding. Normalise the page before anything else.
- **Reading columns as rows.** Sorting text by its y coordinate interleaves columns. Use a layout step (XY-cut, a layout model, or the engine's block structure) and check reading order on multi-column samples.
- **Measuring accuracy per glyph.** A 98 percent glyph classifier read only 59 percent of clean lines right. Report CER and whole-field accuracy on the units your users care about.
- **Trusting OCR output as exact.** "O" and "0", "l" and "1", "S" and "5" swap. Validate extracted fields (dates parse, totals equal the sum of the lines, IDs match their checksum) before they reach a database.
- **Training CTC with too few frames.** CTC needs at least as many frames as label characters, plus one between repeated characters. If pooling shrinks the width too much, the loss becomes infinite or the model drops characters.

## Summary

- A document pipeline is deskew, layout, line recognition and field extraction; each stage has its own failure.
- Segment-then-classify fails when characters touch: CER 0.11 on clean lines and 0.42 on touching ones, even with a 98 percent glyph classifier.
- A CRNN trained with CTC reads whole lines without character positions in the labels and cut the error rate several times; greedy decoding merges repeats and drops blanks.
- The skew angle maximises the variance of the corrected page's row profile; XY-cut recovers blocks and reading order on Manhattan layouts, where sorting by row interleaves columns.
- Fields come from tokens and boxes: nearest-right-neighbour rules for simple receipts, layout-aware models or multimodal LLMs for the rest, with validation in both cases.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Graves, A., Fernández, S., Gomez, F., Schmidhuber, J. (2006). Connectionist temporal classification: labelling unsegmented sequence data with recurrent neural networks. *ICML 2006*. https://doi.org/10.1145/1143844.1143891
- Shi, B., Bai, X., Yao, C. (2017). An end-to-end trainable neural network for image-based sequence recognition and its application to scene text recognition. *IEEE TPAMI*, 39(11), 2298-2304. https://arxiv.org/abs/1507.05717
- Nagy, G., Seth, S. (1984). Hierarchical representation of optically scanned documents. *Proceedings of the 7th International Conference on Pattern Recognition*, 347-349.
- Smith, R. (2007). An overview of the Tesseract OCR engine. *ICDAR 2007*. https://doi.org/10.1109/ICDAR.2007.4376991
- Xu, Y., Li, M., Cui, L., Huang, S., Wei, F., Zhou, M. (2020). LayoutLM: pre-training of text and layout for document image understanding. *KDD 2020*. https://arxiv.org/abs/1912.13318
- Levenshtein, V. I. (1966). Binary codes capable of correcting deletions, insertions, and reversals. *Soviet Physics Doklady*, 10(8), 707-710.
