# 12.2 Tokenization and byte-pair encoding

> Track: **Core** · Time: ~70 min · Prerequisites: [12.1 Language modeling](../01-language-modeling/README.md), [1.2 Core data structures](../../01-cs-foundations/02-data-structures/README.md)
>
> You will be able to: explain why LLMs read subword tokens, train a byte-level BPE tokenizer from scratch, encode and decode any string with it, and predict where a tokenizer will be wasteful.

**Origin.** Byte-pair encoding began as a data-compression algorithm: repeatedly replace the most frequent pair of adjacent bytes with a new unused byte ([Gage 1994](#references)). Sennrich, Haddow and Birch reused it in 2016 to build subword vocabularies for neural machine translation ([Sennrich et al. 2016](#references)). GPT-2 ran BPE on raw UTF-8 bytes instead of characters, so that any text can be encoded with no "unknown" token ([Radford et al. 2019](#references)); most GPT-style models since use some form of byte-level BPE.

## Why this matters

A model never sees text, only token ids. The tokenizer decides how long a context window really is, what an API call costs (prices are per token), and what the model can easily "see": a model that reads " strawberry" as one or two tokens never looks at its letters, which is one reason LLMs are bad at counting characters. A tokenizer trained mostly on English splits other languages into many more pieces, so the same sentence costs more and fits less context. You will meet these effects in every later chapter; here you build the thing that causes them.

## Intuition

Three ways to cut "the unhappiest" into units:

| Unit | Pieces | Vocabulary needed | Problem |
| --- | --- | --- | --- |
| characters (or bytes) | t, h, e, ␣, u, n, ... | about 100 characters (256 bytes) | sequences are long, so the model's context fills fast |
| words | the, unhappiest | hundreds of thousands, and still incomplete | rare and new words become "unknown" |
| subwords | the, ␣un, happ, iest | a chosen size, e.g. 50,000 | none of the above, at the cost of a learned split |

BPE learns the subword vocabulary from data with one rule: **start from single bytes and keep gluing the most frequent adjacent pair into a new token.** On English text the first merges are things like "t" + "h", then "th" + "e". After thousands of merges, common words are single tokens and rare words are a few pieces. Because the 256 single bytes are never removed, anything, including emoji and scripts the tokenizer never saw, can still be written, just in more tokens.

## The idea, precisely

**Bytes.** Text is first encoded to UTF-8: each character becomes 1 to 4 bytes (ASCII letters 1, "é" 2, most Chinese characters 3, most emoji 4). The base vocabulary is the 256 possible byte values, ids 0 to 255.

**Pre-tokenization.** The text is split into chunks with a regular expression, and merges never cross a chunk boundary. GPT-2's pattern splits off contractions ('s, 't, ...), runs of letters with an optional leading space, runs of digits, runs of other symbols, and whitespace. So " the" (with its space) is a chunk, and "dog." can never become one token. Without this step BPE would waste merges on pairs like "g." that mix a word with punctuation.

**Training** (given text and a target vocabulary size V):

```text
1. chunks ← pre-tokenize(text), each chunk as a list of byte ids, with its count
2. for i = 0, 1, ..., V − 256 − 1:
       count every adjacent pair (a, b) over all chunks, weighted by chunk count
       (a, b) ← the most frequent pair
       new id 256 + i means bytes(a) + bytes(b); record the merge (a, b) → 256 + i
       replace every occurrence of (a, b) in every chunk by 256 + i
```

The output is an **ordered list of merges**. Order matters: merge i may use tokens created by earlier merges.

**Encoding** a new chunk replays the merges: start from its bytes; repeatedly find the adjacent pair whose merge was learned earliest (lowest rank), merge all its occurrences, stop when no adjacent pair is in the merge list. This reproduces exactly the segmentation training would have produced.

**Decoding** maps each id to its byte string, concatenates, and decodes UTF-8. A single token can hold part of a multi-byte character, so decoding one token alone can give invalid UTF-8; decoding the whole sequence is always valid. Round trip: decode(encode(s)) = s for every string s.

**Special tokens** such as `<|endoftext|>` are extra ids added after the merges. They mark boundaries (between documents, or between the parts of a chat) and are inserted by code, never produced by merging. GPT-2's vocabulary is 256 bytes + 50,000 merges + 1 special token = 50,257 ids.

**Cost.** Each merge iteration scans all chunk types, so naive training costs O(merges × total chunk length). Real implementations update pair counts incrementally; the result is the same.

## Build it

The implementation is [`src/bpe_tokenizer.py`](src/bpe_tokenizer.py). We train on the 12.1 Shakespeare text.

### Step 1: bytes and pre-tokenization

```python
from collections import Counter
from bpe_tokenizer import ByteBPE, merge, pair_counts, pretokenize

for s in ["a", "é", "日", "🦊"]:
    print(f"{s!r}: {len(s.encode('utf-8'))} bytes {list(s.encode('utf-8'))}")

sample = "Is't a verdict? We'll have corn at our own price, 1,000 bushels."
chunks = pretokenize(sample)
print(chunks)
assert "".join(chunks) == sample  # chunks cover the text exactly
```

```text
'a': 1 bytes [97]
'é': 2 bytes [195, 169]
'日': 3 bytes [230, 151, 165]
'🦊': 4 bytes [240, 159, 166, 138]
['Is', "'t", ' a', ' verdict', '?', ' We', "'ll", ' have', ' corn', ' at', ' our', ' own', ' price', ',', ' 1', ',', '000', ' bushels', '.']
```

Note how a space attaches to the *start* of the next word, and digits are split from commas.

### Step 2: one merge by hand

Take a toy corpus where "low" appears 5 times, "lower" 2 times and "newest" 6 times (chunks with counts). Count pairs, weighted by chunk count:

```python
toy = Counter({tuple(b"low"): 5, tuple(b"lower"): 2, tuple(b"newest"): 6})
counts = pair_counts(toy)
for (a, b), n in counts.most_common(4):
    print(f"{chr(a)}{chr(b)}: {n}")
best = max(counts, key=lambda p: (counts[p], -p[0], -p[1]))
print("merge", repr(bytes(best).decode()), "-> id 256")
print("newest becomes", merge(tuple(b"newest"), best, 256))
```

```text
we: 8
lo: 7
ow: 7
ne: 6
merge 'we' -> id 256
newest becomes [110, 101, 256, 115, 116]
```

Check the winner by hand: "we" occurs once in "lower" (2 copies) and once in "newest" (6 copies), so 2 + 6 = 8; "lo" and "ow" occur in "low" and "lower", 5 + 2 = 7. After the merge, "newest" is n, e, [we], s, t, five tokens instead of six. The training loop repeats exactly this, recounting pairs after each merge.

### Step 3: train on Shakespeare

```python
text = open("../01-language-modeling/data/tinyshakespeare.txt", encoding="utf-8").read()
split = int(0.9 * len(text))
train_text, val_text = text[:split], text[split:]

tok = ByteBPE().train(train_text, vocab_size=2048, special_tokens=["<|endoftext|>"])
print("vocabulary size:", tok.vocab_size, "| merges:", len(tok.merges))
first = list(tok.merges.values())[:12]
print("first merges:", [tok.vocab[i].decode() for i in first])
longest = sorted(tok.vocab.values(), key=len)[-5:]
print("longest tokens:", [t.decode() for t in longest])
```

```text
vocabulary size: 2048 | merges: 1791
first merges: [' t', 'he', 'ou', ' a', ' s', ' w', 'in', ' m', 're', 'ha', ' the', 'nd']
longest tokens: [' Coriolanus', ' Gloucester', ' yourselves', ' themselves', ' Conspirator']
```

The first merges are frequent letter pairs, many with a leading space (" t", " a"), and " the" appears within the first dozen merges. Later merges build whole frequent words and the names of the speakers in these plays: the vocabulary reflects its training text. The 2,048 ids are 256 bytes + 1,791 merges + 1 special token.

### Step 4: encode, decode, round-trip

```python
line = "To be, or not to be: that is the question."
ids = tok.encode(line)
print(ids)
print(tok.token_strings(ids))
assert tok.decode(ids) == line

doc = "First document.<|endoftext|>Second one."
ids = tok.encode(doc)
print(tok.token_strings(ids))
assert tok.decode(ids) == doc
assert tok.special["<|endoftext|>"] in ids
```

```text
[393, 304, 44, 564, 324, 286, 304, 58, 325, 343, 266, 697, 385, 392, 46]
['To', ' be', ',', ' or', ' not', ' to', ' be', ':', ' that', ' is', ' the', ' qu', 'est', 'ion', '.']
['First', ' do', 'c', 'um', 'ent', '.', '<|endoftext|>', 'Second', ' one', '.']
```

The special token is a single id, 2047, inserted by the encoder whenever it sees the literal string; it is never split.

### Step 5: compression against vocabulary size

Merges are learned greedily, one at a time, so a tokenizer trained with 1,791 merges, cut back to its first k merges, is exactly the tokenizer you would get by training with k merges. That lets us measure several vocabulary sizes from one training run.

```python
def keep_first(tokenizer, k):
    small = ByteBPE()
    for pair, new_id in list(tokenizer.merges.items())[:k]:
        small.merges[pair] = new_id
        small.vocab[new_id] = tokenizer.vocab[new_id]
    return small

print(" vocab   val tokens   chars per token   (vocab = 256 bytes + k merges)")
for k in [0, 256, 768, 1791]:
    small = keep_first(tok, k)
    n_tokens = len(small.encode(val_text))
    print(f"{256 + k:6d}   {n_tokens:10,d}   {len(val_text) / n_tokens:15.2f}")
```

```text
 vocab   val tokens   chars per token   (vocab = 256 bytes + k merges)
   256       29,987              1.00
   512       16,131              1.86
  1024       12,584              2.38
  2047       10,155              2.95
```

With bytes only, Shakespeare (pure ASCII) is one token per character. 256 merges already cut the held-out sequence to 54% of its length, and 1,791 merges to about a third. The same 29,987 characters now occupy about a third as many positions in a model's context window, and the model does fewer steps per character, which is why every modern LLM uses subword tokens. The returns shrink: each new merge is a rarer pair than the last.

### Step 6: text the tokenizer never saw

```python
for s in ["The quick brown fox.", "Der schnelle braune Fuchs.", "敏捷的棕色狐狸。", "naïve café 🦊"]:
    ids = tok.encode(s)
    assert tok.decode(ids) == s
    print(f"{len(s):3d} chars  {len(s.encode('utf-8')):3d} bytes  {len(ids):3d} tokens  {s}")
print(tok.token_strings(tok.encode("café")))
```

```text
 20 chars   20 bytes    8 tokens  The quick brown fox.
 26 chars   26 bytes   13 tokens  Der schnelle braune Fuchs.
  8 chars   24 bytes   24 tokens  敏捷的棕色狐狸。
 12 chars   17 bytes   15 tokens  naïve café 🦊
['c', 'a', 'f', '�', '�']
```

Everything round-trips, because unknown text falls back to bytes. But the cost is uneven. German, which shares the Latin alphabet but few frequent words with Shakespeare, needs about two characters per token. The Chinese sentence gets no merges at all: 8 characters cost 24 tokens, one per UTF-8 byte. The "é" in "café" is split into its two bytes, each of which decodes alone to the replacement character U+FFFD, yet decoding the full sequence restores "é". Production tokenizers are trained on multilingual data to soften this, but some languages still pay more tokens per sentence than English.

## Use it

The tokenizers used by real models are trained the same way on far more text. OpenAI's `tiktoken` library ships GPT-2's tokenizer. It is optional and needs a download of the merge files, so this block does not run in the book:

```python
# no-run
import tiktoken                       # pip install tiktoken
enc = tiktoken.get_encoding("gpt2")
print(enc.n_vocab)                    # 50257 = 256 bytes + 50,000 merges + <|endoftext|>
ids = enc.encode("To be, or not to be: that is the question.")
print([enc.decode([i]) for i in ids]) # one token per common word, with leading spaces
assert enc.decode(ids) == "To be, or not to be: that is the question."
```

How the pieces line up:

| | This chapter | GPT-2 (tiktoken "gpt2") |
| --- | --- | --- |
| base alphabet | 256 bytes | 256 bytes (remapped to printable characters inside the merge file, a detail of the file format) |
| pre-tokenization | GPT-2-like regex with Python `re` | the original regex, which uses Unicode classes `\p{L}`, `\p{N}` from the `regex` package |
| merges | 1,791, learned from about 270 KB of Shakespeare | 50,000, learned for a model trained on WebText, about 40 GB of web text |
| special tokens | `<|endoftext|>` | `<|endoftext|>` |
| encoding | merge by rank, pure Python | merge by rank, in Rust |

Other families you will meet: **WordPiece** (used by BERT, [12.3](../03-encoder-models-bert/README.md)) chooses merges by a likelihood score instead of raw frequency and marks word-internal pieces with "##". **SentencePiece** ([Kudo and Richardson 2018](#references)) treats the input as a raw stream with spaces as a visible symbol "▁", and supports both BPE and the **Unigram** model, which starts from a large vocabulary and prunes it ([Kudo 2018](#references)).

## Common mistakes

- **Counting characters or words instead of tokens.** Context limits and prices are in tokens. Measure with the model's own tokenizer.
- **Mixing tokenizers.** Token ids from one tokenizer are meaningless to a model trained with another. A fine-tuned model must keep the tokenizer of its base model.
- **Decoding token by token for display.** Single tokens can hold half a UTF-8 character. Stream text by decoding growing prefixes, or buffer bytes until they form valid UTF-8.
- **Letting user text create special tokens.** If the encoder turns the literal string "<|endoftext|>" in user input into the special id, a user can inject document or role boundaries. Encode untrusted text with `allow_special=False` (our `encode` defaults to `True` for convenience; tiktoken instead refuses special strings unless you pass `allowed_special`).
- **Forgetting that leading spaces are part of tokens.** " the" and "the" are different ids, so "the" at the start of a line and after a space look different to the model.

## Summary

- Byte-level BPE: start with 256 byte tokens, repeatedly merge the most frequent adjacent pair; the result is an ordered merge list.
- Pre-tokenize with a regex so merges never cross word, number or punctuation boundaries.
- Encode by applying learned merges in rank order; decode by concatenating bytes; every string round-trips and nothing is "unknown".
- More merges mean fewer tokens per text, with diminishing returns; GPT-2 has 50,257 ids.
- Text unlike the training data (other languages, code, emoji) costs more tokens per character.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Gage, P. (1994). A new algorithm for data compression. *The C Users Journal*, 12(2), 23–38.
- Sennrich, R., Haddow, B., Birch, A. (2016). Neural machine translation of rare words with subword units. *ACL 2016*. https://doi.org/10.18653/v1/P16-1162
- Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., Sutskever, I. (2019). Language models are unsupervised multitask learners. OpenAI technical report. https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
- Kudo, T. (2018). Subword regularization: improving neural network translation models with multiple subword candidates. *ACL 2018*. https://doi.org/10.18653/v1/P18-1007
- Kudo, T., Richardson, J. (2018). SentencePiece: a simple and language independent subword tokenizer and detokenizer for neural text processing. *EMNLP 2018 (demo)*. https://doi.org/10.18653/v1/D18-2012
- Raschka, S. (2024). *Build a Large Language Model (From Scratch)*. Manning. Chapter 2.
- Alammar, J., Grootendorst, M. (2024). *Hands-On Large Language Models*. O'Reilly. Chapter 2 (comparing tokenizers).
