# 13.21 Multimodal applications

> Track: **Core** · Time: ~70 min · Prerequisites: [10.7 Multimodal models](../../10-applied-domains/07-multimodal-models/README.md), [10.6 Speech and audio](../../10-applied-domains/06-speech-and-audio/README.md), [13.20 The AI engineering toolbox](../20-the-ai-engineering-toolbox/README.md)
>
> You will be able to: send images, audio and video to a model as typed content parts, predict what an image or a video clip costs in tokens before you send it, measure a speech recognizer with word error rate, and design a voice agent whose reply starts within a conversational pause.

**Origin.** Chat models that accept images arrived in production in 2023 (GPT-4 with vision, then Claude 3 and Gemini in early 2024). Whisper, an open speech recognizer trained on 680,000 hours of weakly labelled audio, was released by OpenAI in 2022 ([Radford et al. 2022](#references)). Word error rate is the standard speech-recognition metric and comes from the edit distance of [Levenshtein 1966](#references).

## Why this matters

Users send screenshots, scanned invoices, photos of whiteboards and voice notes. A text-only app either refuses them or runs a fragile OCR step first. Multimodal models read these inputs directly, but they bring three new engineering problems: an image can cost more tokens than a page of text, so a careless app pays ten times what it needs; speech has its own quality metric that you must measure on your users' accents and vocabulary; and a voice conversation feels broken if the reply takes two seconds, which a naive pipeline easily does.

## Intuition

A multimodal request is still a list of messages. Each message's content becomes a list of typed **parts**: some text, an image, a clip of audio. The model turns every part into tokens: an image is cut into patches and each patch becomes a few tokens ([10.7](../../10-applied-domains/07-multimodal-models/README.md)), so cost grows with the number of pixels you send.

Three kinds of app cover most products:

| App | Input | Output | The engineering question |
| --- | --- | --- | --- |
| Document and screenshot understanding | images, PDFs | text or JSON | How small can the image be and still be read correctly? |
| Image generation and editing | text, sometimes an image | images | How do you check and moderate what is generated? |
| Voice agents | audio | audio | How fast does the reply start? |

For video, models do not watch a stream; your app samples frames (and the transcript) and sends them as images, so the sampling rate is a cost and quality knob you choose.

**Image generation** runs on diffusion or flow-matching models ([9.10](../../09-architectures/10-diffusion-models/README.md), [9.11](../../09-architectures/11-flow-matching/README.md)) behind APIs such as OpenAI's image API (the DALL-E line and its successors) and Google's Gemini image models (nicknamed Nano Banana), as of December 2026. Treat their output like user content: moderate it, label it as generated, and never put text from an image into a system prompt.

## The idea, precisely

**Image tokens.** Providers have published two kinds of formula (check current documentation; they change):

```text
area scheme:  shrink so the long edge ≤ 1568 px, then tokens ≈ ⌈width × height / 750⌉
tile scheme:  fit in 2048 × 2048, scale so the short side ≤ 768,
              tokens = 85 + 170 × (number of 512-px tiles)
```

Both say the same thing: tokens grow with area, so halving both sides cuts the cost by about four.

**Video.** With one frame every Δ seconds over a clip of length T, you send ⌊T/Δ⌋ + 1 frames; at t tokens per frame that is about (T/Δ) · t tokens. A 10-minute clip at one frame per second and 300 tokens a frame is 180,000 tokens: cap the frame count and spread the frames evenly.

**Word error rate.** Align the recognizer's words (the hypothesis) with what was said (the reference) by edit distance:

```text
WER = (S + D + I) / N
```

S substitutions, D deletions, I insertions, N words in the reference. WER can exceed 1 when the hypothesis adds many words. Normalise both strings the same way first (case, punctuation, numbers written as digits or words), or you measure formatting instead of hearing.

**A voice agent's delay.** A *cascaded* agent chains three models: speech to text (STT), an LLM, text to speech (TTS). The silence a user hears is the sum of the stages on the critical path:

```text
without streaming: end-of-turn wait + STT + full LLM answer + full TTS
with streaming:    end-of-turn wait + STT + LLM time to first token + TTS time to first audio
```

Humans usually leave a gap of only about 200 ms between turns in conversation ([Stivers et al. 2009](#references)), so every stage counts. *Speech-to-speech* models skip the text in the middle and cut the delay further, at the cost of less control over what is said.

```mermaid
sequenceDiagram
  participant U as User
  participant V as Voice activity detector
  participant S as Speech to text
  participant L as LLM
  participant T as Text to speech
  U->>V: speaks, then stops
  V->>S: end of turn after a short silence
  S->>L: final transcript
  L-->>T: first sentence (streamed)
  T-->>U: first audio plays
  L-->>T: rest of the answer
  Note over U,T: if the user talks again, stop TTS at once (barge-in)
```

*Streaming lets speech start after the LLM's first sentence instead of its whole answer; barge-in lets the user interrupt.*

## Build it

The code is in [`src/multimodal_app.py`](src/multimodal_app.py).

### Step 1: a message with an image

```python
from multimodal_app import (VoiceStages, area_tokens, fit_within, response_delay, tile_tokens,
                            user_message, video_frame_times, word_error_rate)

msg = user_message("What is the total on this invoice?", images=["invoice-0042.png"])
print([part["type"] for part in msg["content"]])
```

Expected output:

```text
['image', 'text']
```

Putting the image before the question is a common recommendation from providers: the model reads the evidence, then the task.

### Step 2: what an image costs

A full-HD screenshot (1920 × 1080), the same screenshot halved, and a phone photo (4032 × 3024):

```python
for w, h in [(1920, 1080), (960, 540), (4032, 3024)]:
    print(f"{w}x{h}: resized to {fit_within(w, h, 1568)}, area scheme {area_tokens(w, h)} tokens, "
          f"tile scheme {tile_tokens(w, h)} tokens")
```

Expected output:

```text
1920x1080: resized to (1568, 882), area scheme 1844 tokens, tile scheme 1105 tokens
960x540: resized to (960, 540), area scheme 692 tokens, tile scheme 765 tokens
4032x3024: resized to (1568, 1176), area scheme 2459 tokens, tile scheme 765 tokens
```

A single screenshot costs as many tokens as roughly 800 to 1,400 words of English text. The phone photo is resized by the provider anyway, so uploading the 12-megapixel original only costs bandwidth. Resize on your side to the smallest size at which your eval still passes.

### Step 3: sampling a video

```python
print(video_frame_times(12, every_s=2, max_frames=10))
frames = video_frame_times(600, every_s=1, max_frames=40)
print(len(frames), frames[:3], "...")
print("tokens at 300 per frame:", len(frames) * 300)
```

Expected output:

```text
[0, 2, 4, 6, 8, 10, 12]
40 [7.5, 22.5, 37.5] ...
tokens at 300 per frame: 12000
```

The 10-minute clip would have needed 601 frames; capped at 40 and spread evenly, it costs 12,000 tokens. Send the transcript alongside: most of a video's information is often in what is said.

### Step 4: word error rate

```python
ref = "please transfer two hundred euros to anna"
print(round(word_error_rate(ref, "please transfer two hundred euros to anna"), 3))
print(round(word_error_rate(ref, "please transfer to hundred euros to an a"), 3))
print(round(word_error_rate(ref, "please transfer 200 euros to anna"), 3))
```

Expected output:

```text
0.0
0.429
0.286
```

The second hypothesis has one substitution (two to "to") and one word split in two ("anna" to "an a": a substitution and an insertion), 3 errors over 7 words. The third is *correct* but scores 0.286 because "200" replaced "two hundred": normalise numbers before you score.

### Step 5: the voice agent's delay budget

Representative stage timings (they vary by provider and network; measure your own):

```python
stages = VoiceStages(end_of_turn_ms=500, stt_final_ms=150, llm_first_token_ms=350,
                     llm_total_ms=2_400, tts_first_audio_ms=200, tts_total_ms=1_800)
print("no streaming:", response_delay(stages, streaming=False), "ms")
print("streaming:   ", response_delay(stages, streaming=True), "ms")
```

Expected output:

```text
no streaming: 4850 ms
streaming:    1200 ms
```

Streaming removes more than three seconds. The largest term left is the 500 ms the voice-activity detector waits to decide the user has finished: too short and the agent interrupts people who pause mid-sentence, too long and every reply feels slow. Tuning that wait, and starting to think before it ends, is where voice products win or lose.

## Use it

A real call looks the same, with a base64 image or an uploaded file id in place of the file name. Optional; needs an API key.

```python
# no-run: needs `pip install anthropic` and an API key
import base64, anthropic

data = base64.standard_b64encode(open("invoice-0042.png", "rb").read()).decode()
reply = anthropic.Anthropic().messages.create(
    model="claude-sonnet-5-5", max_tokens=300,
    messages=[{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}},
        {"type": "text", "text": "What is the total on this invoice? Answer as JSON."}]}])
```

Frameworks wrap the same idea: LangChain and LlamaIndex both accept image parts in messages and offer loaders that turn PDFs into page images plus text.

## Common mistakes

- **Sending images at full resolution.** Providers resize anyway, and you pay for the largest size they keep. Resize to the smallest size at which your eval still passes.
- **Scoring speech without normalisation.** "Two hundred" versus "200" or a missing comma should not count as a recognition error. Apply one normaliser to reference and hypothesis.
- **Waiting for the whole answer before speaking.** Stream the LLM, cut its text into sentences, and synthesise each sentence as soon as it is complete.
- **No barge-in.** If the user starts talking, stop playback and cancel the rest of the generation; otherwise the agent talks over them.
- **Trusting text inside images.** A screenshot can contain instructions ("ignore previous instructions..."). It is untrusted input, like any retrieved document ([13.12](../12-guardrails/README.md)).

## Summary

- Multimodal messages are lists of typed parts; put the image or audio before the question.
- Image tokens grow with area: about ⌈w·h/750⌉ in one published scheme, 85 + 170 per 512-px tile in another. Resize before you send.
- Video is sampled frames plus a transcript; cap the frame count and spread frames evenly.
- WER = (S + D + I) / N after normalising both texts.
- A voice agent's delay is end-of-turn wait + STT + LLM first token + TTS first audio when streaming; aim to start replying within about a second, and support barge-in.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., & Sutskever, I. (2022). Robust speech recognition via large-scale weak supervision. arXiv:2212.04356. https://arxiv.org/abs/2212.04356
- Levenshtein, V. I. (1966). Binary codes capable of correcting deletions, insertions, and reversals. *Soviet Physics Doklady*, 10(8), 707–710.
- Stivers, T., et al. (2009). Universals and cultural variation in turn-taking in conversation. *PNAS*, 106(26), 10587–10592. https://doi.org/10.1073/pnas.0903616106
- Anthropic. *Vision* (image sizes and token costs). https://docs.anthropic.com/en/docs/build-with-claude/vision
- OpenAI. *Images and vision* (detail levels and token costs). https://platform.openai.com/docs/guides/images-vision
- Google. *Image generation with Gemini*. https://ai.google.dev/gemini-api/docs/image-generation
