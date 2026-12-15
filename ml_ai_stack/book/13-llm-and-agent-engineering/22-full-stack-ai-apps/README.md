# 13.22 Full-stack AI apps

> Track: **Core** · Time: ~60 min · Prerequisites: [13.18 AI application architecture and observability](../18-ai-application-architecture-and-observability/README.md), [13.20 The AI engineering toolbox](../20-the-ai-engineering-toolbox/README.md)
>
> You will be able to: lay out the browser, server and model of an AI product so that keys stay secret, stream tokens to the browser with Server-Sent Events and parse them correctly, stop generation when the user leaves, and limit each user's request rate.

**Origin.** Server-Sent Events were specified by the WHATWG as part of HTML5 (the `EventSource` interface) and are now in the HTML Living Standard ([WHATWG](#references)). Most hosted LLM APIs stream their output in this format, so the same few rules apply from the model to your server and from your server to the browser. The token bucket algorithm comes from network traffic shaping ([Turner 1986](#references)).

## Why this matters

A demo calls the model from a notebook. A product has a browser on one side and a paid API on the other, and three things go wrong when the middle is improvised. The API key leaks because it was put in front-end code. The page shows a spinner for eight seconds because nothing is streamed, so users leave, and the server keeps generating (and paying for) answers nobody will read. And one user with a script runs up the monthly bill in an afternoon. Each of these has a short, standard fix.

## Intuition

```mermaid
flowchart LR
  B([Browser UI]):::client -->|"POST /api/chat (session cookie)"| S[Your server route]:::service
  S -->|"check session, rate limit, budget"| RL[(Rate limit and usage store)]:::data
  S -->|"stream request (API key)"| M[Model provider]:::infra
  M -->|"SSE: token, token, ..."| S
  S -->|"SSE: token, token, done"| B
  B -.->|"user closes tab: connection drops"| S
  S -.->|"stop generation"| M
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
```

*The browser never sees the API key; the server checks who is asking, relays tokens as they arrive, and stops the model when the browser goes away.*

The rules in plain words:

1. **The key lives on the server.** The browser talks to your route; only your route talks to the model.
2. **Stream.** Show the first words after a few hundred milliseconds instead of the whole answer after several seconds. Perceived speed is time to first token.
3. **Cancel.** When the client disconnects, stop reading from the model so it stops generating.
4. **Limit.** Every request is attached to a user; each user gets a rate and a token budget.
5. **Persist.** Save the conversation and the final answer on the server, not only in the browser, so a reload does not lose it and so you can evaluate it later ([13.19](../19-user-feedback/README.md)).

In a JavaScript stack these map onto a framework's server routes, for example Next.js route handlers, often with a helper library such as the Vercel AI SDK that does the streaming plumbing. In Python, FastAPI's `StreamingResponse` plays the same role. The rules do not change with the framework.

## The idea, precisely

**Server-Sent Events.** A response with `Content-Type: text/event-stream` stays open and carries a sequence of events. Each event is a few lines of `field: value`, ended by a blank line:

```text
id: 7
event: token
data: {"delta": " hello"}

```

- `data` may appear several times; the lines are joined with newlines. A value that contains a newline is therefore sent as several `data` lines.
- `event` names the type (default `message`); `id` lets a reconnecting client send `Last-Event-ID` so the server can resume.
- A line starting with `:` is a comment, often sent every few seconds to keep proxies from closing an idle connection.

Network chunks do not respect event boundaries: one read can hold half an event, or three. A correct client buffers until it sees the blank line.

SSE is one-way (server to client) over plain HTTP, which is all a chat answer needs. WebSockets are two-way and fit voice or collaborative editing ([13.21](../21-multimodal-applications/README.md)).

**Token bucket.** Each user has a bucket of capacity C that refills at r tokens per second. A request costs one token (or more for an expensive model). It is allowed if the bucket has enough; otherwise it gets HTTP 429. Bursts of up to C pass; the long-run rate cannot exceed r.

## Build it

The code is in [`src/ai_streaming.py`](src/ai_streaming.py).

### Step 1: encode events

```python
import json
from ai_streaming import SSEParser, TokenBucket, fake_llm_tokens, sse_encode, stream_answer

print(repr(sse_encode('{"delta": " hi"}', event="token", event_id="3")))
print(repr(sse_encode("line one\nline two")))
```

Expected output:

```text
'id: 3\nevent: token\ndata: {"delta": " hi"}\n\n'
'data: line one\ndata: line two\n\n'
```

### Step 2: parse a stream that arrives in awkward pieces

We stream an answer, glue the events into one string, and cut it into 7-character chunks: most chunks end in the middle of a line.

```python
result = stream_answer(fake_llm_tokens("Your order ships on Friday."), is_disconnected=lambda: False)
wire = "".join(result.events)
chunks = [wire[i:i + 7] for i in range(0, len(wire), 7)]

parser = SSEParser()
events = [ev for chunk in chunks for ev in parser.feed(chunk)]
text = "".join(json.loads(ev["data"])["delta"] for ev in events if ev["event"] == "token")
print(len(chunks), "chunks ->", len(events), "events")
print(text)
print(events[-1]["event"], events[-1]["data"], "| last id:", parser.last_event_id)
```

Expected output:

```text
39 chunks -> 6 events
Your order ships on Friday.
done {"output_tokens": 5} | last id: 4
```

A client that split on each chunk, or on each newline, would have shown garbage. Buffer to the blank line.

### Step 3: stop paying when the user leaves

The browser tab closes after the third token. The server checks the connection before each token and stops.

```python
calls = {"n": 0}
def disconnected_after_three():
    calls["n"] += 1
    return calls["n"] > 3

long_answer = fake_llm_tokens("word " * 400)
res = stream_answer(long_answer, is_disconnected=disconnected_after_three)
print("cancelled:", res.cancelled, "| tokens generated:", res.tokens_generated, "of 401")
```

Expected output:

```text
cancelled: True | tokens generated: 3 of 401
```

Without the check, the server would generate all 401 tokens for nobody. In a real server, breaking out of the loop also closes the stream to the provider, which stops generation and billing.

### Step 4: rate-limit each user

A bucket of 5 requests that refills one request every 2 seconds. One user fires 8 requests in the same second, then waits 4 seconds.

```python
limits = TokenBucket(capacity=5, rate=0.5)
burst = [limits.allow("user-1", now=0.0) for _ in range(8)]
print(burst)
print("after 4 s:", [limits.allow("user-1", now=4.0) for _ in range(3)])
print("another user:", limits.allow("user-2", now=0.0))
```

Expected output:

```text
[True, True, True, True, True, False, False, False]
after 4 s: [True, True, False]
another user: True
```

The first five pass (the burst), the rest get 429. Four seconds refill two requests. Other users are unaffected.

## Use it

The same route in Python with FastAPI. Optional: FastAPI is not one of the book's dependencies, and the model call needs a key.

```python
# no-run: needs `pip install fastapi uvicorn anthropic`
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
import anthropic, json, time

app, client, limits = FastAPI(), anthropic.AsyncAnthropic(), TokenBucket(capacity=5, rate=0.5)

@app.post("/api/chat")
async def chat(request: Request):
    user = request.state.user_id                       # set by your auth middleware
    if not limits.allow(user, now=time.monotonic()):
        raise HTTPException(429, "Too many requests")
    body = await request.json()

    async def events():
        async with client.messages.stream(model="claude-sonnet-5-5", max_tokens=800,
                                          messages=body["messages"]) as stream:
            async for text in stream.text_stream:
                if await request.is_disconnected():
                    break                              # leaving the block closes the provider stream
                yield sse_encode(json.dumps({"delta": text}), event="token")
        yield sse_encode("{}", event="done")

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
```

`X-Accel-Buffering: no` tells an nginx proxy not to buffer the stream; without it, tokens arrive in one lump at the end.

## Common mistakes

- **Putting the API key in front-end code or a public environment variable.** Anyone can read it from the browser. Keys stay on the server.
- **Parsing the stream by network chunk.** Events split across reads; buffer until the blank line.
- **Generating after the client left.** Check for disconnection and close the provider stream; otherwise abandoned requests still cost money.
- **A proxy that buffers responses.** Streams look broken only in production. Disable buffering for the route and send a comment line every 15 to 30 seconds to keep idle connections open.
- **Rate-limiting by IP only.** Users behind one office NAT share a limit, and an attacker rotates IPs. Limit by account, with a daily token budget as well as a request rate.

## Summary

- Browser to your server to the model; the key never leaves the server.
- Stream with SSE: `field: value` lines, a blank line ends an event, `data` lines join with newlines, `id` enables resume.
- Parsers buffer across network chunks.
- Stop generating when the client disconnects.
- Limit each user with a token bucket (burst C, rate r) and a token budget; persist conversations server-side.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- WHATWG. *HTML Living Standard, section 9.2: Server-sent events*. https://html.spec.whatwg.org/multipage/server-sent-events.html
- MDN Web Docs. *Using server-sent events*. https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events/Using_server-sent_events
- Turner, J. S. (1986). New directions in communications (or which way to the information age?). *IEEE Communications Magazine*, 24(10), 8–15.
- Anthropic. *Streaming messages*. https://docs.anthropic.com/en/docs/build-with-claude/streaming
- FastAPI. *Custom response: StreamingResponse*. https://fastapi.tiangolo.com/advanced/custom-response/
- Vercel. *AI SDK documentation*. https://ai-sdk.dev/docs
