# 3.7 Real time: WebSockets and server-sent events

> Track: **Deep** · Time: ~20 min · Prerequisites: [3.1 Anatomy of a production service](../01-anatomy-of-a-production-service/README.md), [3.5 Queues and background jobs](../05-queues-and-background-jobs/README.md)
>
> You will be able to: choose between polling, server-sent events and WebSockets, fan messages out across many server instances with a broker, handle reconnects without losing messages, authenticate and authorise long-lived connections, and operate them behind load balancers.

## Why this matters

Notifications, live dashboards, chat, collaborative editing and AI responses that stream token by token all need the server to push data. Long-lived connections behave differently from request and response: each server holds thousands of them, deploys cut them all at once, load balancers time them out, and a message published on one instance must reach users connected to another. Getting this right is mostly about the plumbing around the protocol.

## The essentials

### Pick the simplest transport that works

| Option | Direction | Good for | Watch out for |
| --- | --- | --- | --- |
| Short polling | Client asks every N seconds | Rare updates, simplest possible | Wasted requests, latency up to N |
| Long polling | Server holds the request until there is news | Old clients, strict proxies | One request per message, more complex server |
| **Server-sent events (SSE)** | Server to client over plain HTTP | Notifications, feeds, progress, LLM token streams | One direction only; client sends via normal requests |
| **WebSocket** (RFC 6455) | Both ways, one upgraded connection | Chat, collaboration, games, high-frequency two-way messages | Own framing and auth, harder through some proxies |
| WebTransport | Both ways over HTTP/3 | Low-latency, unreliable streams | Newer; check browser and server support |

SSE is underrated: it is plain HTTP, works with HTTP/2 multiplexing, has automatic reconnect with `Last-Event-ID` built into browsers, and passes through most infrastructure. Choose WebSockets when the client sends frequent messages too.

### Fan-out across instances

```mermaid
flowchart LR
  subgraph Clients
    A[Alice browser]:::client
    B[Bob phone]:::client
  end
  LB["Load balancer<br/>long idle timeout"]:::infra
  A -->|"WebSocket"| LB
  B -->|"SSE"| LB
  LB -->|"connection 1"| G1[Gateway instance 1<br/>holds Alice]:::service
  LB -->|"connection 2"| G2[Gateway instance 2<br/>holds Bob]:::service
  API[API: Alice sends message]:::service -->|"1. store message"| DB[(Messages DB)]:::data
  API -->|"2. publish to channel room:42"| BR[[Broker: Redis pub/sub,<br/>NATS or Kafka]]:::infra
  BR -->|"subscribed to room:42"| G1
  BR -->|"subscribed to room:42"| G2
  G2 -->|"push event id 981"| B
  B -.->|"reconnect with Last-Event-ID 980"| G1
  G1 -.->|"replay missed from DB"| DB
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
```

*Messages are stored first, then published to a broker that every gateway instance listens to; a client that reconnects to a different instance replays what it missed from storage.*

Rules that make it work:

- **Store, then publish.** The database (or a log such as Kafka) is the source of truth; the broker only notifies. Plain Redis pub/sub drops messages when no one is listening, which is fine only because clients can catch up from storage.
- **Every event has an id and a sequence** per channel. Clients send the last id they saw on reconnect; the server replays the gap or tells the client to resync.
- **Separate connection gateways from business logic.** A small gateway tier holds connections and subscribes to channels; APIs and workers publish. Each scales on its own (connections versus CPU).
- **Presence** ("Alice is online") is soft state: heartbeats with a TTL in Redis, not rows you must clean up.

### Authentication and authorisation

Browsers cannot set custom headers on WebSocket or `EventSource` requests, so authenticate with a cookie (and check the `Origin` header against an allow-list to stop cross-site WebSocket hijacking) or a short-lived ticket obtained over a normal authenticated request. Authorise every **subscription**, not just the connection: "may this user join room 42?". Long connections outlive tokens, so re-check on a timer or close connections when a session is revoked.

### Operating long-lived connections

- **Timeouts.** Load balancers and proxies close idle connections (often 60 seconds by default). Send heartbeats (WebSocket ping/pong or an SSE comment line) more often than the shortest idle timeout, and raise idle timeouts where you can.
- **Deploys.** Draining a gateway drops all its connections. Stagger rollouts, send a "reconnect soon" message with jitter, and let clients reconnect with exponential backoff and jitter so they do not stampede the next instance.
- **Capacity.** Plan by concurrent connections and memory per connection, not requests per second. Raise file descriptor limits ([1.2](../../01-foundations/02-linux-for-backend-engineers/README.md)).
- **Backpressure.** A slow client must not grow server memory forever: bound each connection's send buffer and drop or disconnect slow consumers.
- **Buffering proxies.** For SSE, disable response buffering in proxies (for example `X-Accel-Buffering: no` for NGINX) and compression that waits for full responses.
- **Managed options.** Services such as AWS API Gateway WebSockets, Azure Web PubSub, Pusher, Ably or Supabase Realtime run the connection tier for you.

## In practice

An SSE endpoint with replay and heartbeats (Node.js, Express):

```js
app.get("/events", requireSession, async (req, res) => {
  const room = req.query.room;
  if (!(await canJoin(req.user, room))) return res.sendStatus(403);

  res.set({ "Content-Type": "text/event-stream", "Cache-Control": "no-cache",
            "Connection": "keep-alive", "X-Accel-Buffering": "no" });
  res.flushHeaders();

  const send = (e) => res.write(`id: ${e.id}\nevent: ${e.type}\ndata: ${JSON.stringify(e.data)}\n\n`);
  const lastId = Number(req.get("Last-Event-ID") || 0);
  for (const e of await messages.since(room, lastId, 500)) send(e);   // replay the gap

  const unsubscribe = broker.subscribe(`room:${room}`, send);
  const heartbeat = setInterval(() => res.write(": ping\n\n"), 20_000);
  req.on("close", () => { clearInterval(heartbeat); unsubscribe(); });
});
```

In the browser, `new EventSource("/events?room=42", { withCredentials: true })` reconnects on its own and sends `Last-Event-ID`.

## Production checklist

- [ ] The simplest transport that meets the need is chosen (SSE before WebSockets for one-way push).
- [ ] Messages are stored before publish; events carry ids; clients replay gaps on reconnect.
- [ ] Gateways subscribe to a broker so any instance can reach any user.
- [ ] Connections are authenticated, `Origin` is checked, and each subscription is authorised.
- [ ] Heartbeats beat every idle timeout; clients reconnect with backoff and jitter.
- [ ] Send buffers are bounded; dashboards show connections, reconnect rate and delivery lag.

## Common mistakes

- **Broker as source of truth.** Pub/sub messages sent while a client reconnects are lost for good.
- **Authorising only the handshake.** A user removed from a room keeps receiving its messages.
- **Thundering reconnects.** A deploy drops 50,000 connections and they all reconnect in the same second.
- **Default proxy timeouts.** Connections die every 60 seconds and clients look flaky.
- **WebSockets for one-way notifications.** You take on framing, auth and proxy trouble that SSE avoids.

## Summary

- Prefer SSE for server-to-client streams; use WebSockets for frequent two-way messages.
- Store, then publish through a broker; give events ids so clients can replay after reconnect.
- Authenticate connections, check `Origin`, and authorise every subscription.
- Operate for long connections: heartbeats, idle timeouts, staggered drains, backoff with jitter, bounded buffers.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Ilya Grigorik, [*High Performance Browser Networking*](https://hpbn.co/) (O'Reilly, 2013, free online). Chapters on WebSocket and server-sent events.
- Slack Engineering, [Real-time messaging](https://slack.engineering/real-time-messaging/) (2023).
- MDN, [Using server-sent events](https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events/Using_server-sent_events).

### Watch

- [Scaling Slack](https://www.infoq.com/presentations/slack-scalability-2018/) (QCon San Francisco 2018, InfoQ).

### Reference

- [RFC 6455: The WebSocket Protocol](https://datatracker.ietf.org/doc/html/rfc6455).
- WHATWG HTML Standard, [Server-sent events](https://html.spec.whatwg.org/multipage/server-sent-events.html).
- OWASP, [WebSocket Security Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/WebSocket_Security_Cheat_Sheet.html).
