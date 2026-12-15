# Exercises: 3.7 Real time: WebSockets and server-sent events

1. **Easy: SSE notifications.** Add an SSE endpoint that pushes order status changes to the owner of the order, with heartbeats and authorisation.
2. **Medium: two instances.** Run two API instances behind a load balancer with Redis pub/sub, and prove a message published on one reaches a client connected to the other.
3. **Medium: no lost messages.** Kill the instance a client is connected to while messages are being sent. Implement replay with event ids so the client misses nothing.
4. **Hard: deploy storm.** Hold 10,000 connections with a load tool, restart all instances, and measure reconnect time and error rate with and without backoff and jitter.
