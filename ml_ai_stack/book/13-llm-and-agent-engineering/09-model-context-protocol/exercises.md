# Exercises: 13.9 The Model Context Protocol

Solutions are in [`solutions/mcp_solutions.py`](solutions/mcp_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: read the wire.** Write `classify_message(msg)` that returns `"request"`, `"notification"`, `"result"`, `"error"` or `"invalid"` for a decoded JSON-RPC 2.0 message. A response with both `result` and `error`, or with neither, is invalid.
2. **Medium: pagination.** `tools/list` and `resources/list` may return a `nextCursor`; the client passes it back as `params.cursor` to get the next page. Write `paginate(items, cursor, page_size)` returning `(page, next_cursor)`, with `next_cursor = None` on the last page. The cursor must be an opaque string (the client must not need to understand it). Show that walking all pages returns every item exactly once.
3. **Medium: add a tool.** Write `register_temperature_tool(server)` that adds a `celsius_to_fahrenheit` tool with a proper `inputSchema` to an `MCPServer`. Call it through `server.handle` with 100 and with a string, and explain why the second call returns a result with `isError: true` rather than a JSON-RPC error.
4. **Hard: JSON-RPC batches.** The base JSON-RPC 2.0 spec allows an array of requests. Write `handle_batch(server, payload)` that follows the spec's rules exactly: an empty array yields a single Invalid Request error; notifications in the batch produce no reply; a batch of only notifications produces no output at all. Then say why a modern MCP client should not send batches.
5. **Written: choose a transport.** Your team wants one MCP server that exposes the company ticket system to everyone's IDE. Another wants a server that greps the user's local repository. Which transport fits each, and why?
