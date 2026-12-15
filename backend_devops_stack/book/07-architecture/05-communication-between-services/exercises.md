# Exercises: 8.4 Communication between services

1. **Easy: classify.** For each interaction in an online shop (show product page, place order, reserve stock, send confirmation email, update recommendations, refund), choose synchronous or asynchronous and command or event, with one sentence of reasoning.
2. **Medium: event schema.** Write a JSON Schema (or Protobuf) for `OrderPlaced.v1` with a CloudEvents envelope. Add a compatibility check to CI that fails on a breaking change, and test it with one compatible and one incompatible change.
3. **Medium: break the chain.** The order service calls catalogue synchronously for product names on every order view. Replace it with a local read model fed by `ProductUpdated` events. What happens to order views when catalogue is down now?
4. **Hard: orchestrate.** Implement "place order" as a workflow (with Temporal, or a state machine table in the orders database) with steps reserve stock, capture payment, create shipment. Make the state of any order queryable, and kill the worker mid-flow to show it resumes.
