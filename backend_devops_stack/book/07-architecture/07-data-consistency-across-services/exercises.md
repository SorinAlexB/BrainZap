# Exercises: 8.7 Data consistency across services: outbox, sagas, CDC

1. **Easy: find dual writes.** Search the orders service for every place that writes to the database and also sends a message, calls another service or sends an email in the same request. List them with what happens on a crash between the two.
2. **Medium: an outbox.** Implement an outbox table and a polling relay that publishes to a broker (RabbitMQ, Kafka or Redpanda). Kill the relay at random while creating orders and verify every order's event is published at least once.
3. **Medium: a saga on paper.** Design the saga for "cancel order after payment": steps, compensations, the point of no return, and the visible states. What happens if the refund API is down for two hours?
4. **Hard: CDC.** Run PostgreSQL, Kafka and Debezium with the outbox event router. Remove the polling relay and publish outbox rows through CDC. Measure publish lag and show ordering per aggregate.
