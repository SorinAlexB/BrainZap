# Exercises: 3.1 Authentication and authorization

1. **Easy: find the IDOR.** Write a test in which user A creates an order and user B tries to read, update and cancel it. Make all three fail with 403 or 404.
2. **Medium: delegate login.** Run Keycloak (or another open-source OIDC provider) in a container. Protect the orders API with access tokens: validate signature via JWKS, issuer, audience and expiry. Show that a token for another audience is rejected.
3. **Medium: central authorization.** Move every authorization check of the orders service into one policy module with deny-by-default. Add a "support" role that can read but not cancel orders in its own region.
4. **Hard: break your validator.** Craft tokens with `alg: none`, an expired `exp`, a wrong `aud`, and a valid signature from a different key. Confirm each is rejected, and write the cases as tests.
