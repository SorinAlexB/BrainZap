# Exercises: 13.2 Accounts, organisations and roles

1. **Easy: model it.** Implement users, organisations, memberships and invitations for the orders SaaS with a migration, and enforce "at least one owner".
2. **Medium: permissions.** Replace role checks with permission checks mapped in one place, and write a table-driven test of who can do what for every role.
3. **Medium: audit log.** Record logins, invitations, role changes and exports in a per-organisation audit log, and add an admin page to search and export it.
4. **Hard: SSO and SCIM.** Using Keycloak as a test identity provider, add OIDC SSO for one organisation and SCIM deactivation that revokes sessions and API keys. Prove a deactivated user's key stops working within a second.
