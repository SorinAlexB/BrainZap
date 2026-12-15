# 13.2 Accounts, organisations and roles

> Track: **Core** · Time: ~20 min · Prerequisites: [13.1 Multi-tenancy and tenant isolation](../01-multi-tenancy/README.md), [6.2 Authentication and authorization](../../06-security/02-authentication-and-authorization/README.md)
>
> You will be able to: model users, organisations, memberships, invitations and roles; implement permission checks that scale from simple roles to resource-level sharing; add enterprise SSO and SCIM provisioning; and handle account lifecycle, support impersonation and audit logs safely.

## Why this matters

Every B2B SaaS grows the same way: one user signs up, invites colleagues, a second team wants separate access, a large customer demands single sign-on and automatic deprovisioning, and security reviews ask who did what. If the first data model was "a user has a company_id and an is_admin flag", each step is a painful migration. A small, correct model from day one avoids that.

## The essentials

### The core model

```mermaid
erDiagram
  USER ||--o{ MEMBERSHIP : has
  ORGANISATION ||--o{ MEMBERSHIP : has
  MEMBERSHIP }o--|| ROLE : grants
  ROLE ||--o{ ROLE_PERMISSION : includes
  ORGANISATION ||--o{ INVITATION : sends
  ORGANISATION ||--o| SSO_CONNECTION : "may require"
  ORGANISATION ||--o{ AUDIT_EVENT : records
  USER {
    uuid id
    string email "verified, unique"
    timestamp deleted_at
  }
  ORGANISATION {
    uuid id "the tenant"
    string name
    string plan
  }
  MEMBERSHIP {
    uuid user_id
    uuid org_id
    string role "owner, admin, member, billing"
  }
  INVITATION {
    string email
    string role
    string token_hash
    timestamp expires_at
  }
```

*A user is a person; an organisation is the tenant; a membership connects them with a role, so one person can belong to several organisations with different rights.*

Key choices:

- **Users are global, organisations are tenants.** The same email can be a member of two customers' organisations (consultants, agencies). The session stores the active organisation, checked against memberships on every request ([13.1](../01-multi-tenancy/README.md)).
- **Roles live on the membership**, not the user.
- **Invitations** carry an email, a role, a hashed single-use token and an expiry; accepting one creates a membership after the user proves they control that email.
- **At least one owner** per organisation, enforced in code; ownership transfer is explicit.
- **Domain capture** (optional): users who sign up with a verified company domain can join or request to join that organisation.

### Permissions: start with roles, grow without rewrites

Check **permissions**, not roles, in code: `can(user, "invoice:refund", org)` rather than `if role == "admin"`. Map roles to permissions in one place. Then you can add a role, or custom roles per organisation for enterprise plans, without touching handlers.

When users need access to individual resources ("share this project with Ana as editor"), role-based access control (RBAC) is not enough. Two common next steps:

- **Attribute-based access control (ABAC)**: policies on attributes ("members can edit documents they created while the document is a draft").
- **Relationship-based access control (ReBAC)**: permissions follow relationships ("editor of folder implies editor of documents in it"), as in Google's Zanzibar paper. OpenFGA, SpiceDB, Permify and policy engines such as Cedar or OPA implement these models as services or libraries.

Whatever the model, keep the decision in one module or service, evaluate it on the server, and test it with tables of "who can do what" ([6.2](../../06-security/02-authentication-and-authorization/README.md)).

### Enterprise identity: SSO and SCIM

```mermaid
sequenceDiagram
  autonumber
  participant U as Employee
  participant App as Your SaaS
  participant IdP as Customer IdP (Okta, Entra ID)
  U->>App: Sign in with work email
  App->>App: Domain acme.com requires SSO
  App->>IdP: Redirect (OIDC or SAML request)
  IdP->>U: Corporate login and MFA
  IdP->>App: Signed assertion or ID token
  App->>App: Verify signature, audience and expiry, then find or create membership
  App-->>U: Session for org Acme
  Note over IdP,App: SCIM: IdP pushes create, update and deactivate user and group changes
  IdP->>App: PATCH /scim/v2/Users/123 active=false
  App->>App: Deactivate membership, revoke sessions and tokens
```

*SSO moves login to the customer's identity provider; SCIM lets the same provider add and remove users automatically, so leavers lose access the moment HR offboards them.*

- **SSO** with SAML 2.0 or OpenID Connect per organisation, with an option to require it for all members.
- **SCIM 2.0** (RFC 7643 and 7644) provisioning endpoints so the customer's identity provider creates, updates and deactivates users and group-to-role mappings.
- Deactivation must revoke sessions, API keys and tokens immediately.
- Many teams buy this layer (WorkOS, Auth0, Clerk, Keycloak and others) rather than maintaining SAML quirks themselves; it is a generic subdomain ([7.4](../../07-architecture/04-domain-driven-design/README.md)).

### Lifecycle, support and audit

- **Email changes** require verifying the new address and notifying the old one.
- **Account deletion and data export** meet privacy law (GDPR and similar): delete or anonymise personal data within a defined time, including in search and analytics, and keep only what the law requires ([6.11](../../06-security/11-compliance-as-code-and-privacy/README.md)).
- **Support impersonation** is powerful: require a reason, time-limit it, show a banner, block dangerous actions (changing passwords, payment details), notify or get consent from the customer where appropriate, and log it.
- **Audit log** per organisation: who did what, to what, when, from where (logins, role changes, invitations, exports, settings, API keys). Append-only, retained per plan, exportable, and visible to the customer's admins.
- **API keys and service accounts** belong to the organisation, carry scoped permissions, are shown once, stored hashed, and can be rotated.

## In practice

A permission check that stays small as the product grows (TypeScript):

```ts
const ROLE_PERMISSIONS: Record<string, readonly string[]> = {
  owner:   ["*"],
  admin:   ["members:invite", "members:remove", "orders:*", "settings:write", "audit:read"],
  member:  ["orders:read", "orders:create"],
  billing: ["billing:*", "orders:read"],
};

function allows(granted: readonly string[], wanted: string): boolean {
  return granted.some(p => p === "*" || p === wanted ||
    (p.endsWith(":*") && wanted.startsWith(p.slice(0, -1))));
}

export async function authorize(session: Session, orgId: string, permission: string) {
  const m = await memberships.find(session.userId, orgId);   // also confirms org belongs to this tenant context
  if (!m || m.deactivatedAt) throw new Forbidden();
  if (!allows(ROLE_PERMISSIONS[m.role] ?? [], permission)) throw new Forbidden();
  await audit.recordIfSensitive(orgId, session.userId, permission);
}

// in a handler
await authorize(session, orgId, "members:invite");
```

## Production checklist

- [ ] Users, organisations and memberships are separate; roles live on memberships.
- [ ] Code checks permissions, mapped from roles in one place; authorization has table-driven tests.
- [ ] Invitations are single-use, hashed, expiring and email-verified.
- [ ] Every organisation keeps at least one owner.
- [ ] SSO (OIDC or SAML) and SCIM are available for enterprise plans; deactivation revokes all sessions and keys.
- [ ] Impersonation is time-limited, reasoned, restricted and logged.
- [ ] A per-organisation audit log covers security-relevant actions and is visible to customer admins.

## Common mistakes

- **`users.company_id` and `is_admin`.** One user can never join two organisations, and roles cannot grow.
- **Checking role names in handlers.** Every new role means editing dozens of files.
- **Authorization only in the UI.** Hiding a button is not a check; the API must refuse.
- **SCIM deactivation that leaves tokens alive.** The leaver's API key keeps working.
- **Silent impersonation.** Support access without logs or limits fails every security review and erodes trust.

## Summary

- Model users, organisations and memberships separately, with roles on memberships.
- Check permissions, not roles; grow to ABAC or ReBAC when resource-level sharing appears.
- Offer SSO and SCIM for enterprise customers and make deactivation immediate and complete.
- Handle account lifecycle, impersonation and audit logs as first-class features.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Yvonne Wilson and Abhishek Hingnikar, *Solving Identity Management in Modern Applications*, 2nd edition (Apress, 2023).
- Ruoming Pang and colleagues, [Zanzibar: Google's Consistent, Global Authorization System](https://research.google/pubs/zanzibar-googles-consistent-global-authorization-system/) (USENIX ATC 2019).
- OWASP, [Authorization Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Authorization_Cheat_Sheet.html).

### Watch

- The [Zanzibar presentation at USENIX ATC 2019](https://www.usenix.org/conference/atc19/presentation/pang), with video and slides.

### Reference

- [SCIM 2.0 protocol, RFC 7644](https://datatracker.ietf.org/doc/html/rfc7644) and [schema, RFC 7643](https://datatracker.ietf.org/doc/html/rfc7643).
- [OpenFGA](https://openfga.dev/), [SpiceDB](https://authzed.com/spicedb), [Cedar](https://www.cedarpolicy.com/).
