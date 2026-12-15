# 13.5 Emails and notifications

> Track: **Deep** · Time: ~20 min · Prerequisites: [3.5 Queues and background jobs](../../03-backend-services/05-queues-and-background-jobs/README.md), [13.2 Accounts, organisations and roles](../02-accounts-organisations-and-roles/README.md)
>
> You will be able to: send transactional email that reaches the inbox, configure SPF, DKIM and DMARC, meet the bulk-sender rules of the large mailbox providers, and build a notification system with channels, preferences, batching and delivery tracking.

## Why this matters

Password resets, invitations, invoices and alerts are how a SaaS reaches people outside the app. If they land in spam, users cannot sign in, invitations are never accepted and invoices go unpaid. Since February 2024 Gmail and Yahoo require authenticated mail, easy unsubscribe and low spam rates from bulk senders (as of December 2026), so getting this right is now mandatory rather than nice to have.

## The essentials

### Authentication: SPF, DKIM, DMARC

| Record | What it proves | Example |
| --- | --- | --- |
| SPF | Which servers may send for the envelope domain | `v=spf1 include:_spf.provider.example -all` |
| DKIM | The message was signed by a key published in the domain's DNS and was not altered | `s1._domainkey` TXT record with a public key |
| DMARC | The visible From domain aligns with SPF or DKIM, and what receivers should do if not | `v=DMARC1; p=quarantine; rua=mailto:dmarc@example.com` |

Start DMARC at `p=none` with reports, fix every legitimate sender, then move to `quarantine` and `reject`. Bulk senders to Gmail and Yahoo need SPF, DKIM and DMARC, one-click unsubscribe (RFC 8058) for marketing mail, and a spam complaint rate kept well below 0.3 percent.

### Separate streams

- **Transactional** (password reset, receipts, alerts): triggered by a user action, must arrive in seconds.
- **Marketing and product updates**: bulk, needs consent and unsubscribe.

Send them from different subdomains or provider streams (for example `mail.example.com` and `news.example.com`) so a marketing complaint spike does not hurt password-reset delivery.

### Notification system design

```mermaid
flowchart LR
  Ev[Domain event:<br/>order shipped, invite sent]:::service -->|"publish"| Q[(Notification queue)]:::data
  Q -->|"consume"| NS[Notification service]:::service
  NS -->|"read preferences,<br/>locale, quiet hours"| Pref[(Preferences per user<br/>and per org)]:::data
  NS -->|"render template"| Tpl[Templates per channel<br/>and locale]:::note
  NS -->|"email"| ESP[Email provider]:::infra
  NS -->|"push"| Push[APNs and FCM]:::infra
  NS -->|"in-app feed"| Feed[(In-app inbox)]:::data
  NS -->|"chat or webhook"| Hook[Slack, Teams, customer webhooks]:::infra
  ESP -->|"delivered, bounced,<br/>complained events"| NS
  NS -->|"hard bounce or complaint"| Sup[(Suppression list)]:::risk
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*Domain events go through one notification service that applies preferences, renders per channel, sends through providers, and feeds bounces and complaints back into a suppression list.*

Design points:

- **Asynchronous**: never send email inside the request; enqueue with an idempotency key so retries do not send twice ([3.5](../../03-backend-services/05-queues-and-background-jobs/README.md)).
- **Preferences**: per user, per category and per channel, with organisation-level defaults; security and billing mail cannot be disabled.
- **Batching and digests**: combine 40 comment notifications into one digest; respect quiet hours and time zones.
- **Feedback loop**: process bounce and complaint webhooks; stop sending to hard-bounced addresses and complainers.
- **Templates**: versioned, localised, tested for dark mode and plain text; never put secrets or full personal data in email.
- **Links**: password reset and magic links are single-use and short-lived ([6.2](../../06-security/02-authentication-and-authorization/README.md)).
- **Build or buy**: providers such as Amazon SES, Postmark, SendGrid or Resend send mail; notification platforms (for example Novu, which is open source) handle preferences, feeds and multi-channel routing.

## In practice

DNS records for a sending subdomain, and a one-click unsubscribe header for bulk mail:

```text
mail.example.com.                 TXT  "v=spf1 include:amazonses.com -all"
s1._domainkey.mail.example.com.   CNAME s1.dkim.provider.example.
_dmarc.example.com.               TXT  "v=DMARC1; p=quarantine; rua=mailto:dmarc-reports@example.com; adkim=s; aspf=r"
```

```text
List-Unsubscribe: <https://example.com/u/abc123>, <mailto:unsubscribe@example.com?subject=abc123>
List-Unsubscribe-Post: List-Unsubscribe=One-Click
```

Then send a test to a seed list, check the authentication results in the received headers (`spf=pass`, `dkim=pass`, `dmarc=pass`), and watch Google Postmaster Tools for spam rate and reputation.

## Production checklist

- [ ] SPF, DKIM and DMARC pass for every sending domain, with DMARC reports monitored.
- [ ] Transactional and marketing mail use separate subdomains or streams.
- [ ] Sending is asynchronous and idempotent, with retries and a dead-letter queue.
- [ ] Bounces and complaints feed a suppression list; complaint rate is monitored.
- [ ] Users control categories and channels; security and billing mail stay on.
- [ ] Bulk mail has one-click unsubscribe and honours it promptly.

## Common mistakes

- **Sending from the app server's IP or a free mailbox.** Mail goes to spam or is rejected.
- **DMARC at `p=reject` on day one.** Legitimate senders such as the billing provider get blocked; ramp up.
- **One stream for everything.** A newsletter complaint spike delays password resets.
- **Ignoring bounces.** Repeated sends to dead addresses ruin sender reputation.
- **Notification spam.** Users mute everything, including the alerts that matter; batch and respect preferences.

## Summary

- Authenticate with SPF, DKIM and DMARC and meet mailbox providers' bulk-sender rules.
- Keep transactional and marketing streams apart.
- A notification service turns events into messages with preferences, templates, batching and feedback loops.
- Send asynchronously and idempotently, and suppress bounces and complaints.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Google, [Email sender guidelines](https://support.google.com/a/answer/81126) and Yahoo, [Sender best practices](https://senders.yahooinc.com/best-practices/).
- [RFC 7489: DMARC](https://www.rfc-editor.org/rfc/rfc7489) and [RFC 8058: one-click unsubscribe](https://www.rfc-editor.org/rfc/rfc8058).

### Watch

- Syntax podcast, [Stop going to spam: DMARC, SPF and DKIM explained](https://syntax.fm/show/732/stop-going-to-spam-dmarc-spf-and-dkim-explained) (episode 732, February 2024).

### Reference

- [Google Postmaster Tools](https://postmaster.google.com/), [Amazon SES developer guide](https://docs.aws.amazon.com/ses/latest/dg/Welcome.html), [Novu](https://docs.novu.co/).
