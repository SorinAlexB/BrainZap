# 3.6 Files and object storage

> Track: **Core** · Time: ~15 min · Prerequisites: [3.2 HTTP API design](../02-http-api-design/README.md)
>
> You will be able to: store user files in object storage instead of on servers or in the database, let clients upload and download directly with presigned URLs, validate and scan what users upload, and set lifecycle, encryption and access rules.

## Why this matters

The first version of most apps saves uploads to the web server's disk. Then a second instance is added and half the images 404; a deploy replaces the container and they all vanish; or someone stores PDFs in a database column and backups grow to terabytes. Object storage (Amazon S3, Google Cloud Storage, Azure Blob Storage, or S3-compatible MinIO, Cloudflare R2 and others) solves this, if you use it with a few rules.

## The essentials

### Object storage in one paragraph

A bucket holds objects addressed by a key (`invoices/2026/12/inv-123.pdf`), each with bytes and metadata. It is effectively unlimited, highly durable (S3 is designed for eleven nines of durability), cheap per gigabyte, and reached over HTTP. It is not a file system: no append, no rename (rename is copy plus delete), and listing is slow on huge prefixes. Store the key and metadata (owner, size, content type, checksum) in your database; store the bytes in the bucket.

### Presigned URLs: bytes never pass through your service

```mermaid
sequenceDiagram
  participant B as Browser
  participant API as Orders API
  participant S3 as Object storage
  participant W as Scan worker
  B->>API: POST /attachments (name, size, type)
  API->>API: check auth, size limit, allowed type
  API-->>B: 201 presigned PUT URL (expires in 5 min) + attachment id
  B->>S3: PUT file with the presigned URL
  S3-->>W: object-created event (queue)
  W->>S3: read object, scan, check magic bytes
  alt clean
    W->>API: mark attachment ready
  else malware or wrong type
    W->>S3: delete or quarantine
    W->>API: mark attachment rejected
  end
  B->>API: GET /attachments/{id}
  API-->>B: 302 to presigned GET URL (short-lived)
```

*The API decides who may upload and download, but the bytes go straight between the browser and storage; nothing is served until a scan marks it ready.*

A presigned URL is a normal storage URL plus a signature made with the service's credentials, valid for one operation on one key for a short time. The service never streams large files, so it stays small and fast, and the bucket stays private.

### Rules for user uploads

- **Treat every upload as hostile.** Enforce size limits in the presigned policy, check the real type from the file's magic bytes (not the extension or the client's `Content-Type`), scan for malware, and strip metadata from images if privacy matters.
- **Generate keys yourself** (`tenant/<id>/<uuid>`); never use the user's file name as the key. Keep the original name as metadata.
- **Serve user files from a different domain** (or with `Content-Disposition: attachment`) so an uploaded HTML or SVG file cannot run script on your main origin.
- **Keep buckets private.** Block public access at the account level; serve public assets through a CDN with origin access control.

### Durability, cost and lifecycle

Turn on **versioning** for buckets whose objects matter, so an overwrite or delete is recoverable. Use **lifecycle rules** to move old objects to cheaper storage classes and to expire temporary uploads and old versions. Encrypt at rest (on by default in the major clouds) and use customer-managed keys where compliance asks for them. For disaster recovery, replicate critical buckets to another region or account ([12.5](../../12-operations/05-backups-and-disaster-recovery/README.md)).

## In practice

Creating a presigned upload with boto3 (the same API works with S3-compatible stores):

```python
import uuid, boto3

s3 = boto3.client("s3")
ALLOWED = {"application/pdf", "image/png", "image/jpeg"}
MAX_BYTES = 10 * 1024 * 1024

def start_upload(tenant_id: str, content_type: str, size: int) -> dict:
    if content_type not in ALLOWED or size > MAX_BYTES:
        raise ValueError("file type or size not allowed")
    key = f"tenants/{tenant_id}/uploads/{uuid.uuid4()}"
    post = s3.generate_presigned_post(
        Bucket="orders-attachments",
        Key=key,
        Fields={"Content-Type": content_type},
        Conditions=[{"Content-Type": content_type},
                    ["content-length-range", 1, MAX_BYTES]],     # storage enforces the limit
        ExpiresIn=300,
    )
    return {"key": key, "upload": post}
```

A lifecycle rule that cleans up abandoned multipart uploads and expires old versions:

```json
{
  "Rules": [
    {"ID": "abort-incomplete", "Status": "Enabled", "Filter": {},
     "AbortIncompleteMultipartUpload": {"DaysAfterInitiation": 2}},
    {"ID": "old-versions", "Status": "Enabled", "Filter": {},
     "NoncurrentVersionExpiration": {"NoncurrentDays": 30}}
  ]
}
```

## Production checklist

- [ ] No user files on instance disks or in database columns; only keys and metadata in the database.
- [ ] Buckets are private, with account-level public access blocked.
- [ ] Uploads and downloads use short-lived presigned URLs with size and type conditions.
- [ ] Uploaded files are type-checked by content and scanned before they are served.
- [ ] User content is served from a separate domain or as attachments.
- [ ] Versioning, lifecycle rules and encryption are configured; critical buckets are replicated.

## Common mistakes

- **Public buckets.** The cause of many large data leaks. Make public access impossible by default.
- **Trusting the extension.** `invoice.pdf` that is really HTML runs script in your origin.
- **Streaming big files through the API.** Memory spikes and timeouts; let clients talk to storage directly.
- **Long-lived presigned URLs.** A URL that works for a week is a shared password.
- **Forgetting cleanup.** Abandoned uploads and old versions quietly grow the bill.

## Summary

- Object storage holds the bytes; the database holds keys and metadata.
- Presigned URLs let clients upload and download directly, keeping buckets private.
- Validate by content, scan, generate your own keys, and isolate user content.
- Versioning, lifecycle rules, encryption and replication cover durability and cost.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- AWS, [Security best practices for Amazon S3](https://docs.aws.amazon.com/AmazonS3/latest/userguide/security-best-practices.html).
- Andy Warfield, [Building and operating a pretty big storage system called S3](https://www.allthingsdistributed.com/2023/07/building-and-operating-a-pretty-big-storage-system.html) (All Things Distributed, 2023). How S3 achieves its durability.
- OWASP, [File Upload Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/File_Upload_Cheat_Sheet.html).

### Reference

- AWS, [Sharing objects with presigned URLs](https://docs.aws.amazon.com/AmazonS3/latest/userguide/ShareObjectPreSignedURL.html) and [lifecycle configuration](https://docs.aws.amazon.com/AmazonS3/latest/userguide/object-lifecycle-mgmt.html).
- Google Cloud, [Signed URLs](https://cloud.google.com/storage/docs/access-control/signed-urls); Azure, [shared access signatures](https://learn.microsoft.com/azure/storage/common/storage-sas-overview).
- [MinIO documentation](https://min.io/docs/minio/linux/index.html) for a self-hosted S3-compatible store.
