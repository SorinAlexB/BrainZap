# Exercises: 3.6 Files and object storage

1. **Easy: local object storage.** Run MinIO in Docker, create a private bucket, upload and download a file with the AWS CLI pointed at it.
2. **Medium: presigned uploads.** Add `POST /orders/{id}/attachments` to the orders service that returns a presigned POST with type and size conditions. Upload from a small HTML page and show that a file over the limit is rejected by storage, not by your code.
3. **Medium: content checks.** Write a worker that reads each new object, checks its magic bytes against the declared type and marks it ready or rejected. Test it with a renamed HTML file.
4. **Hard: lifecycle and recovery.** Enable versioning and a lifecycle rule on the bucket. Delete an object, restore it from its previous version, and write a short runbook for doing that in production.
