# Security policy

TRACE runs a public website that accepts image uploads, so security reports are welcome.

## Reporting a vulnerability

Please report privately through GitHub's [private vulnerability reporting](https://github.com/Akshat-Tiwari69/Trace/security/advisories/new). Do not open a public issue for a vulnerability.

Include what you found, how to reproduce it, and what an attacker could do with it. You should get a reply within a week. Fixes go into `dev` and are deployed from an exact release commit, so a fix is live once that release is deployed.

## Scope

- The public site and its API at `trace.tiwaribabu.in` (`src/app/`, `web/`).
- The upload path to the segmentation endpoint (`deploy/modal_app.py`, `deploy/segment_guard.py`).
- Deployment scripts in `deploy/`.

Please do not run load tests or automated scanners against the public site: it runs on one small host with a shared GPU budget. Test against a local copy instead (see [SETUP.md](SETUP.md)).

## What the site keeps

Uploaded images are sent to the private GPU endpoint and are not stored. The road mask is deleted when the analysis finishes, and results are deleted 24 hours after upload. There are no user accounts.
