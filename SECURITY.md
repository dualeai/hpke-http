# Security Policy

## Reporting a vulnerability

Report vulnerabilities privately through [GitHub Security Advisories](https://github.com/dualeai/hpke-http/security/advisories/new).

Do not open a public issue for a suspected vulnerability. When possible, include:

- The affected package and version.
- A small code sample or steps that show the issue.
- The possible impact.

### Response timeline

- **48 hours**: we confirm that we have your report.
- **7 days**: we send you our assessment and a plan.
- **90 days**: our target for the fix and the publication.

### Third-party dependencies

Report a dependency vulnerability to that dependency's maintainers first.
Also notify us when it affects an `hpke-http` release or its default build steps.

## Supported versions

Only the latest published major version, 6.x, receives security fixes.

Version 6 cannot talk to an older version, and version 4 protects saved messages less:
[move to version 6](README.md#move-from-an-older-version).

A security fix comes out for Rust, Python, and TypeScript together.

## What it protects

The design assumes that an attacker controls the proxy, saves all traffic, and can
have a quantum computer later. Against this attacker, app calls and replies stay
secret, and each side refuses a changed message. The design does not protect against
an attacker who controls a client or the service, or who blocks traffic. See [what
observers can see](README.md#what-observers-can-see), the [protection
limits](README.md#protection-limits), and the [server
duties](README.md#server-duties).

No outside reviewer has checked hpke-http, and it uses no FIPS-validated module. The
RustCrypto packages for ML-KEM, ML-DSA, and P-384 also state that they had no independent
audit. See the [cryptography libraries](README.md#native-engine).

## Stolen or lost secrets

Follow the [steps for stolen and lost keys](README.md#stolen-or-lost-secrets).
