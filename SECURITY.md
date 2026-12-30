# Security Policy

## Reporting a vulnerability

Report vulnerabilities privately through [GitHub Security Advisories](https://github.com/dualeai/hpke-http/security/advisories/new).

Do not open a public issue for a suspected vulnerability. When possible, include:

- The affected package and version.
- A small code sample or steps that show the issue.
- The possible impact.

### Response timeline

- **48 hours**: Initial acknowledgment
- **7 days**: Assessment and action plan
- **90 days**: Target for fix and disclosure

### Third-party dependencies

Report a dependency vulnerability to that dependency's maintainers first.
Also notify us when it affects an `hpke-http` release or its default build steps.

## Supported versions

Only the latest published major version receives security fixes.

| Release line | Status |
| --- | --- |
| 6.x | Supported current line |
| 5.x and earlier | Unsupported |

Security fixes ship as coordinated Rust, Python, and TypeScript releases
from one source tag.

Version 6 cannot talk to an older version, and version 4 protects saved messages less:
[move to version 6](README.md#move-from-an-older-version).

## What it protects

The design assumes that an attacker controls the proxy, saves all traffic, and
can have a quantum computer later. App calls and replies stay secret, and each side
refuses changed messages. With your [replay store](README.md#server-duties), the
service also refuses repeated calls.

It does not protect against an attacker who controls a client or the service, or
who blocks traffic. See [what observers can see](README.md#what-observers-can-see)
and the [protection limits](README.md#protection-limits).

There is one fixed [cipher suite](PROTOCOL.md#cipher-suite), so an attacker cannot
select a weaker one. ML-KEM-1024 and ML-DSA-87 claim NIST security category 5, the
highest ([FIPS 203](https://doi.org/10.6028/NIST.FIPS.203),
[FIPS 204](https://doi.org/10.6028/NIST.FIPS.204)). Each works together with a
P-384 method, and an attacker must break both.

[Native engine](README.md#native-engine) names the crypto libraries and what has no
outside review or FIPS validation. The RustCrypto packages for ML-KEM, ML-DSA, and
P-384 also state that they had no independent audit.

## Stolen or lost secrets

Follow the [steps for stolen and lost keys](README.md#stolen-or-lost-secrets).
