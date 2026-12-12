# Versions and security

## Supported versions

| Version | Branch | Bug fixes until | Security fixes until |
|---------|--------|-----------------|----------------------|
| 0.x     | `0.x`  | 1.0 plus 6 months | 1.0 plus 12 months |

Venom follows Laravel's release policy. Each line lives on its own branch (`0.x`, then `1.x`,
`2.x`). Fixes land on the oldest supported branch first and are merged forward, so every
supported line gets them. `main` holds the next line and is never released from directly.

Before 1.0, a change in the second number (0.0 to 0.1) may break things; a change in the third
(0.0.1 to 0.0.2) never does. After 1.0, only the first number breaks things.

The Venom packages move together: a Venom 0.0.x app depends on `venom>=0.0.1,<0.1`, so
upgrading never pulls in a breaking release by surprise.

## Reporting a vulnerability

Please do not open a public issue. Use GitHub's private vulnerability reporting on this
repository (Security, then "Report a vulnerability"). You will get an answer within a week.
