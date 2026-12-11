# Security

Please report vulnerabilities through GitHub's private vulnerability reporting
("Report a vulnerability" on the Security tab of this repository) rather than
in a public issue.

Scope worth knowing:

- The package has no runtime dependencies and makes no network calls. It reads
  a CSV file you point it at and writes to standard output.
- `judge-agreement gate` returns exit code 1 when agreement is below the
  threshold. Treat that exit code as the contract; the printed text may change.
