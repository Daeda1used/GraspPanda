# Security policy

## Supported versions

GraspPanda has no tagged release. Security fixes are applied to the `main` branch.

## Reporting a vulnerability

Report a vulnerability through GitHub private vulnerability reporting.

1. Open the [Security tab](https://github.com/Daeda1used/GraspPanda/security) of the
   repository.
2. Select **Report a vulnerability**. The form is also available at
   <https://github.com/Daeda1used/GraspPanda/security/advisories/new>.
3. State the affected file or command, the commit, the steps to reproduce and the impact.

Do not report a vulnerability in a public issue, pull request or discussion. A private report
is visible only to the maintainers and the reporter until an advisory is published.

## Scope

| In scope | Out of scope |
|---|---|
| The `grasppanda` package and the tools in `tools/` | Third-party repositories that the reproduction scripts clone |
| The scripts in `reproductions/` | Third-party libraries installed as dependencies or extras |
| The workflows in `.github/workflows/` | Datasets and released weights of third parties |

Report a vulnerability in third-party code to the maintainers of that code.

## Execution of external code

- A config can list Python modules under `custom_imports`. Loading the config imports these
  modules.
- The reproduction scripts clone third-party repositories at pinned commits and run their
  code. Released weights are verified by SHA-256 after download.
- A PyTorch checkpoint in pickle format can execute code when it is loaded.
- `grasppanda explore` serves its page on `127.0.0.1`.

Use configs, weights and scripts from trusted sources only.
