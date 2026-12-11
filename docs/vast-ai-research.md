# Vast.ai pilot: selection and access research

Research checked on 11 December 2026 at 03:49 UTC (14:49 AEDT). No GPU was rented, no account was created, and no authenticated Vast.ai API operation was attempted.

## Suggested first machine

Start with **one NVIDIA L4 with 24 GB GPU memory**, on-demand. A single A10 with 24 GB is a suitable alternative; confirm the exact SKU and memory on the offer. These are pilot hardware recommendations, not a statement that an offer is available. Do not buy several GPU types before the first machine passes correctness, CUDA and compilation checks.

Choose a verified host with reliability at least 0.99, at least 8 effective CPU cores, 32 GB allocated RAM, 100 GB local disk, an amd64 CPU, a direct SSH port, and usable network bandwidth. The effective CPU allocation matters more than the whole host's CPU count. The existing GPU setup script installs official CUDA 11.8 PyTorch wheels into its own Python 3.10 environment; select a compatible NVIDIA driver and verify it with the script's allocation preflight. No driver installation on a rented host is included.

The current official CLI supports the following **read-only search**, which the user can run in an already authenticated local environment:

```sh
vastai search offers 'gpu_name in [L4,A10] num_gpus=1 gpu_ram>=23 cpu_cores_effective>=8 cpu_ram>=32 disk_space>=100 cpu_arch=amd64 reliability>=0.99 verified=true rentable=true direct_port_count>=1 inet_down>=200 inet_up>=100 cuda_vers>=11.8' --type on-demand --storage 100 -o dph_total --limit 10 --raw
```

Check exact GPU names in returned offers rather than substituting a different SKU silently. The CLI documents RAM filters in GB and internally scales `gpu_ram`/`cpu_ram` by 1000; the 23 GB filter is a practical lower bound for a nominal 24 GB card. `--storage 100` requests pricing for that storage allocation. Inspect the provider's compute, disk, and transfer charge breakdown before renting. On-demand avoids interruption during the initial correctness/debugging phase.

**Current prices could not be retrieved from this Cloud environment.** A suggested *purchase ceiling* is US$0.50/hour for the initial L4/A10 pilot, not a provider quote or market estimate. At that illustrative compute rate, 2 hours costs US$1, 4 hours US$2 and 8 hours US$4, before any separately billed disk/transfer charges. These are budget scenarios, not predicted experiment durations. Check the actual live offer total and set a spending limit before renting; do not automatically raise the ceiling if the filter finds no machine.

## What was verified about access

The current Codex Cloud network policy is restricted and enforced, with only package-manager presets. These public read-only requests failed at the proxy with `CONNECT tunnel failed, response 403` (curl exit 56, no origin response):

- `https://vast.ai/pricing`
- `https://docs.vast.ai/documentation/instances/ssh`
- `https://console.vast.ai/api/v0/bundles/`

This establishes a destination grant problem, not an account authentication failure or a Vast.ai outage. The allowlist does not currently include `vast.ai`, `docs.vast.ai`, `console.vast.ai` or `cloud.vast.ai`. Add only the domains needed by the selected access route, then retry the actual operation. Additional redirects/result hosts must be granted from observed responses, not guessed wildcard rules.

The Cloud startup networking snapshot reports `vpn_configured=false`, `automatic_tailscale_access=false`, and no TCP domain/IP grants. OpenSSH is installed, but **outbound SSH to a rented GPU has not been verified**. The Cloud environment's inbound SSH portal is not evidence that external SSH works. Its documented raw TCP proxy route requires appropriate platform VPN/TCP configuration. HTTP domain grants alone do not establish a working SSH route.

Therefore settle the execution route before starting a paid rental:

1. A configured and tested Cloud-to-GPU SSH/VPN route would allow this agent to run the prepared experiments. Establish the authorized destination/transport and verify it before relying on it.
2. A user-controlled terminal can run the prepared commands on the GPU directly and return the result directory. This does not require giving Codex a provider API key or private SSH key.
3. A provider HTTPS command path remains a candidate, not a verified substitute for SSH. The current official CLI's `execute` help says **constrained** and lists `ls`, `rm`, and `du`, while another official example shows `nvidia-smi`. That conflict does not establish arbitrary Python/shell execution. The API needs service-level verification before it can be used for this workload.

## Official CLI/API findings

PyPI's `vastai` 1.14.0 metadata points to the official repository [vast-ai/vast-cli](https://github.com/vast-ai/vast-cli). The read-only source checkout inspected was commit `538bed9f115aa233aac2d11764060d0206a4d07b`.

- The API's default base URL is `https://console.vast.ai`.
- The CLI/SDK supports `VAST_API_KEY` and builds an `Authorization: Bearer ...` header. If this access method is selected later, use a scoped secret binding in environment settings; never put API-key values in chat, scripts, process arguments, or committed files. Debug flags such as `--explain`/`--curl` can print authorization headers and must not be used with credentials.
- Execute sends `PUT /api/v0/instances/command/{id}/` and retrieves a server-returned `result_url`. The hostname of that result URL is dynamic and cannot be determined from the client code.
- Local file copy uses SSH/rsync, so it does not bypass a missing outbound SSH route. The inspected CLI copy helper also embeds `StrictHostKeyChecking=no`; use a normal SSH/rsync command with the independently verified host key instead of that helper. Provider cloud-copy operations require separately configured storage connections; they do not establish a local HTTPS upload mechanism.
- Create/update-template APIs accept startup commands, but these mutate instance configuration and may restart/recreate it. They were inspected only; they are not a proven interactive execution channel and should not be invoked merely to work around transport policy.
- `vastai ssh-url INSTANCE_ID` derives the public IP/forwarded port or provider SSH proxy hostname. Those must come from the actual running instance, not guessed examples.

## What to share after an execution route is established

For SSH, share the **public connection command**, instance ID, SSH username/host/port, and a SHA256 host-key fingerprint obtained through the provider's authenticated console/terminal. Attach a task-specific **public** SSH key supplied by the agent only when the SSH route is ready. The agent can keep its corresponding private key in the workspace without sending it to anyone. Host-key checking must remain enabled.

Do not send private SSH keys, passwords, Vast.ai API-key values, browser cookies, or signed credential-bearing URLs in chat. If a provider API credential is genuinely necessary, add it securely through the Cloud environment settings after the required host and operation are identified. A public SSH command alone does not solve the current unverified network route.

## Source links

- [PyPI vastai metadata](https://pypi.org/pypi/vastai/json) — successful live metadata lookup, version 1.14.0.
- [Official repository README](https://github.com/vast-ai/vast-cli/blob/538bed9f115aa233aac2d11764060d0206a4d07b/README.md) — authentication, package and CLI overview.
- [CLI execute command](https://github.com/vast-ai/vast-cli/blob/538bed9f115aa233aac2d11764060d0206a4d07b/vastai/cli/commands/misc.py) — constrained-command help and result retrieval.
- [HTTP API client](https://github.com/vast-ai/vast-cli/blob/538bed9f115aa233aac2d11764060d0206a4d07b/vastai/api/client.py) — default service URL, bearer header and redirect behavior.
- [Instance API](https://github.com/vast-ai/vast-cli/blob/538bed9f115aa233aac2d11764060d0206a4d07b/vastai/api/instances.py) — execute/logs/update-template operations.
- [Legacy CLI source](https://github.com/vast-ai/vast-cli/blob/538bed9f115aa233aac2d11764060d0206a4d07b/vast.py) — search fields, units, direct SSH flags and URL selection.

These sources verify client interfaces and recommendations. They do not verify live pricing, available offers, an authenticated account, a purchased instance, or GPU access from this Codex Cloud task.
