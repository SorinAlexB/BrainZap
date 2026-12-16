# 10.4 Configuration management and machine images

> Track: **Deep** · Time: ~20 min · Prerequisites: [10.3 Infrastructure as code with Terraform and OpenTofu](../03-infrastructure-as-code/README.md), [1.2 Linux for backend engineers](../../01-foundations/02-linux-for-backend-engineers/README.md)
>
> You will be able to: tell provisioning, configuration management and image building apart, write idempotent Ansible playbooks and roles, bake hardened machine images with Packer and cloud-init, and choose between mutable configuration and immutable images.

## Why this matters

Not everything runs in containers on a managed platform. Databases on virtual machines, CI runners, bastion hosts, edge devices, on-premises servers and Kubernetes nodes themselves all need an operating system that is configured, patched and hardened the same way every time. Hand-configured servers drift until nobody knows how to rebuild them. Configuration management and image pipelines make servers as reproducible as code.

## The essentials

### Three jobs, three kinds of tools

| Job | Question | Typical tools |
| --- | --- | --- |
| **Provisioning** | Which machines, networks and services exist? | Terraform, OpenTofu, Pulumi, CloudFormation ([10.3](../03-infrastructure-as-code/README.md)) |
| **Configuration management** | What is installed and configured on each machine? | Ansible, Chef, Puppet, Salt |
| **Image building** | What does a machine look like before it boots? | Packer, EC2 Image Builder, Azure VM Image Builder, cloud-init at first boot |

### Mutable or immutable

```mermaid
flowchart TB
  subgraph Mutable["Mutable: configure servers in place"]
    A1[Running server]:::service -->|"Ansible run applies changes"| A2[Same server, updated]:::service
    A2 -.->|"manual hotfix, missed run"| Drift[Drift between servers]:::risk
  end
  subgraph Immutable["Immutable: replace servers with new images"]
    G[(Git: Packer template + Ansible role)]:::data -->|"CI build"| P[Packer bakes image]:::infra
    P -->|"scan, test, sign"| IMG[(Versioned image)]:::data
    IMG -->|"rolling replacement via<br/>autoscaling group"| N[New servers from image]:::service
    N -->|"cloud-init: only per-instance<br/>settings and secrets"| Ready[Serving]:::service
  end
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

*Mutable fleets are changed in place and drift over time; immutable fleets are rebuilt from a tested image, so every server matches what was reviewed.*

Prefer **immutable images** for fleets behind load balancers: build once, test, roll out by replacing instances, roll back by redeploying the previous image. Use **configuration management** where replacing is hard (stateful servers, on-premises hardware, network devices) and inside image builds to install and harden software. Many teams use both: Ansible roles run by Packer during the bake.

### Ansible in a page

Ansible connects over SSH (or WinRM), needs no agent, and applies **tasks** written in YAML using **modules** that are idempotent: run twice, change once.

- **Inventory**: hosts and groups, static files or dynamic plugins that query the cloud.
- **Playbooks** map groups to **roles** (reusable bundles of tasks, templates, handlers and defaults).
- **Handlers** run once at the end when notified, for example to restart a service after its config changed.
- **Check mode and diff** (`--check --diff`) show what would change, like a plan.
- **Secrets** come from Ansible Vault or, better, a secrets manager lookup; never plain text in the repository.
- Test roles with **Molecule** against throwaway containers or VMs, and lint with `ansible-lint`.

### Baking images with Packer

A Packer template starts from a base image (the vendor's minimal image or a CIS-hardened one), runs provisioners (shell, Ansible), and produces images for one or many platforms (AWS AMIs, Azure, GCP, VMware, Docker). In CI: build on a schedule and on change, scan the image for vulnerabilities, run tests (Goss, InSpec, or Molecule verifiers), tag with the source commit, share to accounts, and expire old images.

### cloud-init: the first boot

cloud-init runs on first boot in most cloud images. Keep it small: set the hostname, write per-instance configuration, fetch secrets from the cloud's secret store using the instance role, and start services. Anything slow or common to every instance belongs in the image.

### Hardening and patching

Start from CIS Benchmarks or DISA STIG baselines (Ansible roles and hardened base images exist for both), disable password SSH and root login, prefer session managers (AWS Systems Manager, Azure Bastion, IAP) over open SSH, enable automatic security updates or rebuild images weekly, and ship logs and metrics from first boot. Measure patch age across the fleet ([6.10](../../06-security/10-vulnerability-management/README.md)).

## In practice

An idempotent Ansible role task list with a handler, and a Packer template that uses it:

```yaml
# roles/orders_worker/tasks/main.yml
- name: Install runtime packages
  ansible.builtin.apt:
    name: [python3.12, python3.12-venv, chrony]
    state: present
    update_cache: true
- name: Create service user
  ansible.builtin.user: { name: orders, system: true, shell: /usr/sbin/nologin }
- name: Install systemd unit
  ansible.builtin.template: { src: orders-worker.service.j2, dest: /etc/systemd/system/orders-worker.service, mode: "0644" }
  notify: Restart orders worker
- name: Disable SSH password authentication
  ansible.builtin.lineinfile: { path: /etc/ssh/sshd_config, regexp: '^#?PasswordAuthentication', line: 'PasswordAuthentication no' }
  notify: Reload sshd

# roles/orders_worker/handlers/main.yml
- name: Restart orders worker
  ansible.builtin.systemd: { name: orders-worker, state: restarted, daemon_reload: true, enabled: true }
- name: Reload sshd
  ansible.builtin.service: { name: ssh, state: reloaded }
```

```hcl
# orders-worker.pkr.hcl
source "amazon-ebs" "worker" {
  region        = "eu-central-1"
  instance_type = "t3.small"
  source_ami_filter {
    filters     = { name = "ubuntu/images/hvm-ssd-gp3/ubuntu-noble-24.04-amd64-server-*" }
    owners      = ["099720109477"]   # Canonical
    most_recent = true
  }
  ssh_username = "ubuntu"
  ami_name     = "orders-worker-{{timestamp}}"
  tags         = { git_sha = var.git_sha }
}
build {
  sources = ["source.amazon-ebs.worker"]
  provisioner "ansible" { playbook_file = "playbooks/worker.yml" }
}
```

## Production checklist

- [ ] Every server type is defined in code (image template, roles) and can be rebuilt from scratch.
- [ ] Fleets behind load balancers use immutable images, rolled out by replacement.
- [ ] Images are built in CI, scanned, tested, tagged with the commit and expired on a schedule.
- [ ] Playbooks are idempotent, linted and tested with Molecule; changes are previewed with check mode.
- [ ] No plain-text secrets in roles or images; instances fetch secrets at boot with their role.
- [ ] Baselines follow CIS or STIG; patch age is measured and bounded.

## Common mistakes

- **Shell scripts with `command` everywhere.** Not idempotent; the second run breaks things.
- **SSH in and fix it.** The fix is lost on the next rebuild and other servers drift.
- **Secrets baked into images.** Anyone who can launch the image can read them.
- **Golden images nobody rebuilds.** A year later the base image has hundreds of known vulnerabilities.
- **Doing everything in cloud-init.** Slow, fragile boots that fail under autoscaling pressure.

## Summary

- Provisioning creates infrastructure; configuration management sets up machines; image builders bake them.
- Prefer immutable images for fleets; use configuration management where replacement is hard and inside builds.
- Ansible: inventory, playbooks, roles, idempotent modules, handlers, check mode, Molecule.
- Packer plus CI produces scanned, tested, versioned images; cloud-init handles only per-instance setup.
- Harden from benchmarks and keep patch age low by rebuilding.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Bas Meijer, Lorin Hochstein and René Moser, *Ansible: Up and Running*, 3rd edition (O'Reilly, 2022).
- Jeff Geerling, *Ansible for DevOps* (Leanpub, updated regularly).
- Kief Morris, *Infrastructure as Code*, 3rd edition (O'Reilly, 2025).

### Watch

- Jeff Geerling, [Ansible 101](https://www.jeffgeerling.com/blog/2020/ansible-101-jeff-geerling-youtube-streaming-series/) (YouTube series, 2020).

### Reference

- [Ansible documentation](https://docs.ansible.com/), [Molecule](https://ansible.readthedocs.io/projects/molecule/), [Packer](https://developer.hashicorp.com/packer/docs), [cloud-init](https://cloudinit.readthedocs.io/).
- [CIS Benchmarks](https://www.cisecurity.org/cis-benchmarks).
