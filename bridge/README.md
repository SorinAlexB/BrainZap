# BrainZap bridge

The bridge connects the reader's **Workbench** page to a shell on your own VM, so you can run
Neovim (for example with LazyVim) and build the final assignment from inside the book.

It runs on **your computer**, not on the reader's host. Your SSH key never leaves your computer:
the bridge logs in with your ssh-agent (or a key file on this computer), and the browser talks to
the bridge over a WebSocket on `127.0.0.1`.

## Run it

```bash
npm ci --prefix bridge
node bridge/bridge.mjs --host you@your-vm --origin https://your-reader.example
```

- `--origin` is the reader's address exactly as the browser shows it. For a local reader that is `http://127.0.0.1:3000`. Repeat the flag to allow several.
- On the first connection the bridge refuses the VM and prints its host key fingerprint. Compare it on the VM with `ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub`, then restart with `--trust SHA256:...`.
- The bridge prints a **pairing code** when it starts. Paste it into the Workbench page and press Connect. A new code is generated every time the bridge starts.
- `--identity ~/.ssh/id_ed25519` uses a key file instead of the agent. Set `BRAINZAP_SSH_PASSPHRASE` if the key has a passphrase, or better, load it into your agent with `ssh-add`.
- `--command nvim` opens Neovim directly instead of a login shell.
- `--port` changes the local port (default 7681). `--ssh-port` changes the VM's SSH port (default 22).

Only connect to machines you own or are allowed to use.

## What it guards against

| Check | Stops |
|---|---|
| Listens on `127.0.0.1` only | other machines on your network reaching it |
| `Host` header must be `127.0.0.1:<port>` or `localhost:<port>` | DNS-rebinding pages |
| `Origin` must exactly match `--origin` | any other website in your browser |
| Pairing code, compared in constant time, within 10 seconds | other local programs and stale tabs |
| Host key must match `--trust` | a machine pretending to be your VM |
| One terminal at a time, no agent or port forwarding | a second session riding on the first |

## Browser notes

Browsers treat `127.0.0.1` as a secure context, so an HTTPS reader may open `ws://127.0.0.1`.
Some browsers ask whether the page may connect to apps on your device: allow it for the reader.
A few shortcuts, such as Ctrl+W, belong to the browser. Use full-screen or app mode, or remap them
in Neovim.

## Tests

```bash
cd bridge && npm test
```

The tests start an SSH server in-process and check the relay, resizing, and every refusal above.
