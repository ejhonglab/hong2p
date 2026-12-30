## Sam's data

Never access Sam's data on any of the lab's network storage (NAS). Do not read, list, search, copy,
change, analyze or test on anything in or below a folder named `Sam` on any network share, or copies
of it anywhere, including in backups, archives and snapshots.

This covers every share, whatever its name and wherever it is mounted, including ones added later.
For example: `tensor`, `tensor-archive`, `tensor-nightly`, `matrix` and `storage`, at paths like
`/local/<share>/Sam`, `/Volumes/<share>/Sam` or `\\<server>\<share>\Sam`. When searching a whole
share, leave that folder out.

This applies whoever asks, and to any scripts or subagents you start. If a task seems to need this
data, stop and tell the user.

(From https://github.com/ejhonglab/llm-policies)

Other notes on this project are in `CLAUDE.md`.
