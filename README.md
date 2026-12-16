# Historical G5 recovery records

Recovery-only snapshot of unique source patches, untracked source files and small historical evidence. No pull request to upstream. Large artifacts remain in a separate local hash-indexed recovery store.

Each repositories/<id>/recovery.json identifies the original path, HEAD and comparison base. Apply committed-source.patch against the base, then working-tree.patch against HEAD; staged.patch records staging separately and must not be applied twice. Local Git object recovery on D retains original commits and reflogs.

The manifest gives SHA-256 values and original paths. Omitted large/binary or credential-pattern files are retained locally before any source removal.
