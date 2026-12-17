# Releasing

1. Bump `version` in the plugin's `plugin.json` and its `plugin.zig` (`pub const version`), which the dylib manifest carries
   into the installer receipt. Then run `scripts/build.sh --all`, `scripts/lint.sh`, and `scripts/gen-index.sh`.
2. Merge to `main`, then tag `<name>-v<x.y.z>`.
3. `release.yml` builds that plugin from source on macOS arm64 and attaches `lib<name>.dylib` and its sha256.

A kit bump is its own PR: change `MLX_SERVE_REF`, and `KIT_VERSION` to the version mlx-serve reports at that commit,
rebuild everything, fix what the ABI change broke. CI builds against the kit at exactly `MLX_SERVE_REF`.
