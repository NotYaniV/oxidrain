# Contributing

Bug reports and pull requests are welcome. For anything larger than a small fix, open an issue first.

If oxidrain gives a different template from Drain3, include the config, the log lines and both outputs.

## Pull requests

1. Set up a build with the steps under [Develop](README.md#develop).
2. Add a test that fails without your change.
3. Run `pytest tests --ignore=tests/parity`. If you touched `vendor/drain3`, also run `cargo test --manifest-path vendor/drain3/Cargo.toml`.
4. If you changed mining, masking or snapshots, run the [parity suite](tests/parity/README.md) too. CI runs it on every pull request.

Output must stay identical to drain3 0.9.11, apart from the [listed differences](README.md#differences-from-drain3).

Don't commit Loghub logs; `scripts/fetch_loghub.sh` downloads them.

By contributing, you agree that your work is licensed under the project's licence (Apache-2.0, or MIT for files adapted from Drain3).
