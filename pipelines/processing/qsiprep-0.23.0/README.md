# qsiprep 0.23.0

Nipoppy configuration files for the `qsiprep` 0.23.0 processing pipeline.

## How to report issues/bugs

- **Issue with configuration files**: open an issue in [nipoppy-pipeline-configs](https://github.com/neurodatascience/nipoppy-pipeline-configs/issues) and mention `qsiprep 0.23.0`.
- **Issue with the pipeline itself**: report it to the upstream [QSIPrep project](https://github.com/PennLINC/qsiprep/issues).

## Changelog

This changelog only covers changes to the configuration files in this bundle. For changes to the pipeline software, see the [upstream release notes](https://github.com/PennLINC/qsiprep/releases).

- 2026-08-13: Remove default values from all descriptors ([#59](https://github.com/neurodatascience/nipoppy-pipeline-configs/pull/59)).
- 2026-08-12: Add/update `SCHEMA_VERSION` field ([#57](https://github.com/neurodatascience/nipoppy-pipeline-configs/pull/57)).
- 2026-08-08: Use `"BIND_PATHS"` instead of `--bind` in `"ARGS"` ([#41](https://github.com/neurodatascience/nipoppy-pipeline-configs/pull/41)).
- 2025-08-14: Drop Nipoppy-specific placeholders in Boutiques descriptors ([#21](https://github.com/neurodatascience/nipoppy-pipeline-configs/pull/21)).
- 2025-05-14: Use glob `.*` instead of specific extension for `from-orig_to-T1w_mode-image_xfm` ([#14](https://github.com/neurodatascience/nipoppy-pipeline-configs/pull/14)).
- 2025-05-08: Rename `tracker_config.json` -> `tracker.json` ([#13](https://github.com/neurodatascience/nipoppy-pipeline-configs/pull/13)).
- 2025-05-06: Add HPC config files ([#10](https://github.com/neurodatascience/nipoppy-pipeline-configs/pull/10)).
- 2025-04-21: Initial configuration added ([e81fa4da](https://github.com/neurodatascience/nipoppy-pipeline-configs/commit/e81fa4da)).
