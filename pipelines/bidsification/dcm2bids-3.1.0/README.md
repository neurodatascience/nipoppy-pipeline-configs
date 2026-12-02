# dcm2bids 3.1.0

Nipoppy configuration files for the `dcm2bids` 3.1.0 bidsification pipeline.

## How to report issues/bugs

- **Issue with configuration files**: open an issue in [nipoppy-pipeline-configs](https://github.com/neurodatascience/nipoppy-pipeline-configs/issues) and mention `dcm2bids 3.1.0`.
- **Issue with the pipeline itself**: report it to the upstream [dcm2bids project](https://github.com/unfmontreal/Dcm2Bids/issues).

## Changelog

This changelog only covers changes to the configuration files in this bundle. For changes to the pipeline software, see the [upstream release notes](https://github.com/unfmontreal/Dcm2Bids/releases).

- 2026-08-13: Remove default values from all descriptors ([#59](https://github.com/neurodatascience/nipoppy-pipeline-configs/pull/59)).
- 2026-08-12: Add/update `SCHEMA_VERSION` field ([#57](https://github.com/neurodatascience/nipoppy-pipeline-configs/pull/57)).
- 2026-08-08: Use `"BIND_PATHS"` instead of `--bind` in `"ARGS"` ([#41](https://github.com/neurodatascience/nipoppy-pipeline-configs/pull/41)).
- 2025-08-14: Drop Nipoppy-specific placeholders in Boutiques descriptors ([#21](https://github.com/neurodatascience/nipoppy-pipeline-configs/pull/21)).
- 2025-05-15: Add `HPC_CONFIG_FILE` to "prepare" step in dcm2bids configs ([#17](https://github.com/neurodatascience/nipoppy-pipeline-configs/pull/17)).
- 2025-05-06: Add HPC config files ([#10](https://github.com/neurodatascience/nipoppy-pipeline-configs/pull/10)).
- 2025-04-21: Initial configuration added ([e81fa4da](https://github.com/neurodatascience/nipoppy-pipeline-configs/commit/e81fa4da)).
