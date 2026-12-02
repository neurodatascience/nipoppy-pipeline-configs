# fs_stats 0.2.1

Nipoppy configuration files for the `fs_stats` 0.2.1 extraction pipeline.

FreeSurfer aseg/aparc stats (and QC metrics) extractor.

## How to report issues/bugs

- **Issue with configuration files or the pipeline itself**: open an issue in [nipoppy-pipeline-configs](https://github.com/neurodatascience/nipoppy-pipeline-configs/issues) and mention `fs_stats 0.2.1`.

## Changelog

This changelog only covers changes to the configuration files in this bundle.

- 2026-08-13: Remove default values from all descriptors ([#59](https://github.com/neurodatascience/nipoppy-pipeline-configs/pull/59)).
- 2026-08-12: Add/update `SCHEMA_VERSION` field ([#57](https://github.com/neurodatascience/nipoppy-pipeline-configs/pull/57)).
- 2026-08-08: Use `"BIND_PATHS"` instead of `--bind` in `"ARGS"` ([#41](https://github.com/neurodatascience/nipoppy-pipeline-configs/pull/41)).
- 2026-01-05: Fix script-based (containerless) pipelines expecting scripts to be executable ([#36](https://github.com/neurodatascience/nipoppy-pipeline-configs/pull/36)).
- 2025-05-06: Fix `script_path` for `fs_stats` and `static_FC` ([#11](https://github.com/neurodatascience/nipoppy-pipeline-configs/pull/11)).
- 2025-05-06: Add HPC config files ([#10](https://github.com/neurodatascience/nipoppy-pipeline-configs/pull/10)).
- 2025-04-21: Initial configuration added ([e81fa4da](https://github.com/neurodatascience/nipoppy-pipeline-configs/commit/e81fa4da)).
