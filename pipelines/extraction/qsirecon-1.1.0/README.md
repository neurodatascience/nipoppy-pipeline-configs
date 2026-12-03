# qsirecon 1.1.0

Nipoppy configuration files for the `qsirecon` 1.1.0 extraction pipeline.

## How to report issues/bugs

- **Issue with configuration files**: open an issue in [nipoppy-pipeline-configs](https://github.com/neurodatascience/nipoppy-pipeline-configs/issues) and mention `qsirecon 1.1.0`.
- **Issue with the pipeline itself**: report it to the upstream [qsirecon project](https://github.com/PennLINC/qsirecon/issues).

## Changelog
This changelog only covers changes to the configuration files in this bundle. For changes to the pipeline software, see the [upstream release notes](https://github.com/PennLINC/qsirecon/releases).

### v1

- Add README file ([#73](https://github.com/neurodatascience/nipoppy-pipeline-configs/pull/73)).
- Remove default values from all descriptors ([#59](https://github.com/neurodatascience/nipoppy-pipeline-configs/pull/59)).
- Add/update `SCHEMA_VERSION` field ([#57](https://github.com/neurodatascience/nipoppy-pipeline-configs/pull/57)).
- Use `"BIND_PATHS"` instead of `--bind` in `"ARGS"` ([#41](https://github.com/neurodatascience/nipoppy-pipeline-configs/pull/41)).
- Drop Nipoppy-specific placeholders in Boutiques descriptors ([#21](https://github.com/neurodatascience/nipoppy-pipeline-configs/pull/21)).
- Improve tests and fix bug in QSIRecon config ([#22](https://github.com/neurodatascience/nipoppy-pipeline-configs/pull/22)).
- Add qsirecon 1.1.0 ([#8](https://github.com/neurodatascience/nipoppy-pipeline-configs/pull/8)).
