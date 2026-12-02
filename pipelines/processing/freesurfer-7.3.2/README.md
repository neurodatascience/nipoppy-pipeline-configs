# freesurfer 7.3.2

Nipoppy configuration files for the `freesurfer` 7.3.2 processing pipeline (tracking only).

FreeSurfer version associated with fMRIPrep version 23.0.0 and later.

## How to report issues/bugs

- **Issue with configuration files**: open an issue in [nipoppy-pipeline-configs](https://github.com/neurodatascience/nipoppy-pipeline-configs/issues) and mention `freesurfer 7.3.2`.
- **Issue with the pipeline itself**: report it to the upstream [FreeSurfer project](https://github.com/freesurfer/freesurfer/issues).

## Changelog

This changelog only covers changes to the configuration files in this bundle. For changes to the pipeline software, see the [upstream release notes](https://github.com/freesurfer/freesurfer/releases).

- 2026-08-12: Add/update `SCHEMA_VERSION` field ([#57](https://github.com/neurodatascience/nipoppy-pipeline-configs/pull/57)).
- 2025-05-14: Remove midthickness files from FreeSurfer trackers ([#15](https://github.com/neurodatascience/nipoppy-pipeline-configs/pull/15)).
- 2025-05-08: Rename `tracker_config.json` -> `tracker.json` ([#13](https://github.com/neurodatascience/nipoppy-pipeline-configs/pull/13)).
- 2025-04-21: Initial configuration added ([e81fa4da](https://github.com/neurodatascience/nipoppy-pipeline-configs/commit/e81fa4da)).
