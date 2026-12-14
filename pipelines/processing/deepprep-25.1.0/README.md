# deepprep 25.1.0

Nipoppy configuration files for the `deepprep` 25.1.0 processing pipeline.

Deep learning-based neuroimaging preprocessing pipeline for structural and functional MRI data.

***IMPORTANT***: The descriptor hardcodes `/opt/DeepPrep/deepprep/deepprep.sh` as the command, so baremetal runs may not work.

DeepPrep always writes its intermediate files to `WorkDir/` in the output directory.
The configuration binds Nipoppy's working directory there, so these files are deleted after a successful run (unless `--keep-workdir` is used), and `WorkDir/` stays empty in the output directory.

## How to report issues/bugs

- **Issue with configuration files**: open an issue in [nipoppy-pipeline-configs](https://github.com/neurodatascience/nipoppy-pipeline-configs/issues) and mention `deepprep 25.1.0`.
- **Issue with the pipeline itself**: report it to the upstream [DeepPrep project](https://github.com/pBFSLab/DeepPrep/issues).

## Changelog

This changelog only covers changes to the configuration files in this bundle. For changes to the pipeline software, see the [upstream release notes](https://github.com/pBFSLab/DeepPrep/releases).

### v2

- Fix wrong entrypoint and config ([#122](https://github.com/neurodatascience/nipoppy-pipeline-configs/pull/122)).
- Add README file ([#73](https://github.com/neurodatascience/nipoppy-pipeline-configs/pull/73)).

### [v1](https://doi.org/10.5281/zenodo.23265963)

- Add XCP-D and recent versions of fMRIPrep, MRIQC, PETPrep, and DeepPrep ([#63](https://github.com/neurodatascience/nipoppy-pipeline-configs/pull/63)).
