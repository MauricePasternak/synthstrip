# Standalone SynthStrip

Modified packaging of FreeSurfer 8.2.0's `mri_synthstrip`: callable inference,
individual Typer CLI, and the existing raw-NIfTI masking behavior. Model,
normalization, conforming, and interpolation algorithms are unchanged.

`synthstrip -i input.nii.gz -m mask.nii.gz -g`

Set `SYNTHSTRIP_MODEL_DIR` or pass `--model`. No FreeSurfer installation or
runtime download is required. CPU remains default. Model weights are not
included in this repository.

All or portions of this licensed product (such portions are the "Software")
have been obtained under license from The General Hospital Corporation "MGH"
and are subject to the terms and conditions in [LICENSE.txt](LICENSE.txt).

Please cite Hoopes et al., *SynthStrip: Skull-Stripping for Any Brain Image*,
NeuroImage (2022), https://doi.org/10.1016/j.neuroimage.2022.119474.
