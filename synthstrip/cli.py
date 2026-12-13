"""Typer interface preserving the existing wrapper's raw NIfTI dtype/scaling."""

import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Annotated

import typer

from ._nifti import Geometry, resolved_input

app = typer.Typer(
    add_completion=False,
    pretty_exceptions_enable=False,
    context_settings={"help_option_names": ["-h", "--help"]},
)


def version_callback(value: bool):
    if value:
        typer.echo("SynthStrip FreeSurfer 8.2.0; standalone 0.1.0")
        raise typer.Exit()


def masked_image(source, mask_path, output):
    import nibabel as nib
    import numpy as np

    image = nib.load(source)
    mask = nib.load(mask_path).get_fdata().round().astype(np.uint8)
    raw = image.dataobj.get_unscaled()
    while mask.ndim < raw.ndim:
        mask = mask[..., np.newaxis]
    result = nib.Nifti1Image(raw * mask, image.affine, image.header)
    result.header.set_slope_inter(image.dataobj.slope, image.dataobj.inter)
    nib.save(result, output)


@app.command()
def main(
    image: Annotated[Path, typer.Option("-i", "--image", exists=True, dir_okay=False)],
    geometry: Geometry = "auto",
    out: Annotated[Path | None, typer.Option("-o", "--out")] = None,
    mask: Annotated[Path | None, typer.Option("-m", "--mask")] = None,
    sdt: Annotated[Path | None, typer.Option("-d", "--sdt")] = None,
    gpu: Annotated[bool, typer.Option("-g", "--gpu", help="Use GPU; CPU by default")] = False,
    border: Annotated[float, typer.Option("-b", "--border")] = 1,
    threads: Annotated[int | None, typer.Option("-t", "--threads", min=1)] = None,
    fill: Annotated[
        float | None, typer.Option("-f", "--fill", help="Accepted for compatibility; raw masking uses zero")
    ] = None,
    no_csf: Annotated[bool, typer.Option("--no-csf")] = False,
    model: Annotated[Path | None, typer.Option("--model", dir_okay=False)] = None,
    version: Annotated[bool, typer.Option("-v", "--version", callback=version_callback, is_eager=True)] = False,
):
    """Skull stripping with original SynthStrip weights; preserves raw dtype/scaling."""
    if not any((out, mask, sdt)):
        raise typer.BadParameter("provide at least one -o, -m, or -d output")
    if model is None:
        directory = Path(os.environ.get("SYNTHSTRIP_MODEL_DIR") or Path(__file__).resolve().parents[1] / "models")
        model = directory / ("synthstrip.nocsf.1.pt" if no_csf else "synthstrip.1.pt")
    if not model.is_file():
        raise typer.BadParameter(f"missing weights: {model}; run scripts/prepare-models")
    from synthstrip.inference import run

    try:
        with resolved_input(image, geometry) as source, TemporaryDirectory(prefix="synthstrip-") as tmp:
            internal_mask = Path(tmp) / "mask.nii.gz"
            internal_sdt = Path(tmp) / "sdt.nii.gz" if sdt else None
            run(
                SimpleNamespace(
                    image=str(source),
                    mask=str(internal_mask),
                    sdt=str(internal_sdt) if sdt else None,
                    gpu=gpu,
                    border=border,
                    threads=threads,
                    model=str(model),
                )
            )
            if out:
                masked_image(source, internal_mask, out)
            if mask:
                shutil.copyfile(internal_mask, mask)
            if sdt:
                shutil.copyfile(internal_sdt, sdt)
    except (OSError, ValueError, RuntimeError) as error:
        typer.echo(f"synthstrip: {error}", err=True)
        raise typer.Exit(1) from error
