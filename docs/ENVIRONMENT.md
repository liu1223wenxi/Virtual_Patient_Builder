# Environment record and recreation

Continue using the existing `isaac` environment. Preparing these final stages
does not require installing or upgrading anything. The root `requirements.txt`
records observed direct-package versions; it is not a full transitive/platform
lock. `environment.yml` is a recreation recipe, not an instruction to replace the
current shared environment.

Observed working setup before unified-app acceptance:

- Windows; Python 3.11.18 in the user's Miniconda `isaac` environment.
- i4h-digital-twin checkout HEAD: `e89bee7c013fe0f67e40def7e942dd402b4137b3`.
- patient-digital-twin 0.1.0 and xray-simulator 0.1.0.
- NumPy 2.4.6; SciPy 1.17.1; NiBabel 5.5.0; scikit-image 0.26.0.
- Matplotlib 3.11.2; VTK 9.7.2; Trimesh 5.2.2; usd-core 26.11; PyYAML 6.0.4.

The upstream patient module's pyproject pins its sensor-simulation dependency to
commit `d7d3f2976ab306a531730772c1d4fa221d6e2247`. The local editable install follows
the actual checkout, so keep its source available. The final report captures the
versions and source hashes actually used when you run it.

## Recreate later on another setup

This is a reference procedure; do not run it inside the current working
environment merely to finish steps 13/14. Obtain the same upstream source checkout
at `external/i4h-digital-twin/`, preserve the required Bundle or reproduce earlier
learning outputs, then run from this project root:

```bat
conda env create -n vpb-repro -f environment.yml
conda activate vpb-repro
python -m pip check
python app.py --help
```

The explicit `-n vpb-repro` avoids reusing the current shared environment name.
The environment recipe's pip section reads `requirements.txt` relative to the
project-root working directory. Source-dependency installation requires network
access and the versions must be available for the target platform. A matching
Python dependency set does not guarantee identical GPU rendering.

To check core logic without patient data or rendering:

```bat
python -m unittest discover -s tests -v
```

Those checks use analytic solid/cavity meshes, strict configuration/preset
validation and non-rendered VTK actors. Actual Bundle validation and GUI evidence
are handled separately by the application and step 14.
