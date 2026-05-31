# Final Assessment — Cat Detection v2

**Emergency submission note:** This PR prioritises a reproducible, CLI-compliant Docker container. Week-2 training improvements and the ONNX artifact can be added after Colab export without changing the container interface.

## Build

From the repository root:

```bash
docker build -t elvinnasirov/cat-detector:final -f container/Dockerfile .
```

## Test `info`

```bash
docker run --rm elvinnasirov/cat-detector:final info
```

## Test `predict`

```bash
docker run --rm -v /absolute/path/to/input:/data/input:ro -v /absolute/path/to/output:/data/output elvinnasirov/cat-detector:final predict
```

On Windows PowerShell, use your absolute paths, for example:

```powershell
docker run --rm -v C:\path\to\input:/data/input:ro -v C:\path\to\output:/data/output elvinnasirov/cat-detector:final predict
```

## Image for leaderboard

```bash
docker pull elvinnasirov/cat-detector:final
```

- **Image:** `elvinnasirov/cat-detector:final`
- **Student:** Elvin Nasirov

## Model artifact

Place the exported ONNX file at `container/models/best.onnx` before the final Docker build when it is available from Colab training/export.

Without `best.onnx`, the container still runs `predict` and writes one empty row per image (`image.jpg,,,,,,`) so the CSV schema stays valid.

## Repository layout

```
container/
  Dockerfile
  STUDENT.json
  requirements.txt
  app/
    __init__.py
    cli.py
    detector.py
  models/
    best.onnx   # optional at commit time; include in image when ready
m6-09-assessment.ipynb
```
