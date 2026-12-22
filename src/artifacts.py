"""Validate destinations and stage all output bytes before publishing files."""
import io
import os
from pathlib import Path
import tempfile
import joblib


def check_outputs(paths, overwrite=False, inputs=()):
    paths = [Path(p).resolve() for p in paths]
    if len(set(paths)) != len(paths):
        raise ValueError("Output paths must be distinct")
    protected = {Path(p).resolve() for p in inputs}
    for path in paths:
        if path in protected:
            raise ValueError("Output must not replace an input")
        if path.exists() and (not overwrite or not path.is_file()):
            raise FileExistsError(f"Output already exists: {path}. Use --overwrite")
    return paths


def csv_bytes(frame):
    return frame.to_csv(index=False).encode("utf-8")


def model_bytes(bundle):
    buffer = io.BytesIO()
    joblib.dump(bundle, buffer)
    return buffer.getvalue()


def write_artifacts(outputs, overwrite=False, inputs=()):
    """No output is touched on validation/serialization failure; roll back publication errors."""
    paths = check_outputs(outputs, overwrite, inputs)
    payloads = list(outputs.values())
    if not all(isinstance(value, bytes) for value in payloads):
        raise ValueError("Serialize all artifacts before publication")
    staged, backups, published = [], {}, []
    try:
        for path, value in zip(paths, payloads):
            path.parent.mkdir(parents=True, exist_ok=True)
            backups[path] = path.read_bytes() if path.exists() else None
            with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".staged-", delete=False) as handle:
                staged.append(Path(handle.name))
                handle.write(value)
        check_outputs(paths, overwrite, inputs)
        for path, stage in zip(paths, staged):
            os.replace(stage, path)
            published.append(path)
    except Exception:
        for path in reversed(published):
            if backups[path] is None:
                path.unlink(missing_ok=True)
            else:
                path.write_bytes(backups[path])
        raise
    finally:
        for stage in staged:
            stage.unlink(missing_ok=True)
