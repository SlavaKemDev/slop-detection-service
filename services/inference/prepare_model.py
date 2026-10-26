"""Install the frozen model from local release files; never download or train."""

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_FILES = {"aic/__init__.py", "aic/model.py", "aic/roi.py"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare(source: Path, checkpoint_a: Path, checkpoint_b: Path, root: Path = ROOT,
            classifier: Path | None = None):
    manifest = json.loads((root / "models/manifest.json").read_text())
    checkpoints = [(checkpoint_a, manifest["checkpoints"]["A"], root / "models/A.pth"),
                   (checkpoint_b, manifest["checkpoints"]["B"], root / "models/B.pth")]
    if classifier is not None:
        metadata = json.loads((root / "models/edit_source/manifest.json").read_text())
        if (metadata["segmenter_release"] != manifest["selected_run"]
                or metadata.get("segmenter_manifest_sha256") != sha256(root / "models/manifest.json")):
            raise ValueError("Classifier and segmenter releases differ")
        if metadata["checkpoint"]["name"] != "best.joblib":
            raise ValueError("Classifier must be the trusted best.joblib artifact")
        checkpoints.append((classifier, metadata["checkpoint"], root / "models/edit_source/best.joblib"))
    inputs = [(source, manifest["source_zip"]), *((path, info) for path, info, _ in checkpoints)]
    for path, expected in inputs:
        if path.stat().st_size != expected["bytes"] or sha256(path) != expected["sha256"]:
            raise ValueError(f"Файл не соответствует замороженному релизу: {path}")
    expected_files = {entry["path"]: entry["sha256"] for entry in manifest["files"]}
    with zipfile.ZipFile(source) as archive:
        files = {name: archive.read(name) for name in MODEL_FILES}
    for name, data in files.items():
        if hashlib.sha256(data).hexdigest() != expected_files[name]:
            raise ValueError(f"Неверная контрольная сумма исходника: {name}")
    targets = {root / "model_code" / name: data for name, data in files.items()}
    for path, data in targets.items():
        if path.exists() and path.read_bytes() != data:
            raise FileExistsError(f"Не перезаписываю изменённый исходник: {path}")
    for checkpoint, expected, target in checkpoints:
        if target.exists() and sha256(target) != expected["sha256"]:
            raise FileExistsError(f"Не перезаписываю другие веса: {target}")
    for path, data in targets.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    for checkpoint, expected, target in checkpoints:
        if target.exists():
            continue
        partial = target.with_suffix(".partial")
        with checkpoint.open("rb") as stream, partial.open("xb") as output:
            shutil.copyfileobj(stream, output)
        if sha256(partial) != expected["sha256"]:
            raise ValueError(f"Ошибка копирования; сохранён файл {partial}")
        partial.replace(target)
    print(f"Готово: {manifest['selected_run']} -> {root / 'models'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="source.zip выбранного модельного релиза")
    parser.add_argument("checkpoint_a", type=Path, help="A.pth выбранного релиза")
    parser.add_argument("checkpoint_b", type=Path, help="B.pth выбранного релиза")
    parser.add_argument("--classifier", type=Path, help="best.joblib классификатора источника изменения")
    args = parser.parse_args()
    prepare(args.source, args.checkpoint_a, args.checkpoint_b, classifier=args.classifier)
