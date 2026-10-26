import hashlib
import json
import zipfile

import pytest

from services.inference.prepare_model import MODEL_FILES, prepare


@pytest.fixture
def release(tmp_path):
    source = tmp_path / "source.zip"
    checkpoints = [tmp_path / name for name in ("A.pth", "B.pth")]
    for p in checkpoints:
        p.write_bytes(p.name.encode())
    with zipfile.ZipFile(source, "w") as archive:
        for name in MODEL_FILES:
            archive.writestr(name, b"# test source\n")
        archive.writestr("../../escape.py", b"not extracted")
    root = tmp_path / "service"
    (root / "models").mkdir(parents=True)
    info = lambda p: {"name": p.name, "bytes": p.stat().st_size,
                      "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    manifest = dict(source_zip=info(source), checkpoints={n: info(p) for n, p in zip(("A", "B"), checkpoints)},
                    selected_run="test", files=[
                        {"path": name, "sha256": hashlib.sha256(b"# test source\n").hexdigest()}
                        for name in MODEL_FILES])
    (root / "models/manifest.json").write_text(json.dumps(manifest))
    return source, *checkpoints, root


def test_prepare_verified_model_idempotently(release):
    source, a, b, root = release
    prepare(source, a, b, root)
    prepare(source, a, b, root)
    assert (root / "models/A.pth").read_bytes() == a.read_bytes()
    assert (root / "models/B.pth").read_bytes() == b.read_bytes()
    assert {p.relative_to(root / "model_code").as_posix()
            for p in (root / "model_code").rglob("*.py")} == MODEL_FILES
    assert not (root.parent / "escape.py").exists()


@pytest.mark.parametrize("which", [1, 2])
def test_reject_wrong_weights_without_writing(release, which):
    source, a, b, root = release
    release[which].write_bytes(b"other-weights")
    with pytest.raises(ValueError):
        prepare(source, a, b, root)
    assert not (root / "model_code").exists()
    assert not (root / "models/A.pth").exists()


def test_preserve_local_code_edits(release):
    source, a, b, root = release
    prepare(source, a, b, root)
    model = root / "model_code/aic/model.py"
    model.write_text("# local changes\n")
    with pytest.raises(FileExistsError):
        prepare(source, a, b, root)
    assert model.read_text() == "# local changes\n"


def test_prepare_classifier_verified_before_any_install(release):
    source, a, b, root = release
    directory = root / "models/edit_source"
    directory.mkdir()
    classifier = root.parent / "best.joblib"
    classifier.write_bytes(b"classifier")
    manifest = json.loads((root / "models/manifest.json").read_text())
    metadata = dict(segmenter_release=manifest["selected_run"],
                    segmenter_manifest_sha256=hashlib.sha256((root / "models/manifest.json").read_bytes()).hexdigest(),
                    checkpoint=dict(
        name="best.joblib", bytes=classifier.stat().st_size,
        sha256=hashlib.sha256(classifier.read_bytes()).hexdigest()))
    (directory / "manifest.json").write_text(json.dumps(metadata))
    classifier.write_bytes(b"tampered")
    with pytest.raises(ValueError):
        prepare(source, a, b, root, classifier=classifier)
    assert not (root / "model_code").exists()
    assert not (root / "models/A.pth").exists()
    classifier.write_bytes(b"classifier")
    prepare(source, a, b, root, classifier=classifier)
    prepare(source, a, b, root, classifier=classifier)
    assert (directory / "best.joblib").read_bytes() == b"classifier"
