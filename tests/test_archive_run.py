"""Complete-run archives preserve failures and reject corruption/unsafe members."""
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile

import pytest

from experiments import archive_run


def sidecar(archive):
    checksum = hashlib.sha256(archive.read_bytes()).hexdigest()
    Path(str(archive) + ".sha256").write_text(f"{checksum}  {archive.name}\n")


def manifest_for(members):
    files = [{"path": name, "size": len(content), "sha256": hashlib.sha256(content).hexdigest()}
             for name, content in members]
    return {"schema_version": 1, "kind": "glucoenv-complete-run-archive",
            "file_count": len(files), "files": sorted(files, key=lambda item: item["path"])}


def make_archive(path, members, manifest=None):
    with tarfile.open(path, "w:gz") as bundle:
        for name, content in members:
            entry = tarfile.TarInfo(name)
            entry.size = len(content)
            bundle.addfile(entry, io.BytesIO(content))
        if manifest is not None:
            payload = json.dumps(manifest).encode()
            entry = tarfile.TarInfo(archive_run.MANIFEST_NAME)
            entry.size = len(payload)
            bundle.addfile(entry, io.BytesIO(payload))
    sidecar(path)


def test_roundtrip_includes_failed_incomplete_logs_and_binary_outputs(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    files = {"manifest.json": b'{"status":"failed","jobs":[{"status":"not_run_budget"}]}',
             "stderr.log": b"CUDA out of memory\n", "results.csv": b"job,status\n1,failed\n",
             "nested/checkpoint.pt": bytes(range(256)) * 10000,
             "nested/traces.npz": b"PK\x03\x04binary-array-payload",
             "empty.log": b""}
    for name, content in files.items():
        path = run / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    archive = tmp_path / "complete.tar.gz"
    packed = archive_run.pack(run, archive)
    verified = archive_run.verify(archive)
    assert packed["file_count"] == verified["file_count"] == len(files)
    assert packed["archive_sha256"] == verified["archive_sha256"]
    assert verified["status"] == "integrity_verified"
    assert verified["experiment_status"] == "not_evaluated"
    assert verified["uncompressed_file_bytes"] == sum(map(len, files.values()))
    with tarfile.open(archive, "r:gz") as bundle:
        assert set(bundle.getnames()) == {"run/" + name for name in files} | {archive_run.MANIFEST_NAME}
        for name, content in files.items():
            assert bundle.extractfile("run/" + name).read() == content
    assert all((run / name).read_bytes() == content for name, content in files.items())


def test_compressed_archive_tampering_fails_whole_archive_digest(tmp_path):
    archive = tmp_path / "bad.tar.gz"
    make_archive(archive, [("run/a.log", b"before")], manifest_for([("run/a.log", b"before")]))
    with archive.open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="sidecar"):
        archive_run.verify(archive)


def test_file_tampering_fails_even_if_outer_checksum_is_updated(tmp_path):
    archive = tmp_path / "bad.tar.gz"
    make_archive(archive, [("run/a.log", b"after")], manifest_for([("run/a.log", b"before")]))
    with pytest.raises(ValueError, match="match manifest"):
        archive_run.verify(archive)


@pytest.mark.parametrize("is_directory", [False, True])
def test_source_symlinks_are_rejected(tmp_path, is_directory):
    run = tmp_path / "run"
    run.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir() if is_directory else outside.write_text("keep")
    (run / "linked").symlink_to(outside, target_is_directory=is_directory)
    archive = tmp_path / "bad.tar.gz"
    with pytest.raises(ValueError, match="symlink"):
        archive_run.pack(run, archive)
    assert not archive.exists()
    assert outside.exists()


def test_source_root_symlink_is_rejected(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    linked = tmp_path / "linked"
    linked.symlink_to(run, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        archive_run.pack(linked, tmp_path / "bad.tar.gz")


def test_archive_cannot_be_created_inside_input(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    with pytest.raises(ValueError, match="outside"):
        archive_run.pack(run, run / "output" / "bad.tar.gz")
    assert not (run / "output").exists()


def test_archive_and_sidecar_refuse_overwrite(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    archive = tmp_path / "complete.tar.gz"
    archive_run.pack(run, archive)
    original = archive.read_bytes()
    with pytest.raises(FileExistsError):
        archive_run.pack(run, archive)
    assert archive.read_bytes() == original
    orphan_sidecar = tmp_path / "orphan.tar.gz.sha256"
    orphan_sidecar.write_text("keep")
    with pytest.raises(FileExistsError):
        archive_run.pack(run, tmp_path / "orphan.tar.gz")
    assert orphan_sidecar.read_text() == "keep"


def test_dangling_archive_symlink_refuses_overwrite(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    missing = tmp_path / "not-created.tar.gz"
    archive = tmp_path / "linked.tar.gz"
    archive.symlink_to(missing)
    with pytest.raises(FileExistsError):
        archive_run.pack(run, archive)
    assert archive.is_symlink() and not missing.exists()


@pytest.mark.parametrize("name", ["/run/absolute", "run/../escape", "run/./x", "run//x", "run\\x", "C:/escape"])
def test_unsafe_archive_paths_rejected_without_extraction(tmp_path, name):
    archive = tmp_path / "unsafe.tar.gz"
    make_archive(archive, [(name, b"unsafe")], manifest_for([(name, b"unsafe")]))
    with pytest.raises(ValueError, match="unsafe"):
        archive_run.verify(archive)
    assert not (tmp_path / "escape").exists()


def test_duplicate_archive_member_rejected(tmp_path):
    archive = tmp_path / "duplicate.tar.gz"
    make_archive(archive, [("run/x", b"one"), ("run/x", b"two")], manifest_for([("run/x", b"one")]))
    with pytest.raises(ValueError, match="duplicate archive"):
        archive_run.verify(archive)


@pytest.mark.parametrize("payload,declared", [
    ([("run/a", b"a"), ("run/extra", b"extra")], [("run/a", b"a")]),
    ([("run/a", b"a")], [("run/a", b"a"), ("run/missing", b"missing")]),
])
def test_missing_or_extra_payload_rejected(tmp_path, payload, declared):
    archive = tmp_path / "mismatch.tar.gz"
    make_archive(archive, payload, manifest_for(declared))
    with pytest.raises(ValueError, match="count/names"):
        archive_run.verify(archive)


def test_symlink_tar_member_rejected(tmp_path):
    archive = tmp_path / "link.tar.gz"
    with tarfile.open(archive, "w:gz") as bundle:
        entry = tarfile.TarInfo("run/link")
        entry.type = tarfile.SYMTYPE
        entry.linkname = "/etc/passwd"
        bundle.addfile(entry)
    sidecar(archive)
    with pytest.raises(ValueError, match="non-regular"):
        archive_run.verify(archive)


def test_appended_tar_payload_rejected_even_with_updated_checksum(tmp_path):
    archive = tmp_path / "appended.tar.gz"
    make_archive(archive, [], manifest_for([]))
    # gzip accepts concatenated members. Verify must read past the first tar's
    # end padding and reject a hidden second archive rather than ignore it.
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w") as bundle:
        entry = tarfile.TarInfo("run/hidden")
        entry.size = 6
        bundle.addfile(entry, io.BytesIO(b"hidden"))
    with archive.open("ab") as stream:
        stream.write(gzip.compress(payload.getvalue()))
    sidecar(archive)
    with pytest.raises(ValueError, match="after the tar"):
        archive_run.verify(archive)


def test_hashing_uses_bounded_stream_reads():
    class GuardedReader(io.BytesIO):
        def read(self, size=-1):
            assert 0 < size <= archive_run.CHUNK_BYTES
            return super().read(size)
    content = b"x" * (archive_run.CHUNK_BYTES + 100)
    digest, size = archive_run._hash_stream(GuardedReader(content))
    assert digest == hashlib.sha256(content).hexdigest()
    assert size == len(content)


def test_changed_run_aborts_and_removes_own_partial_archive(tmp_path, monkeypatch):
    run = tmp_path / "run"
    run.mkdir()
    payload = run / "file.log"
    payload.write_text("before")
    archive = tmp_path / "partial.tar.gz"
    original_read = archive_run._HashingReader.read
    changed = False
    def changing_read(self, size):
        nonlocal changed
        result = original_read(self, size)
        if not changed:
            payload.write_text("after!")
            changed = True
        return result
    monkeypatch.setattr(archive_run._HashingReader, "read", changing_read)
    with pytest.raises(ValueError, match="changed during"):
        archive_run.pack(run, archive)
    assert not archive.exists()
    assert not Path(str(archive) + ".sha256").exists()
    assert payload.read_text() == "after!"


def test_cli_does_not_call_a_failed_experiment_successful(tmp_path, capsys):
    run = tmp_path / "run"
    run.mkdir()
    (run / "manifest.json").write_text('{"status":"failed"}')
    archive = tmp_path / "run.tar.gz"
    assert archive_run.main(["pack", str(run), str(archive)]) == 0
    assert archive_run.main(["verify", str(archive)]) == 0
    messages = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert messages[-1]["status"] == "integrity_verified"
    assert messages[-1]["experiment_status"] == "not_evaluated"
