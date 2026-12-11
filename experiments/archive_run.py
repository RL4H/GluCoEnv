"""Pack and verify a complete experiment directory without extracting anything.

The archive includes every regular file, including failed/incomplete results.
Integrity verification does not judge experiment success. Keep private keys and
API credentials outside the run directory; this tool is not a secret scanner.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import tarfile
import sys


CHUNK_BYTES = 1024 * 1024
MANIFEST_NAME = "archive-manifest.json"
MAX_MANIFEST_BYTES = 16 * 1024 * 1024
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}\Z")


def _safe_name(name):
    """Require a canonical, relative POSIX filename, also safe on Windows."""
    if not isinstance(name, str) or not name or "\\" in name:
        raise ValueError(f"unsafe archive filename: {name!r}")
    if any(ord(character) < 32 or ord(character) == 127 for character in name):
        raise ValueError("archive filenames cannot contain control characters")
    parts = name.split("/")
    if (PurePosixPath(name).is_absolute() or any(part in ("", ".", "..") for part in parts)
            or re.match(r"^[A-Za-z]:", name)):
        raise ValueError(f"unsafe archive filename: {name!r}")
    return name


def _open_regular(path):
    """Open a regular file without following a final-component symlink."""
    path = Path(path)
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode):
        raise ValueError(f"expected regular file, found symlink/special file: {path}")
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    stream = os.fdopen(descriptor, "rb")
    after = os.fstat(stream.fileno())
    if not stat.S_ISREG(after.st_mode) or (before.st_dev, before.st_ino) != (after.st_dev, after.st_ino):
        stream.close()
        raise ValueError(f"file changed while opening: {path}")
    return stream


def _hash_stream(stream):
    digest = hashlib.sha256()
    size = 0
    while True:
        chunk = stream.read(CHUNK_BYTES)
        if not chunk:
            break
        digest.update(chunk)
        size += len(chunk)
    return digest.hexdigest(), size


def _hash_file(path):
    with _open_regular(path) as stream:
        return _hash_stream(stream)[0]


def _sidecar_path(archive):
    return Path(str(archive) + ".sha256")


def _files(root):
    paths = []
    def visit(directory):
        with os.scandir(directory) as entries:
            ordered = sorted(entries, key=lambda entry: entry.name)
        for entry in ordered:
            metadata = entry.stat(follow_symlinks=False)
            relative = Path(entry.path).relative_to(root).as_posix()
            _safe_name(relative)
            if stat.S_ISDIR(metadata.st_mode):
                visit(Path(entry.path))
            elif stat.S_ISREG(metadata.st_mode):
                paths.append(Path(entry.path))
            else:
                raise ValueError(f"run contains a symlink or special file: {relative}")
    visit(root)
    return sorted(paths, key=lambda path: path.relative_to(root).as_posix())


class _HashingReader:
    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()
        self.size = 0

    def read(self, size):
        # tarfile supplies bounded positive sizes; cap them defensively too.
        data = self.stream.read(min(size, CHUNK_BYTES))
        self.digest.update(data)
        self.size += len(data)
        return data


def _tar_info(name, size):
    entry = tarfile.TarInfo(name)
    entry.size = size
    entry.mode = 0o644
    entry.mtime = 0
    return entry


def _signature(metadata):
    return (metadata.st_dev, metadata.st_ino, metadata.st_mode, metadata.st_size,
            metadata.st_mtime_ns, metadata.st_ctime_ns)


def pack(run_directory, archive_path):
    requested_root = Path(run_directory)
    if not stat.S_ISDIR(requested_root.lstat().st_mode):
        raise ValueError("run directory must be a directory, not a symlink")
    root = requested_root.resolve(strict=True)
    requested_archive = Path(archive_path)
    if os.path.lexists(requested_archive) or os.path.lexists(_sidecar_path(requested_archive)):
        raise FileExistsError("refusing to overwrite an archive or its SHA256 sidecar")
    archive = requested_archive.resolve()
    _safe_name(archive.name)
    sidecar = _sidecar_path(archive)
    if archive.is_relative_to(root):
        raise ValueError("archive must be outside the input directory to avoid recursive inclusion")
    if os.path.lexists(archive) or os.path.lexists(sidecar):
        raise FileExistsError("refusing to overwrite an archive or its SHA256 sidecar")
    paths = _files(root)
    initial_state = {path: _signature(path.lstat()) for path in paths}
    archive.parent.mkdir(parents=True, exist_ok=True)
    created_archive = created_sidecar = False
    entries = []
    try:
        with archive.open("xb") as raw:
            created_archive = True
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed:
                with tarfile.open(fileobj=compressed, mode="w|", format=tarfile.PAX_FORMAT) as bundle:
                    for path in paths:
                        name = _safe_name("run/" + path.relative_to(root).as_posix())
                        with _open_regular(path) as stream:
                            before = os.fstat(stream.fileno())
                            if _signature(before) != initial_state[path]:
                                raise ValueError(f"input changed before packing: {name}")
                            reader = _HashingReader(stream)
                            bundle.addfile(_tar_info(name, before.st_size), fileobj=reader)
                            after = os.fstat(stream.fileno())
                        if (reader.size != before.st_size or
                                (before.st_size, before.st_mtime_ns, before.st_ctime_ns) !=
                                (after.st_size, after.st_mtime_ns, after.st_ctime_ns)):
                            raise ValueError(f"input changed during packing: {name}")
                        entries.append({"path": name, "size": reader.size, "sha256": reader.digest.hexdigest()})
                    # Do not silently omit newly created files during an active run.
                    if paths != _files(root) or any(_signature(path.lstat()) != initial_state[path] for path in paths):
                        raise ValueError("run directory changed during packing; stop the run before export")
                    manifest = {"schema_version": 1, "kind": "glucoenv-complete-run-archive",
                                "source_directory_name": root.name, "file_count": len(entries),
                                "experiment_status": "not_evaluated", "files": entries}
                    content = (json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
                    if len(content) > MAX_MANIFEST_BYTES:
                        raise ValueError("file manifest exceeds the 16 MiB metadata limit")
                    bundle.addfile(_tar_info(MANIFEST_NAME, len(content)), io.BytesIO(content))
        digest = _hash_file(archive)
        with sidecar.open("x", encoding="utf-8") as stream:
            created_sidecar = True
            stream.write(f"{digest}  {archive.name}\n")
    except BaseException:
        if created_sidecar:
            sidecar.unlink(missing_ok=True)
        if created_archive:
            archive.unlink(missing_ok=True)
        raise
    return {"status": "packed", "archive": str(archive), "sha256_sidecar": str(sidecar),
            "archive_sha256": digest, "file_count": len(entries),
            "uncompressed_file_bytes": sum(entry["size"] for entry in entries),
            "experiment_status": "not_evaluated"}


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON manifest key: {key}")
        result[key] = value
    return result


def _expected_manifest(manifest):
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise ValueError("unsupported or missing archive manifest version")
    if manifest.get("kind") != "glucoenv-complete-run-archive" or not isinstance(manifest.get("files"), list):
        raise ValueError("invalid archive file manifest")
    expected = {}
    order = []
    for entry in manifest["files"]:
        if not isinstance(entry, dict) or set(entry) != {"path", "size", "sha256"}:
            raise ValueError("invalid file record in manifest")
        name = _safe_name(entry["path"])
        if not name.startswith("run/") or name in expected:
            raise ValueError("duplicate or invalid manifest filename")
        if type(entry["size"]) is not int or entry["size"] < 0:
            raise ValueError("manifest file size must be a nonnegative integer")
        if not isinstance(entry["sha256"], str) or not SHA256_PATTERN.fullmatch(entry["sha256"]):
            raise ValueError("manifest file SHA256 is invalid")
        expected[name] = {"size": entry["size"], "sha256": entry["sha256"]}
        order.append(name)
    if order != sorted(order) or type(manifest.get("file_count")) is not int or manifest["file_count"] != len(expected):
        raise ValueError("manifest file list must be sorted and have the declared count")
    return expected


def verify(archive_path):
    archive = Path(archive_path)
    # Inspect before resolving so a symlink archive itself is rejected.
    with _open_regular(archive):
        pass
    sidecar = _sidecar_path(archive)
    with _open_regular(sidecar) as stream:
        content = stream.read(4097)
    if len(content) > 4096:
        raise ValueError("SHA256 sidecar is oversized")
    text = content.decode("utf-8")
    fields = text.removesuffix("\n").split("  ")
    if len(fields) != 2 or not SHA256_PATTERN.fullmatch(fields[0]) or fields[1] != archive.name:
        raise ValueError("invalid SHA256 sidecar or archive filename mismatch")
    archive_digest = _hash_file(archive)
    if archive_digest != fields[0]:
        raise ValueError("archive SHA256 does not match its sidecar")
    observed, names, manifest = {}, set(), None
    with _open_regular(archive) as stream, gzip.GzipFile(fileobj=stream, mode="rb") as compressed:
        with tarfile.open(fileobj=compressed, mode="r|") as bundle:
            for entry in bundle:
                name = _safe_name(entry.name)
                if name in names:
                    raise ValueError(f"duplicate archive filename: {name}")
                names.add(name)
                if entry.type not in (tarfile.REGTYPE, tarfile.AREGTYPE) or entry.issparse() or entry.size < 0:
                    raise ValueError(f"archive contains a non-regular file: {name}")
                if name != MANIFEST_NAME and not name.startswith("run/"):
                    raise ValueError(f"unexpected archive member: {name}")
                source = bundle.extractfile(entry)
                if source is None:
                    raise ValueError(f"missing payload: {name}")
                with source:
                    if name == MANIFEST_NAME:
                        if entry.size > MAX_MANIFEST_BYTES:
                            raise ValueError("archive manifest exceeds the metadata size limit")
                        manifest = json.loads(source.read(MAX_MANIFEST_BYTES + 1), object_pairs_hook=_unique_object)
                    else:
                        digest, size = _hash_stream(source)
                        if size != entry.size:
                            raise ValueError(f"truncated archive file: {name}")
                        observed[name] = {"size": size, "sha256": digest}
            # Read through gzip EOF to validate its CRC and reject appended tar
            # archives/hidden payload after the normal zero-filled tar padding.
            while True:
                trailing = bundle.fileobj.read(CHUNK_BYTES)
                if not trailing:
                    break
                if trailing.strip(b"\0"):
                    raise ValueError("unexpected data after the tar end marker")
    expected = _expected_manifest(manifest)
    if observed.keys() != expected.keys():
        raise ValueError("archive file count/names do not match its manifest (missing or extra files)")
    for name in expected:
        if observed[name] != expected[name]:
            raise ValueError(f"file size/SHA256 does not match manifest: {name}")
    return {"status": "integrity_verified", "archive": str(archive.resolve()),
            "archive_sha256": archive_digest, "file_count": len(observed),
            "uncompressed_file_bytes": sum(entry["size"] for entry in observed.values()),
            "experiment_status": "not_evaluated"}


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    packing = commands.add_parser("pack", help="archive every regular file in a stopped run directory")
    packing.add_argument("run_directory", type=Path)
    packing.add_argument("archive", type=Path)
    checking = commands.add_parser("verify", help="verify sidecar and all files without extracting")
    checking.add_argument("archive", type=Path)
    args = cli.parse_args(argv)
    try:
        result = pack(args.run_directory, args.archive) if args.command == "pack" else verify(args.archive)
    except (OSError, ValueError, tarfile.TarError, UnicodeError) as error:
        print(json.dumps({"status": "failed", "error_type": type(error).__name__, "error": str(error)}), file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
