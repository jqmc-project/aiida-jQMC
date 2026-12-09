"""Archive and stage an accepted sampling checkpoint with its original CalcJob provenance."""

from __future__ import annotations

import errno
import hashlib
import logging
import shutil
import tempfile
import zipfile
from pathlib import Path

import h5py
from aiida import orm
from aiida.engine import calcfunction
from asyncssh.sftp import SFTPNoSuchFile, SFTPNoSuchPath


def _missing(exc):
    return isinstance(exc, (FileNotFoundError, SFTPNoSuchFile, SFTPNoSuchPath)) or getattr(exc, "errno", None) == errno.ENOENT


def _download(parent, dest, name="restart.h5"):
    """Only a confirmed missing file permits fallback. Recheck stat if the file vanishes during transfer."""
    if parent.is_cleaned:
        return False
    path = f"{parent.get_remote_path()}/{name}"
    with parent.get_authinfo().get_transport() as transport:
        try:
            attributes = transport.get_attribute(path)
            if name == "restart.h5":
                transport.getfile(path, str(dest))
                if dest.stat().st_size != attributes.st_size:
                    raise OSError(f"Incomplete transfer of {path}")
            else:
                transport.gettree(path, str(dest))
        except (OSError, SFTPNoSuchFile, SFTPNoSuchPath) as exc:
            if _missing(exc):
                return False
            try:
                transport.get_attribute(path)
            except (OSError, SFTPNoSuchFile, SFTPNoSuchPath) as probe:
                if _missing(probe):
                    return False
            raise
    return True


def _digest(handle):
    h = hashlib.sha256()
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
        h.update(chunk)
    return h.hexdigest()


def _verify_sampling_file(path, parent):
    """Check the saved rank states against the sampler and counter of the accepted CalcJob."""
    from aiida_jqmc.calculations.jqmc import JOB_TYPES

    calc = parent.creator
    job_type = calc.inputs.parameters["control"]["job_type"]
    drivers = {"mcmc": "MCMC", "lrdmc-tau": "GFMC_t", "lrdmc-bra": "GFMC_n"}
    output = calc.outputs.output_parameters.get_dict()
    count = output.get(JOB_TYPES[job_type].counter_key)
    with h5py.File(path, "r") as checkpoint:
        if "_meta" not in checkpoint or "hamiltonian_data" not in checkpoint:
            raise ValueError(f"CalcJob {calc.pk}: missing checkpoint metadata or Hamiltonian")
        meta = checkpoint["_meta"].attrs
        ranks = {key for key in checkpoint if key.startswith("rank_")}
        expected = {f"rank_{i}" for i in range(len(ranks))}
        if not ranks or ranks != expected or meta.get("mpi_size") != len(ranks):
            raise ValueError(f"CalcJob {calc.pk}: incomplete checkpoint rank set")
        if job_type in drivers and meta.get("driver_type") != drivers[job_type]:
            raise ValueError(f"CalcJob {calc.pk}: checkpoint driver differs from {job_type}")
        for rank in ranks:
            state = checkpoint[rank]
            if {"driver_config", "rng_state", "observables", "walker_state"} - state.keys():
                raise ValueError(f"CalcJob {calc.pk}: incomplete checkpoint for {rank}")
            if job_type in drivers and count is not None and state["driver_config"].attrs.get("mcmc_counter") != count:
                raise ValueError(f"CalcJob {calc.pk}: {rank} does not hold the accepted step counter {count}")


@calcfunction
def archive_checkpoint(parent: orm.RemoteData, retrieved: orm.FolderData | None = None) -> orm.SinglefileData:
    """Snapshot and verify the accepted endpoint before cleaning its source directory."""
    from aiida_jqmc.calculations.jqmc import checkpoint_name

    name = checkpoint_name(parent.creator)
    if retrieved is not None and retrieved.uuid != parent.creator.outputs.retrieved.uuid:
        raise ValueError("Retrieved checkpoint must come from the original parent CalcJob")
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / name
        in_repository = retrieved is not None and name in retrieved.base.repository.list_object_names()
        manifest = {}
        if name == "restart.h5":
            if in_repository:
                with retrieved.base.repository.open(name, mode="rb") as source, path.open("wb") as dest:
                    shutil.copyfileobj(source, dest)
            elif not _download(parent, path):
                raise ValueError(f"CalcJob {parent.creator.pk}: {name} missing remotely and in AiiDA")
            _verify_sampling_file(path, parent)
        else:
            from jqmc._twist_checkpoint import load_twist_checkpoint_manifest

            if in_repository:
                retrieved.base.repository.copy_tree(path, path=name)
            elif not _download(parent, path, name):
                raise ValueError(f"CalcJob {parent.creator.pk}: {name} missing remotely and in AiiDA")
            load_twist_checkpoint_manifest(str(path))
            bundle = path.with_suffix(".zip")
            with zipfile.ZipFile(bundle, "w") as archive:
                for member in sorted(path.rglob("*")):
                    if member.is_file():
                        relative = str(member.relative_to(path))
                        with member.open("rb") as stream:
                            manifest[relative] = {"sha256": _digest(stream), "size": member.stat().st_size}
                        archive.write(member, relative)
            path = bundle
        with path.open("rb") as source:
            digest = _digest(source)
        archive = orm.SinglefileData(path)
        with archive.open(mode="rb") as stored:
            if _digest(stored) != digest:
                raise OSError(f"CalcJob {parent.creator.pk}: checkpoint archive verification failed")
        archive.base.attributes.set_many(
            {
                "checkpoint_sha256": digest,
                "parent_uuid": parent.uuid,
                "layout": name,
                "size": path.stat().st_size,
                "members": manifest,
            }
        )
        return archive


def archive_error(archive, parent):
    if parent is None or archive.base.attributes.get("parent_uuid", None) != parent.uuid:
        return "Checkpoint archive must belong to the same parent_folder"
    if archive.base.attributes.get("layout", None) != "restart.h5":
        return "Precision extension of per-twist directory checkpoints is not supported"
    return None


def stage_checkpoint(parent, archive, folder, destination):
    """Pin the verified bytes before queueing so cleanup cannot race a scheduled job."""
    if error := archive_error(archive, parent):
        raise ValueError(error)
    digest = archive.base.attributes.get("checkpoint_sha256")
    path = Path(folder.get_abs_path(destination))
    path.parent.mkdir(parents=True, exist_ok=True)
    if _download(parent, path):
        with path.open("rb") as stream:
            if _digest(stream) == digest:
                return
        logging.getLogger(__name__).warning(
            "CalcJob %s: remote checkpoint digest changed; restoring its archive", parent.creator.pk
        )
    with archive.open(mode="rb") as stored, path.open("wb") as dest:
        shutil.copyfileobj(stored, dest)
    with path.open("rb") as stream:
        if _digest(stream) != digest:
            path.unlink()
            raise ValueError(f"CalcJob {parent.creator.pk}: no verified restart.h5 remains")
