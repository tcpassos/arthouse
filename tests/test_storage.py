"""storage: where the models and the data are, and what the chat installed."""
from __future__ import annotations

import pytest

from arthouse import server, storage


def _mounts(tmp_path, lines):
    path = tmp_path / "mounts"
    path.write_text("".join(f"dev {point} {fs} rw 0 0\n" for point, fs in lines))
    return str(path)


def test_this_computer_outside_a_container(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "in_container", lambda env: False)
    out = storage.place(tmp_path, env={})
    assert out["on"] == "this computer's disk"
    assert out["kept"] == storage.KEPT_COMPUTER
    assert out["size_gb"] >= out["free_gb"]


def test_runpod_global_models_and_network_data(tmp_path):
    work = tmp_path / "workspace"
    work.mkdir()
    glob = tmp_path / "workspace-global" / "models"
    glob.mkdir(parents=True)
    link = work / "models"
    link.symlink_to(glob)
    mounts = _mounts(tmp_path, [("/", "overlay"), (str(work), "fuse"),
                                (str(tmp_path / "workspace-global"), "fuse.geesefs")])
    env = {"RUNPOD_POD_ID": "x", "RUNPOD_VOLUME_ID": "vol1", "COMFY_MODELS_OBJECT_STORE": "1"}
    out = storage.report(link, work / "arthouse", env=env, mounts_file=mounts)
    assert out["models"]["on"] == "Runpod Global volume"
    assert out["models"]["real_path"] == str(glob)
    assert "size_gb" not in out["models"]
    assert out["your_data"]["on"] == "Runpod Network volume"
    assert out["your_data"]["kept"] == storage.KEPT_VOLUME
    assert "size_gb" not in out["your_data"]  # a shared file system's size is not the volume's
    assert "missing" not in out


@pytest.mark.parametrize("env, on, kept", [
    ({"RUNPOD_POD_ID": "x"}, "the pod's own disk", "lost when the pod stops"),
    ({"VAST_CONTAINERLABEL": "C.1"}, "the instance's own disk",
     "kept when the instance stops, lost when it is destroyed"),
])
def test_no_volume(tmp_path, env, on, kept):
    out = storage.place(tmp_path, env=env, mounts_file=_mounts(tmp_path, [("/", "overlay")]))
    assert (out["on"], out["kept"]) == (on, kept)


def test_another_provider_names_the_mount(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "in_container", lambda env: True)
    mounts = _mounts(tmp_path, [("/", "overlay"), (str(tmp_path), "ext4")])
    out = storage.place(tmp_path / "data", env={}, mounts_file=mounts)
    assert out["on"] == f"the volume or folder attached at {tmp_path}"


def test_runpod_volume_disk_is_lost_on_delete(tmp_path):
    mounts = _mounts(tmp_path, [("/", "overlay"), (str(tmp_path), "xfs")])
    out = storage.place(tmp_path, env={"RUNPOD_POD_ID": "x"}, mounts_file=mounts)
    assert out["on"] == "the pod's volume disk"
    assert out["kept"] == "kept when the pod stops, lost when it is deleted"


def test_runpod_network_volume_over_nfs(tmp_path):
    mounts = _mounts(tmp_path, [("/", "overlay"), (str(tmp_path), "nfs4")])
    env = {"RUNPOD_POD_ID": "x", "RUNPOD_VOLUME_ID": "vol1"}
    assert storage.place(tmp_path, env=env, mounts_file=mounts)["on"] == "Runpod Network volume"


def test_runpod_volume_disk_over_nfs_is_lost_on_delete(tmp_path):
    path = tmp_path / "mounts"
    path.write_text("overlay / overlay rw 0 0\n"
                    f"host.runpod.net:/runpodfs/podvolumes/a32/pod1 {tmp_path} nfs4 rw 0 0\n")
    out = storage.place(tmp_path, env={"RUNPOD_POD_ID": "pod1"}, mounts_file=str(path))
    assert out["on"] == "the pod's volume disk"
    assert out["kept"] == "kept when the pod stops, lost when it is deleted"
    assert "size_gb" in out
    other = storage.place(tmp_path, env={"RUNPOD_POD_ID": "pod2", "RUNPOD_VOLUME_ID": "vol1"},
                          mounts_file=str(path))
    assert other["on"] == "Runpod Network volume"


def test_runpod_volume_disk_on_a_shared_file_system_is_lost_on_delete(tmp_path):
    # As mounted on a pod with its own volume in EU-SE-1.
    path = tmp_path / "mounts"
    path.write_text("overlay / overlay rw 0 0\n"
                    f"mfs\\043eu-se-1.runpod.net:9421 {tmp_path} fuse rw 0 0\n")
    out = storage.place(tmp_path, env={"RUNPOD_POD_ID": "pod1"}, mounts_file=str(path))
    assert out["on"] == "the pod's volume disk"
    assert out["kept"] == "kept when the pod stops, lost when it is deleted"
    assert "size_gb" not in out  # the cluster's size


def test_mount_points_with_escaped_spaces(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "in_container", lambda env: True)
    folder = tmp_path / "my disk"
    folder.mkdir()
    path = tmp_path / "mounts"
    path.write_text(f"dev / overlay rw 0 0\ndev {str(folder).replace(' ', chr(92) + '040')} ext4 rw 0 0\n")
    out = storage.place(folder, env={}, mounts_file=str(path))
    assert out["on"] == f"the volume or folder attached at {folder}"


def test_records_survive_and_dedupe(tmp_path):
    storage.record_package(tmp_path, "wan22")
    storage.record_package(tmp_path, "wan22")
    storage.record_file(tmp_path, kind="lora", folder="loras", name="a.safetensors",
                        url="https://civitai.com/api/download/models/1")
    names, files = storage.recorded(tmp_path)
    assert names == ["wan22"]
    assert files == [{"kind": "lora", "folder": "loras", "file": "a.safetensors",
                      "url": "https://civitai.com/api/download/models/1"}]


def test_a_broken_list_reads_as_empty(tmp_path):
    (tmp_path / storage.FILE_NAME).write_text("{nope")
    assert storage.recorded(tmp_path) == ([], [])
    storage.record_package(tmp_path, "video")
    assert storage.recorded(tmp_path)[0] == ["video"]


def _server(tmp_path, monkeypatch):
    models = tmp_path / "models"
    (models / "loras").mkdir(parents=True)
    (models / "loras" / "here.safetensors").write_bytes(b"x")
    data = tmp_path / "data"
    monkeypatch.setenv("ARTHOUSE_DATA_DIR", str(data))
    monkeypatch.setenv("ARTHOUSE_COMFYUI_MODELS_DIR", str(models))
    monkeypatch.setattr(server, "_settings", None)
    monkeypatch.setattr(server, "_packages", None)
    storage.record_file(data, kind="lora", folder="loras", name="here.safetensors",
                        url="https://a/1", models=models)
    storage.record_file(data, kind="lora", folder="loras", name="gone.safetensors",
                        url="https://a/2", models=models)
    storage.record_package(data, "areas", models=models)
    return models, data


def test_a_file_removed_from_the_same_folder_is_not_offered_back(tmp_path, monkeypatch):
    models, _ = _server(tmp_path, monkeypatch)
    assert "missing" not in server._storage_report(models)


def test_a_replaced_models_folder_lists_what_it_lost(tmp_path, monkeypatch):
    models, _data = _server(tmp_path, monkeypatch)
    (models / storage.MARKER).unlink()  # the Global volume was deleted and made again
    out = server._storage_report(models)
    assert out["missing"]["files"] == [{"file": "gone.safetensors", "kind": "lora",
                                        "link": "https://a/2"}]
    assert [p["package"] for p in out["missing"]["packages"]] == ["areas"]
    # Offered for a while, then the folder is taken as it is.
    monkeypatch.setattr(storage.time, "time", lambda: 10**12)
    assert "missing" not in server._storage_report(models)
    assert "missing" not in server._storage_report(models)


def test_an_install_marks_the_new_folder(tmp_path, monkeypatch):
    models, data = _server(tmp_path, monkeypatch)
    (models / storage.MARKER).unlink()
    assert "missing" in server._storage_report(models)
    storage.record_file(data, kind="lora", folder="loras", name="gone.safetensors",
                        url="https://a/2", models=models)
    assert "missing" not in server._storage_report(models)


def test_an_unreachable_models_folder_offers_nothing(tmp_path, monkeypatch):
    _models, _data = _server(tmp_path, monkeypatch)
    gone = tmp_path / "nowhere"
    out = server._storage_report(gone)
    assert "missing" not in out
    assert out["models"]["reachable"] is False


@pytest.mark.asyncio
async def test_a_started_package_install_is_kept(tmp_path, monkeypatch):
    _models, data = _server(tmp_path, monkeypatch)
    monkeypatch.setattr(server.install_mod, "size_of", lambda url: 1)
    monkeypatch.setattr(server.jobs, "start", lambda key, title, work: server.jobs.Job(key=key, title=title))
    await server._install("package:x", "package x", [{"file": "f", "folder": "loras", "url": "https://a/3"}],
                          [], confirm=False, remember="x")
    assert "x" not in storage.recorded(data)[0]
    await server._install("package:x", "package x", [{"file": "f", "folder": "loras", "url": "https://a/3"}],
                          [], confirm=True, remember="x")
    assert "x" in storage.recorded(data)[0]
