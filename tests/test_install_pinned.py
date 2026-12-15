"""Files a list pins by sha256: the only way a `.pt` (a pickle) or a zip is installed,
and the `areas` add-on that brings the detectors of `edit(..., area=...)`."""
from __future__ import annotations

import hashlib
import io
import json
import zipfile

import httpx
import pytest

from arthouse import install
from tests.conftest import MODELS_DIR

PT = b"PK-not-really\x80\x02pickle" * 64


def _zip(name: str, body: bytes) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as zf:
        zf.writestr(name, body)
    return out.getvalue()


def _sha(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


class Hosts:
    """Any allowed host redirects to storage, which serves the body of that link."""

    def __init__(self, bodies: dict[str, bytes]):
        self.bodies = bodies

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.host != "storage.example":
            original = str(request.url)
            return httpx.Response(302, headers={
                "location": "https://storage.example/f?u=" + str(len(self._keys(original)))})
        body = self.bodies[list(self.bodies)[int(request.url.params["u"]) - 1]]
        rng = request.headers.get("range")
        if not rng:
            return httpx.Response(200, content=body)
        start, end = (int(x) for x in rng.removeprefix("bytes=").split("-"))
        end = min(end, len(body) - 1)
        return httpx.Response(206, content=body[start:end + 1], headers={
            "content-range": f"bytes {start}-{end}/{len(body)}"})

    def _keys(self, url: str) -> list[str]:
        keys = list(self.bodies)
        return keys[: keys.index(url) + 1]


def _transport(bodies: dict[str, bytes]) -> httpx.MockTransport:
    return httpx.MockTransport(Hosts(bodies))


HF = "https://huggingface.co/someone/detectors/resolve/abc/face.pt"
CIVITAI = "https://civitai.com/api/download/models/12345?fileId=678"


def test_a_pinned_pt_is_kept_when_its_sha256_matches(tmp_path):
    done = install.install_pinned(HF, tmp_path, name="face.pt", sha256=_sha(PT),
                                  transport=_transport({HF: PT}))
    assert done.path.read_bytes() == PT and done.name == "face.pt"
    assert not list(tmp_path.glob(".*part"))


def test_a_pt_whose_sha256_differs_is_discarded(tmp_path):
    with pytest.raises(install.InstallError, match="sha256 differs"):
        install.install_pinned(HF, tmp_path, name="face.pt", sha256="0" * 64,
                               transport=_transport({HF: PT}))
    assert not list(tmp_path.iterdir())


def test_only_the_named_file_comes_out_of_a_zip(tmp_path):
    archive = _zip("nsfw.pt", PT)
    done = install.install_pinned(CIVITAI, tmp_path, name="nsfw.pt", sha256=_sha(archive),
                                  extract="nsfw.pt", extract_sha256=_sha(PT),
                                  transport=_transport({CIVITAI: archive}))
    assert done.path.read_bytes() == PT
    assert [p.name for p in tmp_path.iterdir()] == ["nsfw.pt"]


@pytest.mark.parametrize("member, member_sha, error", [
    ("nsfw.pt", "0" * 64, "sha256 differs"),
    ("other.pt", None, "no file 'other.pt'"),
    ("../nsfw.pt", None, "not a file at the top"),
])
def test_a_zip_without_the_listed_file_installs_nothing(tmp_path, member, member_sha, error):
    archive = _zip("nsfw.pt", PT)
    with pytest.raises(install.InstallError, match=error):
        install.install_pinned(CIVITAI, tmp_path, name="nsfw.pt", sha256=_sha(archive),
                               extract=member, extract_sha256=member_sha or _sha(PT),
                               transport=_transport({CIVITAI: archive}))
    assert not list(tmp_path.iterdir())


def test_a_pt_is_never_installed_without_a_sha256():
    with pytest.raises(install.InstallError, match="sha256"):
        install.install_pinned(HF, MODELS_DIR, name="face.pt", sha256="")
    with pytest.raises(install.InstallError, match="only .safetensors"):
        install.sanitize_name("face.pt")


def test_the_image_packages_carry_the_same_detectors_as_the_add_on():
    addon = json.loads((MODELS_DIR / "addons" / "areas.json").read_text())
    for config in ("anima/comfyforge.json", "krea2/comfyforge.json",
                   "krea2/comfyforge.turbo_nvfp4.json"):
        listed = json.loads((MODELS_DIR / config).read_text())
        urls = {m["url"]: m for m in listed["models"]}
        for model in addon["models"]:
            if "extract" in model:      # a zip: provisioning cannot open one yet
                assert model["url"] not in urls, config
                continue
            assert {**urls[model["url"]], "optional": True} == {**model, "optional": True}
            assert urls[model["url"]].get("optional") is True, config
        assert all(node in listed["nodes"] for node in addon["nodes"]), config
    from arthouse.render import areas
    assert addon["models"][0]["url"] == areas.SAM3_URL


def test_a_pinned_file_never_replaces_one_already_there(tmp_path):
    (tmp_path / "face.pt").write_bytes(b"mine")
    with pytest.raises(install.InstallError, match="already exists"):
        install.install_pinned(HF, tmp_path, name="face.pt", sha256=_sha(PT),
                               transport=_transport({HF: PT}))
    assert (tmp_path / "face.pt").read_bytes() == b"mine"


def test_a_pinned_file_over_the_limit_is_refused_before_download(tmp_path):
    with pytest.raises(install.InstallError, match="more than"):
        install.install_pinned(HF, tmp_path, name="face.pt", sha256=_sha(PT), max_bytes=100,
                               transport=_transport({HF: PT}))
    assert not list(tmp_path.iterdir())


def test_a_zip_member_over_the_limit_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(install, "MAX_EXTRACTED", 100)
    archive = _zip("nsfw.pt", PT)
    with pytest.raises(install.InstallError, match="not a file arthouse takes"):
        install.install_pinned(CIVITAI, tmp_path, name="nsfw.pt", sha256=_sha(archive),
                               extract="nsfw.pt", extract_sha256=_sha(PT),
                               transport=_transport({CIVITAI: archive}))
    assert not list(tmp_path.iterdir())
