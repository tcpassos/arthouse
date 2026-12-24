"""The catalog of shipped model packages: `models/index.json`.

A tool that lets a person choose a package (comfyforge's editor) reads this one file
instead of walking the folders and parsing YAML. It is generated from each package's
`model.yaml` and comfyforge config, never edited by hand:

    python -m arthouse.catalog

A test fails when the file is out of date.
"""
from __future__ import annotations

import json
from pathlib import Path

from arthouse.modelpkg import ModelPackage, list_packages, load_package

INDEX_FILE = "index.json"


def _needs(pkg: ModelPackage) -> dict:
    """The requirements and the comfyforge config of a package (or one variant of it)."""
    req = pkg.requirements
    if not req:
        return {}
    needs: dict = {"requirements": {
        "min_vram_gb": req.min_vram_gb,
        **({"ran_on": [m.model_dump() for m in req.ran_on]} if req.ran_on else {}),
        **({"full_vram_gb": req.full_vram_gb} if req.full_vram_gb else {}),
        "container_disk_gb": req.container_disk_gb,
        "volume_gb": req.volume_gb,
    }}
    if req.comfyforge_config:
        needs["config"] = json.loads(
            (pkg.root / req.comfyforge_config).read_text(encoding="utf-8"))
    return needs


def _key(model: dict) -> str:
    """Where a config entry lands: its folder and file name, as comfyforge keys it."""
    folder = (model.get("category") or model.get("path") or "").strip("/")
    name = model.get("filename") or model["url"].split("?")[0].split("#")[0].rsplit("/", 1)[-1]
    return f"{folder}/{name}"


def _default(pkg: ModelPackage, param: str) -> str | None:
    """The file a param uses when nothing else is chosen."""
    op = pkg.operations.get("generate")
    spec = (op.params if op is not None and param in op.params else pkg.params).get(param)
    default = spec.default if spec is not None else None
    return default if isinstance(default, str) else None


def _makes(pkg: ModelPackage) -> list[str]:
    """The kinds of file the package makes: "image", "video", "audio"."""
    kinds = {op.output.type for op in pkg.workflows().values() if op.output is not None}
    return sorted(kinds | ({"image"} if "generate" in pkg.operations else set()))


def _main(pkg: ModelPackage) -> list[dict]:
    """The kinds of file that make up the package's model, which a person may replace
    with a file of their own (a fine-tune, a merged checkpoint). LoRAs are not here:
    they add to the model instead of replacing it.

    `replaces` are the package's own files that one of these makes unnecessary: a
    kind's default files, and for a single-file checkpoint those of the model it
    stands in for (its text encoder and VAE stay: the package's other forms use
    them). comfyforge leaves them out of the config while the person's file is
    chosen, and marks that file with `role: arthouse:<package>.<param>`."""
    kinds = {kind: entry for kind, entry in pkg.library.items() if entry.insert is None}
    model_files = [f"{e.folder}/{f}" for e in kinds.values() if not e.single
                   for p in (e.param, e.pair) if p and (f := _default(pkg, p))]
    main = []
    for kind, entry in kinds.items():
        own = [f"{entry.folder}/{f}" for p in (entry.param, entry.pair)
               if p and (f := _default(pkg, p))]
        main.append({
            "kind": kind,
            "param": entry.param,
            "pair": entry.pair,
            "single": entry.single,
            "folder": entry.folder,
            # The file may be in a subfolder of it (roles.py reads the config's `path`).
            "subfolders": True,
            "extensions": list(entry.extensions()),
            "loaders": {ext: loader.node.model_dump(exclude_none=True)
                        for ext, loader in entry.loaders.items() if loader.node},
            "max_mb": entry.max_mb,
            "replaces": model_files if entry.single else own,
            # The words of a file's name that say which form of the model it is, for a
            # model whose two forms are apart in two packages.
            **({"forms": entry.forms.model_dump(include={"own", "other", "both"})}
               if entry.forms else {}),
        })
    return main


def _identity(pkg: ModelPackage, config: dict | None) -> list[list[str]]:
    """Sets of files that tell the package is in a config: any set fully present.
    One per variant (its model files), or every file but the optional ones of a
    package with no model of its own to choose."""
    if pkg.variants:
        return [sorted({f"{pkg.library[k].folder}/{f}" for k, e in pkg.library.items()
                        if e.insert is None and not e.single
                        for p in (e.param, e.pair) if p
                        for f in [pkg.variant_files[v].get(p) or _default(pkg, p)] if f})
                for v in pkg.variants]
    own = [m["replaces"] for m in _main(pkg) if not m["single"] and m["replaces"]]
    if own:
        return own[:1]
    # A file marked optional (one more choice a workflow offers, added later) does not
    # count: a config made before it was added still holds the package.
    return [sorted({_key(m) for m in (config or {}).get("models", [])
                    if not m.get("optional")})] if config else []


def build_index(models_dir: Path) -> dict:
    packages = []
    for name in list_packages(models_dir):
        pkg = load_package(models_dir / name)
        entry: dict = {
            "name": pkg.name,
            "title": pkg.title or pkg.name,
            "description": pkg.description or "",
            "status": pkg.status,
            **({"works_on": pkg.works_on} if pkg.works_on else {}),
            "operations": sorted(pkg.operations),
            "makes": _makes(pkg),
            "library": sorted(pkg.library),
            "controls": list(pkg.controls),
            "vocabulary": pkg.vocabulary,
        }
        if pkg.choose is not None:
            entry["choose"] = pkg.choose.model_dump(exclude_none=True)
        entry.update(_needs(pkg))
        entry["base_models"] = pkg.base_models.model_dump()
        if pkg.gated:
            entry["gated"] = list(pkg.gated)
        entry["main"] = _main(pkg)
        entry["identity"] = _identity(pkg, entry.get("config"))
        if pkg.variants:
            # The entry's own requirements and config stay the package's, for a
            # reader that does not know variants.
            entry["variants"] = [
                {"name": name, "files": pkg.variant_files[name],
                 "params": pkg.variants[name].params, **_needs(pkg.with_variant(name))}
                for name in pkg.variants]
        packages.append(entry)
    return {"schemaVersion": 1, "packages": packages}


def render_index(models_dir: Path) -> str:
    return json.dumps(build_index(models_dir), indent=2, ensure_ascii=False) + "\n"


def main() -> None:
    models_dir = Path(__file__).resolve().parents[2] / "models"
    (models_dir / INDEX_FILE).write_text(render_index(models_dir), encoding="utf-8", newline="\n")
    print(f"wrote {models_dir / INDEX_FILE}")


if __name__ == "__main__":
    main()
