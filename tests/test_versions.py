"""Several versions of one prompt in one render call (`count`), to compare side by side."""
from __future__ import annotations

import json

import pytest

from arthouse import server
from arthouse.render import generate as gen_mod
from tests.test_edit import world  # noqa: F401  (a fixture)


def _summary(result: list) -> dict:
    return json.loads(result[0])


@pytest.mark.asyncio
async def test_each_version_is_its_own_job_with_its_own_seed(world):  # noqa: F811
    fake, _, _ = world
    before = len(fake.submitted)
    result = await server.render("1girl, garden", count=3)
    summary = _summary(result)
    versions = summary["versions"]
    assert len(versions) == 3 and all(v["status"] == "done" for v in versions)
    assert len({v["seed"] for v in versions}) == 3
    assert len(fake.submitted) - before == 3
    assert "markdown" not in summary["next"] and "image_path" in summary["next"], "no pages here"
    assert all(v["generation_id"] in summary["next"] for v in versions)
    # Each can be made again alone, from its seed.
    cfg = server.settings()
    for v in versions:
        assert gen_mod.load_generation(cfg.generations_dir, v["generation_id"]).seed == v["seed"]


@pytest.mark.asyncio
async def test_a_given_seed_counts_up_and_wraps(world):  # noqa: F811
    summary = _summary(await server.render("p", seed=2**32 - 1, count=2))
    assert [v["seed"] for v in summary["versions"]] == [2**32 - 1, 0]
    assert all(v["image_path"] for v in summary["versions"]) and summary["status"] == "done"


@pytest.mark.asyncio
async def test_a_followed_image_is_sent_once_for_all(world):  # noqa: F811
    fake, _, source = world
    summary = _summary(await server.render("p", count=2, control={"generation_id": source.id}))
    assert len(summary["versions"]) == 2 and len(fake.uploaded) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("count", [0, 5])
async def test_count_is_one_to_four(world, count):  # noqa: F811
    summary = _summary(await server.render("p", count=count))
    assert summary["status"] == "error" and "1 to 4" in summary["error"]


@pytest.mark.asyncio
async def test_a_failure_after_the_first_keeps_the_ones_sent(world, monkeypatch):  # noqa: F811
    real = gen_mod.start
    calls = {"n": 0}

    async def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise server.ComfyError("queue full")
        return await real(*args, **kwargs)

    monkeypatch.setattr(gen_mod, "start", flaky)
    summary = _summary(await server.render("p", count=3))
    assert len(summary["versions"]) == 1 and summary["not_sent"] == ["queue full"]
    assert "give its image_path" in summary["next"] and "which to keep" not in summary["next"]


@pytest.mark.asyncio
async def test_one_that_cannot_be_collected_keeps_its_id(world, monkeypatch):  # noqa: F811
    real = server._finish_noting
    calls = {"n": 0}

    async def flaky(client, gen, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise server.ComfyError("view failed")
        return await real(client, gen, *args, **kwargs)

    monkeypatch.setattr(server, "_finish_noting", flaky)
    summary = _summary(await server.render("p", count=2))
    first, second = summary["versions"]
    assert first["status"] == "running" and "view failed" in first["notes"][-1]
    assert second["status"] == "done" and summary["status"] == "running"
    assert first["generation_id"] in summary["next"] and "show nothing until then" in summary["next"]


@pytest.mark.asyncio
async def test_versions_collected_one_by_one_are_shown_together(world):  # noqa: F811
    summary = _summary(await server.render("p", count=3))
    folder = server.settings().generations_dir
    a, b, c = (gen_mod.load_generation(folder, v["generation_id"]) for v in summary["versions"])
    assert a.versions == b.versions == [a.id, b.id, c.id]

    gen_mod.save_generation(folder, c.model_copy(update={"status": "running", "images": []}))
    told = _summary(server._report(b, pages=True))["next"]
    assert f'each of ["{c.id}"]' in told and "show nothing until then" in told
    assert f"show the finished ones: {a.id}, {b.id}." in told

    gen_mod.save_generation(folder, c.model_copy(update={"status": "failed", "images": []}))
    told = _summary(server._report(b, pages=True))["next"]
    assert f'show_images with ["{a.id}", "{b.id}"]' in told and "which to keep" in told

    # Collected last, the one that failed still sends the finished ones to the person.
    failed = gen_mod.load_generation(folder, c.id)
    assert _summary(server._report(failed, pages=True))["next"] == told
    assert "next" not in _summary(server._report(failed))
