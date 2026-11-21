from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from codeaspolicy.hosts import robodojo_client_root as client_root


def _make_fake_bench(base: Path, *, with_assets: bool = True) -> Path:
    bench = base / "robodojo_checkout"
    for part in client_root.SOURCE_PARTS:
        (bench / part).mkdir(parents=True, exist_ok=True)
    (bench / "env_cfg" / "arx_x5.yml").write_text(
        "config:\n  camera: camera_config\nobservation:\n  vision: {}\n",
        encoding="utf-8",
    )
    (bench / "env_cfg" / "camera").mkdir(parents=True, exist_ok=True)
    (bench / "env_cfg" / "camera" / "camera_config.yml").write_text(
        "annotator: {}\n",
        encoding="utf-8",
    )
    xpl = bench / "XPolicyLab"
    (xpl / "policy").mkdir(parents=True, exist_ok=True)
    (xpl / "policy" / "__init__.py").write_text("", encoding="utf-8")
    (xpl / "client_server").mkdir(parents=True, exist_ok=True)
    (xpl / "client_server" / "__init__.py").write_text("", encoding="utf-8")
    if with_assets:
        (bench / "Assets" / "Robots" / "x5").mkdir(parents=True, exist_ok=True)
        (bench / "Assets" / "Robots" / "x5" / "ARX.usd").write_text("bench-arx", encoding="utf-8")
    return bench


def _load_prepare_helper() -> Any:
    script = Path(__file__).resolve().parents[1] / "runs" / "_tools" / "prepare_robodojo_batch.py"
    if not script.is_file():
        pytest.skip("runs/_tools/prepare_robodojo_batch.py is local/gitignored and not present")
    spec = importlib.util.spec_from_file_location("prepare_robodojo_batch", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_assets_default_uses_bench_assets_when_env_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ROBODOJO_ASSETS_ROOT", raising=False)
    bench = _make_fake_bench(tmp_path, with_assets=True)
    assert client_root._assets(bench) == (bench / "Assets").resolve()

    monkeypatch.setenv("ROBODOJO_ASSETS_ROOT", "   ")
    assert client_root._assets(bench) == (bench / "Assets").resolve()

    bench_no_assets = _make_fake_bench(tmp_path / "no_assets", with_assets=False)
    monkeypatch.delenv("ROBODOJO_ASSETS_ROOT", raising=False)
    assert client_root._assets(bench_no_assets) is None


def test_assets_env_direct_overlay_dir_overrides_bench_assets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bench = _make_fake_bench(tmp_path, with_assets=True)
    overlay = tmp_path / "robodojo_assets_overlay"
    (overlay / "Object").mkdir(parents=True)
    (overlay / "Robots").mkdir(parents=True)

    monkeypatch.setenv("ROBODOJO_ASSETS_ROOT", str(overlay))
    assert client_root._assets(bench) == overlay.resolve()

    named_assets = tmp_path / "custom" / "Assets"
    named_assets.mkdir(parents=True)
    monkeypatch.setenv("ROBODOJO_ASSETS_ROOT", str(named_assets))
    assert client_root._assets(bench) == named_assets.resolve()


def test_assets_env_parent_dir_with_assets_subdir_overrides_bench_assets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bench = _make_fake_bench(tmp_path, with_assets=True)
    parent = tmp_path / "packaged_runtime"
    (parent / "Assets" / "Robots").mkdir(parents=True)

    monkeypatch.setenv("ROBODOJO_ASSETS_ROOT", str(parent))
    assert client_root._assets(bench) == (parent / "Assets").resolve()


@pytest.mark.parametrize("kind", ["nonexistent", "empty_unrelated_dir", "regular_file"])
def test_assets_invalid_env_raises_instead_of_falling_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    bench = _make_fake_bench(tmp_path, with_assets=True)
    if kind == "nonexistent":
        bad = tmp_path / "does_not_exist"
    elif kind == "empty_unrelated_dir":
        bad = tmp_path / "unrelated_dir"
        bad.mkdir()
    else:
        bad = tmp_path / "not_a_dir.txt"
        bad.write_text("oops", encoding="utf-8")

    monkeypatch.setenv("ROBODOJO_ASSETS_ROOT", str(bad))
    with pytest.raises(FileNotFoundError, match="ROBODOJO_ASSETS_ROOT"):
        client_root._assets(bench)


def test_lay_out_links_overlay_and_exposes_primary_and_fallback_assets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bench = _make_fake_bench(tmp_path, with_assets=True)

    primary = tmp_path / "primary_assets"
    fallback = tmp_path / "fallback_assets"
    overlay = tmp_path / "overlay_assets"

    # Primary has Robots and mug/00014/metadata.json (missing object.usdz)
    (primary / "Robots" / "x5").mkdir(parents=True)
    (primary / "Robots" / "x5" / "ARX.usd").write_text("primary-arx", encoding="utf-8")
    (primary / "Object" / "RoboDojo" / "Rigid" / "mug" / "00014").mkdir(parents=True)
    (primary / "Object" / "RoboDojo" / "Rigid" / "mug" / "00014" / "metadata.json").write_text(
        '{"geometry": {"bbox": [1, 1, 1]}}', encoding="utf-8"
    )
    # Fallback supplies missing mug/00014/object.usdz and play_tic_tac_toe
    (fallback / "Object" / "RoboDojo" / "Rigid" / "mug" / "00014").mkdir(parents=True)
    (fallback / "Object" / "RoboDojo" / "Rigid" / "mug" / "00014" / "object.usdz").write_bytes(
        b"fallback-mug-usd"
    )
    (fallback / "Traj" / "RoboDojo" / "play_tic_tac_toe").mkdir(parents=True)
    (fallback / "Traj" / "RoboDojo" / "play_tic_tac_toe" / "0_0.pkl").write_bytes(b"ttt-traj")

    # Build a minimal symlink overlay directly (no dependency on gitignored runs/_tools)
    (overlay / "Object" / "RoboDojo" / "Rigid" / "mug" / "00014").mkdir(parents=True)
    (overlay / "Robots").symlink_to(primary / "Robots", target_is_directory=True)
    (overlay / "Object" / "RoboDojo" / "Rigid" / "mug" / "00014" / "metadata.json").symlink_to(
        primary / "Object" / "RoboDojo" / "Rigid" / "mug" / "00014" / "metadata.json"
    )
    (overlay / "Object" / "RoboDojo" / "Rigid" / "mug" / "00014" / "object.usdz").symlink_to(
        fallback / "Object" / "RoboDojo" / "Rigid" / "mug" / "00014" / "object.usdz"
    )
    (overlay / "Traj" / "RoboDojo").mkdir(parents=True)
    (overlay / "Traj" / "RoboDojo" / "play_tic_tac_toe").symlink_to(
        fallback / "Traj" / "RoboDojo" / "play_tic_tac_toe", target_is_directory=True
    )

    monkeypatch.setenv("ROBODOJO_ASSETS_ROOT", str(overlay))
    root = tmp_path / "client_root"
    client_root.lay_out(root, bench, depth=True, env_cfg_type="arx_x5")

    linked_assets = root / "Assets"
    assert linked_assets.is_symlink()
    assert linked_assets.resolve() == overlay.resolve()
    assert (linked_assets / "Robots" / "x5" / "ARX.usd").read_text(encoding="utf-8") == "primary-arx"
    assert (
        linked_assets / "Object" / "RoboDojo" / "Rigid" / "mug" / "00014" / "metadata.json"
    ).read_text(encoding="utf-8") == '{"geometry": {"bbox": [1, 1, 1]}}'
    assert (
        linked_assets / "Object" / "RoboDojo" / "Rigid" / "mug" / "00014" / "object.usdz"
    ).read_bytes() == b"fallback-mug-usd"
    assert (
        linked_assets / "Traj" / "RoboDojo" / "play_tic_tac_toe" / "0_0.pkl"
    ).read_bytes() == b"ttt-traj"
    assert not (primary / "Object" / "RoboDojo" / "Rigid" / "mug" / "00014" / "object.usdz").exists()


def test_prepare_helper_build_overlay_merges_primary_and_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prep = _load_prepare_helper()
    bench = _make_fake_bench(tmp_path, with_assets=True)

    primary = tmp_path / "primary_assets"
    fallback = tmp_path / "fallback_assets"
    overlay = tmp_path / "overlay_assets"

    # Primary has Robots, mug/00014/metadata.json (missing object.usdz), and Traj/make_kong
    (primary / "Robots" / "x5").mkdir(parents=True)
    (primary / "Robots" / "x5" / "ARX.usd").write_text("primary-arx", encoding="utf-8")
    (primary / "Object" / "RoboDojo" / "Rigid" / "mug" / "00014").mkdir(parents=True)
    (primary / "Object" / "RoboDojo" / "Rigid" / "mug" / "00014" / "metadata.json").write_text(
        '{"geometry": {"bbox": [1, 1, 1]}}', encoding="utf-8"
    )
    (primary / "Traj" / "RoboDojo" / "make_kong").mkdir(parents=True)
    (primary / "Traj" / "RoboDojo" / "make_kong" / "0.pkl").write_bytes(b"primary-traj")

    # Fallback supplies missing mug/00014/object.usdz, missing Rigid/t/00000, and play_tic_tac_toe
    (fallback / "Robots" / "x5").mkdir(parents=True)
    (fallback / "Robots" / "x5" / "ARX.usd").write_text("fallback-arx", encoding="utf-8")
    (fallback / "Object" / "RoboDojo" / "Rigid" / "mug" / "00014").mkdir(parents=True)
    (fallback / "Object" / "RoboDojo" / "Rigid" / "mug" / "00014" / "metadata.json").write_text(
        '{"geometry": {"bbox": [9, 9, 9]}}', encoding="utf-8"
    )
    (fallback / "Object" / "RoboDojo" / "Rigid" / "mug" / "00014" / "object.usdz").write_bytes(
        b"fallback-mug-usd"
    )
    (fallback / "Object" / "RoboDojo" / "Rigid" / "t" / "00000").mkdir(parents=True)
    (fallback / "Object" / "RoboDojo" / "Rigid" / "t" / "00000" / "object.usdz").write_bytes(
        b"fallback-t-usd"
    )
    (fallback / "Traj" / "RoboDojo" / "play_tic_tac_toe").mkdir(parents=True)
    (fallback / "Traj" / "RoboDojo" / "play_tic_tac_toe" / "0_0.pkl").write_bytes(b"ttt-traj")

    repair = prep.build_overlay(primary, fallback, overlay)
    assert repair["added_paths"] == [
        "Object/RoboDojo/Rigid/mug/00014/object.usdz",
        "Object/RoboDojo/Rigid/t",
        "Traj/RoboDojo/play_tic_tac_toe",
    ]
    assert (overlay / "Robots").is_symlink()
    assert (overlay / "Robots").resolve() == (primary / "Robots").resolve()

    monkeypatch.setenv("ROBODOJO_ASSETS_ROOT", str(overlay))
    root = tmp_path / "client_root"
    client_root.lay_out(root, bench, depth=True, env_cfg_type="arx_x5")

    linked_assets = root / "Assets"
    assert linked_assets.is_symlink()
    assert linked_assets.resolve() == overlay.resolve()
    assert (linked_assets / "Robots" / "x5" / "ARX.usd").read_text(encoding="utf-8") == "primary-arx"
    assert (
        linked_assets / "Object" / "RoboDojo" / "Rigid" / "mug" / "00014" / "metadata.json"
    ).read_text(encoding="utf-8") == '{"geometry": {"bbox": [1, 1, 1]}}'
    assert (
        linked_assets / "Object" / "RoboDojo" / "Rigid" / "mug" / "00014" / "object.usdz"
    ).read_bytes() == b"fallback-mug-usd"
    assert (
        linked_assets / "Object" / "RoboDojo" / "Rigid" / "t" / "00000" / "object.usdz"
    ).read_bytes() == b"fallback-t-usd"
    assert (
        linked_assets / "Traj" / "RoboDojo" / "play_tic_tac_toe" / "0_0.pkl"
    ).read_bytes() == b"ttt-traj"
    assert not (primary / "Object" / "RoboDojo" / "Rigid" / "mug" / "00014" / "object.usdz").exists()


def test_should_retry_unstable_startup_helper(tmp_path: Path) -> None:
    prep = _load_prepare_helper()
    ep = tmp_path / "ep"
    ep.mkdir()
    (ep / "result.json").write_text(
        json.dumps({"status": "boot_error", "env_steps": 0}), encoding="utf-8"
    )
    (ep / "robodojo_eval_client.log").write_text(
        "Unstable envs: [0]\nSuccess nums: 0, Fail nums: 0, Unstable nums: 1\n",
        encoding="utf-8",
    )
    retry, _ = prep.should_retry_unstable_startup(ep, attempt=0, max_startup_retries=1)
    assert retry is True

    # Never retry once budget is spent
    retry, _ = prep.should_retry_unstable_startup(ep, attempt=1, max_startup_retries=1)
    assert retry is False

    # Never retry if env already stepped
    (ep / "result.json").write_text(
        json.dumps({"status": "boot_error", "env_steps": 5}), encoding="utf-8"
    )
    retry, _ = prep.should_retry_unstable_startup(ep, attempt=0, max_startup_retries=1)
    assert retry is False


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True)


def test_freeze_snapshot_uses_git_archive_and_self_checks(tmp_path: Path) -> None:
    prep = _load_prepare_helper()
    repo = tmp_path / "mini_repo"
    (repo / "src" / "codeaspolicy" / "hosts").mkdir(parents=True)
    (repo / "src" / "codeaspolicy" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "src" / "codeaspolicy" / "hosts" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "src" / "codeaspolicy" / "robodojo.py").write_text(
        "class RobodojoRobot:\n    def wait(self, *args, **kwargs):\n        return None\n",
        encoding="utf-8",
    )
    real_client_root = Path(client_root.__file__).read_text(encoding="utf-8")
    (repo / "src" / "codeaspolicy" / "hosts" / "robodojo_client_root.py").write_text(
        real_client_root, encoding="utf-8"
    )

    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "good commit")

    overlay = tmp_path / "overlay"
    (overlay / "Object").mkdir(parents=True)
    (overlay / "preflight.json").write_text(json.dumps({"passed": True}), encoding="utf-8")

    frozen_out = tmp_path / "batch" / "frozen"
    manifest = prep.freeze_snapshot(
        frozen_out,
        repo_root=repo,
        ref="HEAD",
        assets_overlay=overlay,
        python_bin=Path(sys.executable),
    )
    assert manifest["git_dirty"] is False
    assert manifest["preflight_passed"] is True
    assert manifest["self_check"]["passed"] is True
    assert manifest["self_check"]["from_frozen_src"] is True
    assert manifest["self_check"]["has_robodojo_wait"] is True
    assert manifest["self_check"]["assets_override_honored"] is True
    assert manifest["self_check"]["invalid_assets_raises"] is True
    assert (frozen_out / "manifest.json").is_file()

    # Refuses to overwrite existing frozen dir without --force
    with pytest.raises(FileExistsError):
        prep.freeze_snapshot(
            frozen_out,
            repo_root=repo,
            ref="HEAD",
            assets_overlay=overlay,
            python_bin=Path(sys.executable),
        )

    # A stale commit with buggy _assets precedence must fail self-check loudly
    (repo / "src" / "codeaspolicy" / "hosts" / "robodojo_client_root.py").write_text(
        "import os\nfrom pathlib import Path\n"
        "def _assets(bench):\n"
        "    for root in (bench, Path(os.environ.get('ROBODOJO_ASSETS_ROOT') or bench)):\n"
        "        if (root / 'Assets').is_dir():\n"
        "            return (root / 'Assets').resolve()\n"
        "    return None\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "buggy commit")

    with pytest.raises(RuntimeError, match="Frozen src self-check failed"):
        prep.freeze_snapshot(
            tmp_path / "batch_bad" / "frozen",
            repo_root=repo,
            ref="HEAD",
            assets_overlay=overlay,
            python_bin=Path(sys.executable),
        )
