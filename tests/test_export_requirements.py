import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import export_requirements as er  # noqa: E402


def test_installer_table_matches_exported_extras():
    from vla.policy.installer import TYPE_FILES

    assert {f.removesuffix(".txt") for f in TYPE_FILES.values() if f} == set(er.TYPE_EXTRAS)


def test_package_name_normalizes_specifier_and_url_lines():
    assert er.package_name("torch==2.11.0+cu128 ; sys_platform == 'linux'") == "torch"
    assert er.package_name("lerobot @ git+https://github.com/huggingface/lerobot@abc") == "lerobot"
    assert er.package_name("Typing_Extensions==4.16.0") == "typing-extensions"
    assert er.package_name("nvidia.cublas-cu12==1") == "nvidia-cublas-cu12"


def test_subtract_drops_every_line_of_a_named_package():
    lines = [
        "torch==2.11.0 ; sys_platform != 'linux'",
        "torch==2.11.0+cu128 ; sys_platform == 'linux'",
        "num2words==0.5.14",
    ]
    assert er.subtract(lines, {"torch"}) == ["num2words==0.5.14"]


def test_requirement_lines_skip_comments_blank_and_continuations():
    text = "# header\n\ntorch==2.11.0\n    # via lerobot\nnumpy==2.2.6\n"
    assert er.requirement_lines(text) == ["torch==2.11.0", "numpy==2.2.6"]


def test_requirement_lines_unpin_cpu_index_packages():
    # lerobot pins torchcodec to the PyTorch CPU index; the installer's torch
    # backend sends it to the CUDA index instead, which lacks that pin.
    text = "torchcodec==0.17.0+cpu ; sys_platform == 'linux'\ntorch==2.11.0+cu128 ; sys_platform == 'linux'\n"
    assert er.requirement_lines(text) == [
        "torchcodec==0.11.* ; sys_platform == 'linux'",
        "torch==2.11.0+cu128 ; sys_platform == 'linux'",
    ]


def test_other_cpu_index_pins_are_left_unversioned():
    assert er.requirement_lines("foo==1.2+cpu ; sys_platform == 'linux'\n") == ["foo ; sys_platform == 'linux'"]


def test_torchcodec_bound_matches_the_locked_torch():
    import tomllib
    from pathlib import Path

    lock = tomllib.loads((Path(__file__).parents[1] / "uv.lock").read_text())
    torches = {p["version"] for p in lock["package"] if p["name"] == "torch"}
    assert torches and all(v.startswith(er.TORCHCODEC_FOR_TORCH[0] + ".") for v in torches), torches


def test_checked_subtract_refuses_marker_mismatch():
    with pytest.raises(ValueError, match="smolvla: foo differs"):
        er.checked_subtract(["foo==1.0", "bar==2"], ["foo==1.0 ; sys_platform == 'linux'"], "smolvla")


def test_checked_subtract_passes_when_lines_match():
    kept = ["foo==1.0 ; sys_platform == 'linux'"]
    assert er.checked_subtract([kept[0], "bar==2"], kept, "smolvla") == ["bar==2"]


@pytest.mark.skipif(shutil.which("uv") is None, reason="needs uv")
def test_export_against_the_real_lock(tmp_path):
    er.export(tmp_path, project=ROOT)
    files = {p.stem: p for p in tmp_path.glob("*.txt")}
    assert set(files) == {"core", "base", *er.TYPE_EXTRAS}
    names = {stem: {er.package_name(l) for l in er.requirement_lines(p.read_text())} for stem, p in files.items()}
    # An install of core + base + one type never pins a package twice. Type files
    # may share packages with each other (smolvla and pi both carry transformers);
    # only one type is ever installed per load.
    shared = names["core"] | names["base"]
    assert not names["core"] & names["base"]
    for t in er.TYPE_EXTRAS:
        assert not names[t] & shared, (t, names[t] & shared)
    assert {"viam-sdk", "numpy", "huggingface-hub", "uv"} <= names["core"]
    assert "torch" not in names["core"]
    assert {"torch", "torchvision", "lerobot"} <= names["base"]
    assert "num2words" in names["smolvla"]
    assert "diffusers" in names["diffusion"]
    # LeRobot's recipe code imports its dataset package at inference.
    assert {"datasets", "av"} <= names["fineart_vla"]
    for p in files.values():
        assert "--index-url" not in p.read_text()
        assert "--extra-index-url" not in p.read_text()
