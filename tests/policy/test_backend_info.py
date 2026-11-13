"""meta/info.json -> the three optional specs fields."""

import json

import pytest

from vla.config_util import ConfigError

from vla.policy.backend import read_dataset_info


def test_absent_info_json_gives_nothing(tmp_path):
    assert read_dataset_info(tmp_path) == {}


def test_info_json_fields_are_read_verbatim(tmp_path):
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta" / "info.json").write_text(json.dumps({
        "fps": 10,
        "features": {
            "observation.state": {"dtype": "float32", "shape": [7], "names": ["xarm.joint_0", "g.position"]},
            "action": {"dtype": "float32", "shape": [7], "names": ["xarm.joint_0", "g.position"]},
        },
    }))
    assert read_dataset_info(tmp_path) == {
        "fps": 10.0,
        "state_names": ["xarm.joint_0", "g.position"],
        "action_names": ["xarm.joint_0", "g.position"],
    }


def test_info_json_also_found_at_the_checkpoint_root(tmp_path):
    (tmp_path / "info.json").write_text(json.dumps({"fps": 30, "features": {}}))
    assert read_dataset_info(tmp_path) == {"fps": 30.0}


def _write(tmp_path, text):
    (tmp_path / "info.json").write_text(text)


def test_bad_json_names_the_file(tmp_path):
    _write(tmp_path, "{not json")
    with pytest.raises(ConfigError, match="info.json"):
        read_dataset_info(tmp_path)


def test_null_fps_is_a_config_error(tmp_path):
    _write(tmp_path, json.dumps({"fps": None}))
    with pytest.raises(ConfigError, match="malformed"):
        read_dataset_info(tmp_path)


def test_dict_shaped_names_are_skipped(tmp_path):
    _write(tmp_path, json.dumps({"features": {"observation.state": {"names": {"motors": ["a"]}}}}))
    assert "state_names" not in read_dataset_info(tmp_path)
