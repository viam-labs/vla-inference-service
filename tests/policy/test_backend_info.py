"""meta/info.json -> the three optional specs fields."""

import json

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
