"""tools/schedule_track_a.policy_args: the OpenPI config / checkpoint override (L3b) must come as a pair, and the run
records which policy produced it (policy.json in the output root), so pi0 and pi0.5 LIBERO runs are told apart by
content, not only by directory name."""

from pathlib import Path
import json
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import schedule_track_a as st  # noqa: E402


def test_default_is_no_override():
    assert st.policy_args({}) == []


def test_pair_is_forwarded():
    env = {"LIBERO_POLICY_CONFIG": "pi0_libero", "LIBERO_POLICY_CKPT": "/ck/pi0_libero"}
    assert st.policy_args(env) == ["--config", "pi0_libero", "--checkpoint_dir", "/ck/pi0_libero"]


def test_config_without_checkpoint_is_an_error():
    with pytest.raises(SystemExit, match="LIBERO_POLICY_CKPT"):
        st.policy_args({"LIBERO_POLICY_CONFIG": "pi0_libero"})


def test_record_policy(tmp_path):
    st.record_policy(tmp_path, {"LIBERO_POLICY_CONFIG": "pi0_libero", "LIBERO_POLICY_CKPT": "/ck/pi0_libero"})
    assert json.loads((tmp_path / "policy.json").read_text()) == {
        "config": "pi0_libero",
        "checkpoint_dir": "/ck/pi0_libero",
    }
    st.record_policy(tmp_path / "b", {})
    assert json.loads((tmp_path / "b" / "policy.json").read_text())["config"] == "pi05_libero"


GROOT = {"LIBERO_POLICY": "groot", "GROOT_CKPT": "/ck/groot/gr00t17-lerobot-libero_10-640"}


def test_groot_server_command_for_select_arms():
    a = st.server_args("aac", 8015, GROOT)
    assert a[0].endswith(".venv-groot/bin/python") and a[1] == "flowbased_aac/flowbased_aac/groot/serve.py"
    assert a[a.index("--n-samples") + 1] == "20" and a[a.index("--port") + 1] == "8015"
    assert a[a.index("--checkpoint") + 1] == "/ck/groot/gr00t17-lerobot-libero_10-640"


def test_groot_has_no_cold_or_duac_server():
    for kind in ("cold50", "duac"):
        with pytest.raises(SystemExit, match="groot"):
            st.server_args(kind, 8017, GROOT)


def test_openpi_server_command_unchanged():
    a = st.server_args("aac", 8015, {})
    assert a[1] == "adaptive_action_chunking/aac.py" and a[a.index("--n_samples") + 1] == "20"


def test_record_policy_groot(tmp_path):
    st.record_policy(tmp_path, GROOT)
    assert json.loads((tmp_path / "policy.json").read_text()) == {
        "config": "groot_n1_7",
        "checkpoint_dir": "/ck/groot/gr00t17-lerobot-libero_10-640",
    }


def test_trials_from_env():
    assert st.trials_from({}) == 50 and st.trials_from({"LIBERO_TRIALS": "20"}) == 20
