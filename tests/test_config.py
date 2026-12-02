"""Configuration file: constants, tuning values and command-line options from TOML/JSON."""
import json
import subprocess
import sys

import numpy as np
import pytest

import sucor


@pytest.fixture
def restore():
    before = sucor.get_config()
    yield
    sucor.set_config(before)


def _pair(seed=0):
    rng = np.random.default_rng(seed)
    x, y, z = np.meshgrid(*(np.linspace(-1, 1, n) for n in (24, 28, 20)), indexing="ij")
    img = 1000 * np.exp(-3 * (x ** 2 + y ** 2 + z ** 2)) * (1 + 0.3 * np.sin(5 * y))
    return img + rng.normal(0, 5, img.shape), np.roll(img, 1, 0) + rng.normal(0, 5, img.shape)


def test_roundtrip_is_a_no_op(restore):
    before = sucor.get_config()
    assert sucor.set_config(json.loads(json.dumps(before))) == {}
    assert sucor.get_config() == before


def test_toml_file_sets_constants_and_tune(tmp_path, restore):
    f = tmp_path / "c.toml"
    f.write_text('[constants]\nSTAGE4_MOMENTUM = 0.8\nSTAGE4_PATIENCE = 8\nBLOCK_WORKERS = 2\n'
                 'FLUID_SCHEDULE = [[2, 4.0, 20, 3.0, 1.0, 0.4], [1, 1.0, 20, 1.5, 0.5, 0.2]]\n'
                 '[tune]\npm_tau = 2.0\n[options]\ntau_charb = 2.0\n')
    assert sucor.set_config(str(f)) == {"tau_charb": 2.0}
    assert sucor.STAGE4_MOMENTUM == 0.8 and sucor.STAGE4_PATIENCE == 8
    assert sucor._BLOCK_WORKERS == 2 and sucor.TUNE["pm_tau"] == 2.0
    assert sucor.FLUID_SCHEDULE == [(2, 4.0, 20, 3.0, 1.0, 0.4), (1, 1.0, 20, 1.5, 0.5, 0.2)]


@pytest.mark.parametrize("cfg", [
    {"constant": {}}, {"constants": {"NOPE": 1}}, {"tune": {"nope": 1}},
    {"constants": {"FOLD_EPS": "small"}}, {"constants": {"STAGE4_PATIENCE": 7.5}},
    {"constants": {"FLUID_SCHEDULE": [[2, 4.0, 60]]}}, {"constants": {"FOLD_EPS": True}},
])
def test_bad_config_is_refused_and_changes_nothing(cfg, restore):
    before = sucor.get_config()
    with pytest.raises((KeyError, ValueError)):
        sucor.set_config({"constants": {"STAGE4_MOMENTUM": 0.5}, **cfg} if "constants" not in cfg else cfg)
    assert sucor.get_config() == before


def test_constants_reach_the_method(restore):
    """A constant set through the config equals the same value passed as an argument."""
    p, m = _pair()
    kw = {"pe_axis": 0, "voxel_sizes": [2.0] * 3, "verbose": False}
    ref = sucor.sucor(p, m, **kw)[2]
    by_arg = sucor.sucor(p, m, stage4_momentum=0.8, **kw)[2]
    sucor.set_config({"constants": {"STAGE4_MOMENTUM": 0.8}})
    by_cfg = sucor.sucor(p, m, **kw)[2]
    assert not np.array_equal(by_cfg, ref) and np.array_equal(by_cfg, by_arg)
    sucor.set_config({"constants": {"STAGE4_MOMENTUM": 0.95, "STAGE4_PATIENCE": 8}})
    assert not np.array_equal(sucor.sucor(p, m, **kw)[2], ref)       # the patience is read too
    sucor.set_config({"constants": {"STAGE4_PATIENCE": 15}})
    assert np.array_equal(sucor.sucor(p, m, **kw)[2], ref)


def test_cli_print_config_and_precedence(tmp_path):
    f = tmp_path / "c.json"
    f.write_text(json.dumps({"options": {"tau_charb": 2.0, "no_gain": True, "eddy_iters": 3},
                             "constants": {"FOLD_EPS": 0.02}}))
    def run(*a):
        return subprocess.run([sys.executable, sucor.__file__, *a], capture_output=True, text=True)

    out = json.loads(run("--config", str(f), "--tau-charb", "3.0", "--print-config").stdout)
    assert out["options"]["tau_charb"] == 3.0 and out["options"]["no_gain"] is True
    assert out["options"]["eddy_iters"] == 3 and out["constants"]["FOLD_EPS"] == 0.02
    f.write_text(json.dumps(out))                    # the printout is itself a valid file
    assert json.loads(run("--config", str(f), "--print-config").stdout) == out
    f.write_text(json.dumps({"options": {"tau": 2.0}}))
    r = run("--config", str(f), "--print-config")
    assert r.returncode == 2 and "unknown [options] name 'tau'" in r.stderr
