import zipfile

import numpy as np
import pytest

from fetch_data import safe_extract
from labcore import pareto_flags, save_json, split_indices, wilson
from worker import energy_delta


def test_splits_disjoint_repeatable_and_stratified():
    labels = np.repeat(np.arange(10), 50)
    a, b = split_indices(labels, 17), split_indices(labels, 17)
    groups = [set(ids) for ids in a.values()]
    assert len(set.union(*groups)) == len(labels)
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    for name in a:
        np.testing.assert_array_equal(a[name], b[name])
        assert set(labels[a[name]]) == set(range(10))


def test_pareto_keeps_tradeoffs_and_ties():
    rows = [dict(accuracy=.9, p95_ms=2, model_bytes=100), dict(accuracy=.8, p95_ms=3, model_bytes=200),
            dict(accuracy=.7, p95_ms=1, model_bytes=50), dict(accuracy=.9, p95_ms=2, model_bytes=100)]
    assert pareto_flags(rows) == [True, False, True, True]


def test_accuracy_interval_boundaries():
    assert wilson(0, 10)[0] == 0
    assert wilson(10, 10)[1] == 1
    assert wilson(50, 100)[0] < .5 < wilson(50, 100)[1]
    with pytest.raises(ValueError):
        wilson(1, 0)


def test_energy_unavailable_and_wrap():
    assert energy_delta(None, None) is None
    assert energy_delta([("pkg", 900, 1000)], [("pkg", 100, 1000)]) == .0002


def test_zip_traversal_rejected(tmp_path):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as f:
        f.writestr("../escape.txt", "bad")
    with pytest.raises(ValueError):
        safe_extract(archive, tmp_path / "images")


def test_manifest_bytes_are_platform_independent(tmp_path):
    path = tmp_path / "manifest.json"
    save_json(path, [{"path": "Forest/example.jpg", "split": "test"}])
    assert b"\r" not in path.read_bytes()
    assert path.read_bytes().endswith(b"\n")
