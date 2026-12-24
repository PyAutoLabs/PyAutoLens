"""The optional sky frame of a ``PointDataset`` and its JSON and CSV round trips."""

import json

import pytest

import autolens as al


def _north_up_dataset(name="point_0"):
    return al.PointDataset(
        name=name,
        positions=[(1.0, 1.0), (-1.0, 0.5)],
        positions_noise_map=[0.05, 0.05],
        sky_frame="north_up",
    )


def test__sky_frame__unknown_by_default_and_validated():
    dataset = al.PointDataset("point_0", [(1.0, 1.0)], [0.05])

    assert dataset.sky_frame == "unknown"
    assert _north_up_dataset().sky_frame == "north_up"

    with pytest.raises(ValueError, match="sky_frame"):
        al.PointDataset("point_0", [(1.0, 1.0)], [0.05], sky_frame="north")


def test__sky_frame__json_round_trip__default_json_is_unchanged(tmp_path):
    file_path = tmp_path / "dataset.json"

    al.output_to_json(_north_up_dataset(), file_path)
    assert al.from_json(file_path).sky_frame == "north_up"

    # A default dataset writes no `sky_frame`, which is also the JSON of a file written before it existed.
    al.output_to_json(al.PointDataset("point_0", [(1.0, 1.0)], [0.05]), file_path)
    assert "sky_frame" not in json.loads(file_path.read_text())["arguments"]
    assert al.from_json(file_path).sky_frame == "unknown"


def test__sky_frame__csv_round_trip(tmp_path):
    file_path = tmp_path / "datasets.csv"
    default = al.PointDataset("point_1", [(1.0, 1.0)], [0.05])

    al.output_to_csv([_north_up_dataset(), default], file_path)
    loaded = al.list_from_csv(file_path)
    assert [d.sky_frame for d in loaded] == ["north_up", "unknown"]

    # Without a known frame the column is not written, which is also the CSV of a file written before it existed.
    al.output_to_csv([default], file_path)
    assert "sky_frame" not in file_path.read_text()
    assert al.list_from_csv(file_path)[0].sky_frame == "unknown"


def test__sky_frame__partial_csv_column_raises(tmp_path):
    file_path = tmp_path / "dataset.csv"
    file_path.write_text(
        "name,y,x,positions_noise,sky_frame\n"
        "point_0,1.0,1.0,0.05,north_up\n"
        "point_0,-1.0,0.5,0.05,\n"
    )

    with pytest.raises(ValueError, match="sky_frame"):
        al.list_from_csv(file_path)
