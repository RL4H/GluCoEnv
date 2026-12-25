from types import SimpleNamespace

import matplotlib
import numpy as np
import pytest
import torch

from glucoenv.visualiser.trajectory import (
    Trajectory, animate_trajectories, plot_insulin_scales, plot_trajectories,
)


def test_memory_lane_and_partial_buffer():
    values = torch.tensor([[0, 69], [0, 70], [0, 180], [0, 181], [0, 0]])
    memory = SimpleNamespace(sample_time=torch.tensor([5.0]),
                             get_simu_data=lambda: (None, values, None, values + 1,
                                                    values + 2, None))
    trace = Trajectory.from_memory(memory, 1, steps=4)
    assert trace.tir == 50
    np.testing.assert_array_equal(trace.meal, [70, 71, 181, 182])
    np.testing.assert_array_equal(trace.insulin, [71, 72, 182, 183])
    with pytest.raises(IndexError):
        Trajectory.from_memory(memory, -1)


def test_failure_and_padding(tmp_path):
    data = np.zeros((4, 2, 19))
    data[:, 1, 3] = [80, 40, np.nan, 155]
    data[1, 1, 1] = 1
    path = tmp_path / "validation.npy"
    np.save(path, data)
    t = Trajectory.from_validation(path, lane=1, label="Sim")
    assert t.failed and t.tir == 50 and len(t.cgm) == 2
    with pytest.raises(IndexError):
        Trajectory.from_validation(path, lane=2)
    np.save(path, data[:, :, :2])
    with pytest.raises(ValueError, match="19"):
        Trajectory.from_validation(path)


def test_render_and_gif(tmp_path):
    from matplotlib import pyplot as plt
    from PIL import Image

    a = Trajectory("A", [100, 60, 70, 160], [0, .01, .02, 0], [0, 40, 0, 0])
    b = Trajectory("B", [75, 39], [.02, .02], [0, 40], failed=True)
    with matplotlib.rc_context():
        fig = plot_trajectories([a, b])
        fig.savefig(tmp_path / "day.png")
        assert "50.0% TIR · failure" in fig.legends[0].get_texts()[1].get_text()
        plt.close(fig)
        fig, movie = animate_trajectories([a, b], stride=2)
        path = tmp_path / "day.gif"
        movie.save(path, writer="pillow", dpi=60)
        with Image.open(path) as image:
            assert image.n_frames == 3
        assert fig.texts[-1].get_text() == "00:20"
        plt.close(fig)


def test_unmatched_inputs():
    a = Trajectory("A", [100], [0], [10])
    b = Trajectory("B", [100], [0], [20])
    with pytest.raises(ValueError, match="meal"):
        plot_trajectories([a, b])
    with pytest.raises(ValueError, match="stride"):
        animate_trajectories([a], stride=0)
    with pytest.raises(ValueError, match="lengths"):
        Trajectory("test", [100, 90], [0], [10])


def test_linear_and_log_display_same_actions():
    from matplotlib import pyplot as plt

    trace = Trajectory("Sim", [110] * 5, [0, .0007, .001, .02, 2], [0] * 5)
    fig = plot_insulin_scales(trace)
    fig.canvas.draw()
    _, linear, log = fig.axes
    assert log.get_yscale() == "log"
    np.testing.assert_allclose(log.get_ylim(), [.001, 1])
    np.testing.assert_array_equal([b.get_height() for b in linear.patches], trace.insulin)
    np.testing.assert_allclose([b.get_y() + b.get_height() for b in log.patches], trace.insulin[2:])
    assert "2 below (1 zero)" in fig.texts[-1].get_text()
    assert "1 above" in fig.texts[-1].get_text()
    plt.close(fig)
    with pytest.raises(ValueError, match="Log limits"):
        plot_insulin_scales(trace, log_limits=(0, 1))
    with pytest.raises(ValueError, match="nonnegative"):
        plot_insulin_scales(Trajectory("Sim", [100], [-1], [0]))


def test_log_all_zero_trace():
    from matplotlib import pyplot as plt

    fig = plot_insulin_scales(Trajectory("Sim", [100, 110], [0, 0], [0, 0]))
    fig.canvas.draw()
    assert len(fig.axes[-1].patches) == 0
    assert "2 below (2 zero)" in fig.texts[-1].get_text()
    plt.close(fig)
