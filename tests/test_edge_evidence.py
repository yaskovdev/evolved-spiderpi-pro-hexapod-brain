import numpy as np

from robot import approach_masks as masks, edge_evidence as edge


def test_clipping_a_measured_edge_and_losing_the_floor_give_the_same_range():
    layers = np.full((480, 640), masks.SMALL, np.uint8)
    layers[200:365, 310:330] = 0
    seen = edge.measure("w7", layers, "256")[2][3]
    layers[365:371, 310:330] = 0
    hidden = edge.measure("w7", layers, "256")[2][3]
    assert seen["wall"] == hidden["wall"]
    assert seen["kind"] == "clipped" and seen["blind"] == 0
    assert hidden["kind"] == "blind" and hidden["blind"] == 12


def test_support_counts_the_last_nonfloor_pixel_even_in_a_blind_column():
    for end in (320, 371):
        layers = np.full((480, 640), masks.LARGE, np.uint8)
        layers[end - 36:end, 310:330] = 0
        strong = edge.measure("a1", layers, "512")[2][3]
        layers[end - 36, 310:330] = masks.GREEN
        weak = edge.measure("a1", layers, "512")[2][3]
        assert strong["support"] == .75 and not strong["veto"]
        assert weak["wall"] == strong["wall"] and weak["veto"]


def test_a_leg_can_survive_segmentation_but_not_width_or_colour_fill():
    label = dict(left=316, right=323, row=312, object="leg", foot="visible")
    layers = np.full((480, 640), masks.LARGE | masks.COLOUR, np.uint8)
    layers[150:320, 316:324] = masks.COLOUR
    thin = edge.patch(label, *edge.measure("w7", layers, "512"))
    assert thin["nonfloor"] == 1 and thin["width"] == 8 and not thin["rays"]
    layers[150:320, 310:330] = masks.COLOUR
    assert edge.patch(label, *edge.measure("w7", layers, "512"))["supported"] == "3"
    assert not edge.patch(label, *edge.measure("w7", layers, "512c"))["near"]


def test_rejected_evidence_does_not_refresh_or_erase_history_or_suppress_echoes():
    def frame(t, moving, weak, echo=4.):
        return dict(frame=str(t), time=t, frame_fresh=True, lie=False, sonar_fresh=True, reading=echo,
                    pos=[0., 0.], heading=0., frame_age=0., command=[0., moving, 0.],
                    view=[2.] * 3 + [.63] + [2.] * 3, view_veto=[weak] * 7)

    log = [frame(1., 0., False), frame(2., 1., True), frame(4., 1., True, .20)]
    still, moving, expired = edge.replay("w", log, "view", 1, "sent")
    assert not still["both"]
    assert moving["camera"] and moving["camera_when"] == 1.
    assert expired["both"] and expired["echo"] and not expired["camera"]
