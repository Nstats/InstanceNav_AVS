"""The CoW map boundary is testable without detector weights, a GPU or an API key."""
import sys
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest
import torch

from nav_bases.cow_agent import CameraGrid, VerifiedTargets
from nav_bases.cow_runtime import validate_settings


def test_rgb_centers_project_to_the_depth_camera():
    def camera(hfov):
        return SimpleNamespace(POSITION=[0, 1, 0], ORIENTATION=[0, 0, 0], NORMALIZE_DEPTH=False,
                               HFOV=hfov, WIDTH=512, HEIGHT=512)

    attention = torch.zeros(224, 224)
    attention[112, 199] = 1
    assert CameraGrid(camera(79), camera(79)).align_attention(attention) is attention
    aligned = CameraGrid(camera(42), camera(79)).align_attention(attention)
    assert torch.where(aligned)[0].tolist() == [112]
    assert torch.where(aligned)[1].tolist() == [152]


def test_native_map_only_receives_verified_centers(monkeypatch):
    module = 'src.models.exploration.frontier_based_exploration'
    monkeypatch.setitem(sys.modules, module, SimpleNamespace(VoxelType=SimpleNamespace(WALL='wall')))
    written, requests = [], []
    answers = iter([['no', 'unknown'], ['no', 'yes'], ['yes', 'no']])

    def verify(rgb, boxes, context):
        requests.append(boxes)
        return next(answers)

    def fill(voxels, confidence, heights, floor):
        written.append(confidence[:, 0].tolist())

    fbe = SimpleNamespace(camera_to_agent=torch.eye(4), voxels={}, reset=lambda: None, _fill_occupied=fill)
    gate = VerifiedTargets(SimpleNamespace(fbe=fbe), None, verify, dict)
    gate.rgb = np.zeros((16, 16, 3), dtype=np.uint8)
    # Two original RGB boxes project to one CoIN depth pixel. Others lie at
    # exactly 4 m, far away, on the floor, or on a wall.
    near = [[0, 1, 4, 4], [2, 1, 5, 6]]
    gate.boxes = {1: near, 2: [[0, 0, 5, 5]], 3: [[1, 1, 6, 6]]}
    gate.camera_points = torch.zeros(3, 224, 224)
    gate.camera_points[2, 0, 0] = 3.9
    gate.camera_points[0, 0, 1:3] = torch.tensor([4., 6.])
    voxels = torch.tensor([[0, 0, z] for z in range(6)])
    fbe.voxels = nx.Graph()
    fbe.voxels.add_node((0, 0, 4), voxel_type='wall')
    tags = torch.tensor([[1.], [2.], [3.], [4.], [5.], [0.]])
    floor = torch.tensor([False, False, False, True, False, False])

    for _ in range(3):
        fbe._fill_occupied(voxels, tags, None, floor)
    assert requests == [near, near]  # no/unknown may be queried again; a commit skips future queries
    assert written == [[0.] * 6, [1., 0., 0., 0., 0., 0.], [1., 0., 0., 0., 0., 0.]]
    fbe.reset()
    assert not gate.decision.is_committed
    fbe._fill_occupied(voxels, tags, None, floor)
    assert requests == [near] * 3


def test_cow_supports_original_and_passive_only(monkeypatch):
    monkeypatch.setenv('ENABLE_INSTANCE_CONFIRMATION', 'false')
    monkeypatch.setenv('ENABLE_CANDIDATE_APPROACH', 'true')
    monkeypatch.setenv('VERIFY_BEFORE_CANDIDATE', 'false')
    assert not validate_settings()['avs']
    monkeypatch.setenv('ENABLE_INSTANCE_CONFIRMATION', 'true')
    with pytest.raises(ValueError, match='passive'):
        validate_settings()
    monkeypatch.setenv('ENABLE_CANDIDATE_APPROACH', 'false')
    assert validate_settings()['avs']
