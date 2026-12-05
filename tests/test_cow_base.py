"""The CoW map boundary is testable without detector weights, a GPU or an API key."""
import sys
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest
import torch

from nav_bases.cow_agent import CameraGrid, CoWNavAgent, VerifiedTargets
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
    gate = VerifiedTargets(SimpleNamespace(fbe=fbe, explore=None), None, verify, dict)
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

    fbe._fill_occupied(voxels, torch.zeros_like(tags), None, floor)
    assert not gate.after_non_yes and not requests
    written.clear()
    for expected in (True, False, False):
        fbe._fill_occupied(voxels, tags, None, floor)
        assert gate.after_non_yes is expected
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


def test_original_cow_passes_native_action_through_without_verified_navigation():
    def native_action(inputs):
        assert set(inputs) == {'rgb', 'depth', 'object_goal'}
        return 'RotateLeft'

    agent = CoWNavAgent.__new__(CoWNavAgent)
    agent.gate = None
    agent.depth = SimpleNamespace(MIN_DEPTH=0.5, MAX_DEPTH=10.)
    agent.policy = SimpleNamespace(act=native_action, fbe=SimpleNamespace(poll_roi_exists=lambda: True))
    agent.mapper_module = SimpleNamespace(depth_frame_to_camera_space_xyz_thor_grid=None)
    agent.dataset_goal_category = 'chair'
    agent.total_steps = agent.found_goal_times = 0
    obs = dict(rgb=np.zeros((1, 1, 3), dtype=np.uint8), depth=np.ones((1, 1, 1)),
               gps=np.zeros(2), compass=[0.])
    assert agent.act(obs) == {'action': 2}
    assert agent.mapper_module.depth_frame_to_camera_space_xyz_thor_grid is None


def test_verified_stop_uses_continuous_position_before_queued_actions():
    # The recorded toilet episode was 8 voxels away but only 0.88 m in metres.
    fbe = SimpleNamespace(camera_to_agent=torch.eye(4), roi_targets=[((12, -8, 5), None)],
                          voxel_size_m=0.125, reset=lambda: None, _fill_occupied=None)
    fbe.camera_to_agent[[0, 2], 3] = torch.tensor([0.625, 0.717])
    policy = SimpleNamespace(fbe=fbe, action_queue=['RotateLeft', 'MoveAhead'], explore=None)
    gate = VerifiedTargets(policy, None, None, dict)
    assert gate.navigate({}, None) == 'Stop'
    assert not policy.action_queue


def test_blocked_verified_approach_changes_direction_and_keeps_commit(monkeypatch):
    module = 'src.models.exploration.frontier_based_exploration'
    monkeypatch.setitem(sys.modules, module, SimpleNamespace(VoxelType=SimpleNamespace(
        OCCUPIED='occupied', WALL='wall')))
    graph = nx.Graph()
    graph.add_edge((0, 0, 2), (0, 0, 12), weight=10)
    graph.add_edge((1, 0, 2), (0, 0, 12), weight=11)
    nx.set_node_attributes(graph, 'free', 'voxel_type')
    fbe = SimpleNamespace(camera_to_agent=torch.eye(4), roi_targets=[((0, 0, 14), (0, 0, 12))],
                          voxels=graph, voxel_size_m=0.125, floor_height_vox=0, rotation_deg=30,
                          forward_dist=0.25, lookat_direction=torch.tensor([0., 0., 1.]),
                          reset=lambda: None, _fill_occupied=None)
    policy = SimpleNamespace(fbe=fbe, action_queue=['MoveAhead', 'MoveAhead'], explore=None)
    gate = VerifiedTargets(policy, None, None, dict)
    gate.decision.committed = [np.array([[0, 1.75, 0]])]
    observation = {'gps': np.zeros(2)}
    assert gate.navigate(observation, None) == 'MoveAhead'
    assert gate.navigate(observation, None) == 'RotateLeft'
    assert gate.detouring and gate.decision.is_committed
    assert policy.action_queue == ['MoveAhead']
    fbe.reset()
    assert not gate.detouring and not gate.decision.is_committed and not gate.blocked


@pytest.mark.parametrize('plan', [[], ['Stop'], ['RotateLeft']])
def test_missing_route_to_distant_verified_target_does_not_end_episode(plan, monkeypatch):
    module = 'src.models.exploration.frontier_based_exploration'
    monkeypatch.setitem(sys.modules, module, SimpleNamespace(VoxelType=SimpleNamespace(
        OCCUPIED='occupied', WALL='wall')))
    fbe = SimpleNamespace(camera_to_agent=torch.eye(4), roi_targets=[((0, 0, 16), None)],
                          voxels=nx.Graph(), voxel_size_m=0.125, floor_height_vox=0, rotation_deg=30,
                          forward_dist=0.25, lookat_direction=torch.tensor([0., 0., 1.]),
                          action_towards_next_roi=lambda: plan, reset=lambda: None, _fill_occupied=None)
    policy = SimpleNamespace(fbe=fbe, action_queue=[], explore=None)
    gate = VerifiedTargets(policy, None, None, dict)
    assert gate.navigate({'gps': np.zeros(2)}, None) == 'MoveAhead'
    assert gate.detouring


@pytest.mark.parametrize('has_alternative', [True, False])
def test_stuck_exploration_changes_frontier_only_after_non_yes(monkeypatch, has_alternative):
    module = 'src.models.exploration.frontier_based_exploration'
    monkeypatch.setitem(sys.modules, module, SimpleNamespace(VoxelType=SimpleNamespace(DBG='path')))
    old, disconnected, new = (1, 0, 4), (6, 0, 9), (-8, 0, 2)
    graph = nx.Graph()
    graph.add_nodes_from([old, disconnected, new], voxel_type='frontier')
    fbe = SimpleNamespace(voxels=graph, exploration_targets=[], visited_frontiers=set(), forward_dist=0.25,
                          _fill_occupied=None, reset=lambda: None, _get_neighbors_twentyfour=lambda p: [])
    policy = SimpleNamespace(fbe=fbe, action_queue=[])
    tried = []

    def plan():
        for point in fbe.exploration_targets:
            tried.append(point)
            if point != disconnected:
                graph.nodes[point]['voxel_type'] = 'path'
                return ['MoveAhead', 'RotateLeft', 'MoveAhead']
        return []

    def explore(obs, attention):
        if not policy.action_queue:
            policy.action_queue.extend(plan())
        if not policy.action_queue:
            fbe.reset()
            return 'RotateLeft'
        return policy.action_queue.pop(0)

    fbe.actions_toward_next_frontier = plan
    policy.explore = explore
    gate = VerifiedTargets(policy, None, None, dict)
    events = []
    gate.log_decision = lambda event, **kw: events.append(kw)
    gps = np.zeros(2)

    def step():
        # Like native CoW, regenerate frontiers each time and leave the path
        # unmarked until the planner runs.
        nx.set_node_attributes(graph, 'frontier', 'voxel_type')
        fbe.exploration_targets = [old, disconnected] + ([new] if has_alternative else [])
        return gate.explore({'gps': gps}, None)

    for _ in range(10):
        step()
    assert not events and not gate.blocked_forwards and gate.frontier == old
    gate.after_non_yes = True
    # One good translation resets two blocked attempts. Turns don't count.
    for _ in range(8):
        step()
        if gate.blocked_forwards == 2 and gate.explore_departure is not None:
            break
    assert gate.blocked_forwards == 2 and gate.explore_departure is not None
    gps[0] += 0.25
    step()
    assert not events and not gate.blocked_forwards
    for _ in range(10):
        action = step()
        if events:
            break
    assert len(events) == 1 and events[0]['from_frontier'] == list(old)
    assert disconnected in tried
    if has_alternative:
        assert events[0]['to_frontier'] == list(new) and action == 'MoveAhead'
        assert old in gate.skipped_frontiers
        gps[0] += 0.5
        step()
        assert not gate.skipped_frontiers
    else:
        assert events[0]['to_frontier'] is None and action == 'RotateLeft'
    assert gate.after_non_yes
    fbe.reset()
    assert gate.after_non_yes and not gate.skipped_frontiers and gate.frontier is None
