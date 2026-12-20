"""The VLFM base switch: AVS decision rules, and the PSG-Nav default path untouched."""
import ast
import os
import re
import subprocess
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]

from nav_bases.avs_decision import AVSDecision, Proposal, RejectionDecision, TwoVoteDecision  # noqa: E402


def cloud(x, y, n=50):
    pts = np.zeros((n, 4))
    pts[:, 0], pts[:, 1], pts[:, 3] = x, y, 1
    return pts


def test_far_boxes_are_never_verified():
    verify = mock.Mock()
    avs = AVSDecision(verify)
    assert avs.select([Proposal([0, 0, 1, 1], cloud(5, 0), 4.5)], None) == []
    verify.assert_not_called()


def test_one_yes_commits_and_no_unknown_leave_no_trace():
    answers = iter([['no', 'unknown'], ['unknown', 'yes']])
    verify = mock.Mock(side_effect=lambda *a: next(answers))
    avs = AVSDecision(verify)
    frame = [Proposal([0, 0, 1, 1], cloud(1, 0), 1.5), Proposal([2, 2, 3, 3], cloud(3, 0), 3.0)]
    assert avs.select(frame, None) == []
    assert not avs.is_committed
    # The same boxes are verified again: a no/unknown is not remembered.
    assert avs.select(frame, None) == [1]
    assert avs.is_committed and verify.call_count == 2
    boxes = verify.call_args[0][1]
    assert len(boxes) == 2  # all eligible boxes in one request


def test_gate_only_matches_all_yes_without_calling_the_verifier():
    verify = mock.Mock(return_value=['yes', 'yes'])
    gate = AVSDecision(mock.Mock(side_effect=AssertionError('unexpected verification')), gate_only=True)
    reference = AVSDecision(verify)
    frame = [Proposal([0, 0, 1, 1], points, distance) for points, distance in
             [(None, 0.5), (cloud(1, 0), 4.0), (cloud(2, 0), 3.99), (cloud(3, 0), 2.0)]]
    for decision in (gate, reference):
        assert decision.select(frame, None) == [2, 3]
        assert decision.select([Proposal([0, 0, 1, 1], cloud(2.3, 0), 4.3)], None) == [0]
        decision.withdraw('target_map_cleared')
        assert decision.select(frame, None) == [2, 3]
    assert gate.verification_calls == 0
    assert verify.call_count == 2


def test_after_commit_only_the_same_instance_refines_without_requests():
    verify = mock.Mock(return_value=['yes'])
    avs = AVSDecision(verify, same_instance_m=0.8)
    avs.select([Proposal([0, 0, 1, 1], cloud(2, 0), 2.0)], None)
    later = [Proposal([0, 0, 1, 1], cloud(2.5, 0), 2.0), Proposal([0, 0, 1, 1], cloud(6, 0), 3.0)]
    assert avs.select(later, None) == [0]
    assert verify.call_count == 1


def test_withdraw_resumes_verification():
    verify = mock.Mock(return_value=['yes'])
    avs = AVSDecision(verify)
    avs.select([Proposal([0, 0, 1, 1], cloud(2, 0), 2.0)], None)
    avs.withdraw('target_map_cleared')
    assert not avs.is_committed
    avs.select([Proposal([0, 0, 1, 1], cloud(9, 0), 2.0)], None)
    assert verify.call_count == 2


def test_unusable_proposals_are_skipped():
    verify = mock.Mock()
    avs = AVSDecision(verify)
    assert avs.select([Proposal([0, 0, 1, 1], None, 0.5)], None) == []
    verify.assert_not_called()


@pytest.mark.parametrize('policy, blocked', [('no', [0]), ('non_yes', [0, 1])])
def test_passive_rejection_filters_only_matching_geometry_until_episode_reset(policy, blocked):
    first = [Proposal([i, 0, i + 1, 1], cloud(2 * i, 0), 2) for i in range(3)]
    later = [Proposal(p.box, p.cloud + [0.15, 0, 0, 0], 2.1) for p in first]
    verify = mock.Mock(side_effect=[['no', 'unknown'], ['yes'] * (3 - len(blocked)), ['yes']])
    decision = RejectionDecision(verify, rejection_policy=policy)
    assert decision.select(first[:2], None, {'step': 1}) == []
    assert decision.select([later[0]], None, {'step': 2}) == []
    expected = [i for i in range(3) if i not in blocked]
    assert decision.select(later, None, {'step': 3}) == expected
    assert verify.call_args.args[2]['box_indices'] == expected
    decision.withdraw('target_map_cleared')
    assert decision.select([first[0]], None, {'step': 4}) == []
    assert verify.call_count == 2
    assert getattr(decision, 'approach_goal', None) is None
    decision.reset()
    assert decision.select([first[0]], None, {'step': 1}) == [0]


def test_two_votes_can_permanently_exclude_no_without_resetting_other_votes():
    a = Proposal([0, 0, 1, 1], cloud(1, 0), 2)
    b = Proposal([2, 0, 3, 1], cloud(4, 0), 2)
    verify = mock.Mock(side_effect=[['yes', 'yes'], ['no', 'unknown'], ['yes'], ['yes'], ['yes']])
    decision = TwoVoteDecision(verify, exclude_no=True)
    assert decision.select([a, b], None, {'step': 1}) == []
    assert decision.select([a, b], None, {'step': 2}) == []
    assert decision.first_votes[0] is None
    assert decision.select([a], None, {'step': 3}) == []
    assert decision.select([a, b], None, {'step': 4}) == [1]
    assert verify.call_args.args[2]['box_indices'] == [1]
    decision.withdraw('target_map_cleared')
    assert decision.select([a], None, {'step': 5}) == []
    assert verify.call_count == 3
    decision.reset()
    assert decision.select([a], None, {'step': 1}) == []
    assert decision.select([a], None, {'step': 2}) == [0]


def test_two_votes_exclude_first_no_and_do_not_double_count_same_frame():
    a = Proposal([0, 0, 1, 1], cloud(1, 0), 2)
    b = Proposal([2, 0, 3, 1], cloud(4, 0), 2)
    verify = mock.Mock(side_effect=[['no', 'yes', 'yes'], ['yes'], ['yes']])
    decision = TwoVoteDecision(verify, exclude_no=True)
    assert decision.select([a, b, b], None, {'step': 1}) == []
    assert decision.select([a, b], None, {'step': 1}) == []
    assert verify.call_args.args[2]['box_indices'] == [1]
    assert decision.select([a, b], None, {'step': 2}) == [1]


def test_passive_two_votes_require_distinct_near_steps_on_the_same_candidate():
    first = Proposal([0, 0, 1, 1], cloud(1, 0), 2)
    later = Proposal(first.box, cloud(1.4, 0), 2.4)
    other = Proposal([2, 0, 3, 1], cloud(4, 0), 2)
    far = Proposal(first.box, first.cloud, 4.0)
    verify = mock.Mock(side_effect=[['yes', 'yes'], ['yes'], ['unknown', 'yes'], ['yes'], ['yes'], ['yes']])
    decision = TwoVoteDecision(verify)
    assert decision.select([far], None, {'step': 0}) == []
    assert decision.select([first, first], None, {'step': 1}) == []
    assert decision.select([first], None, {'step': 1}) == []
    assert len(decision.first_votes) == 1
    assert decision.select([later, other], None, {'step': 2}) == []
    assert getattr(decision, 'approach_goal', None) is None
    assert decision.select([later], None, {'step': 5}) == [0]
    decision.withdraw('target_map_cleared')
    assert decision.select([later], None, {'step': 6}) == []
    decision.reset()
    assert decision.select([later], None, {'step': 10}) == []
    assert verify.call_count == 6


@pytest.mark.parametrize('pose,eligible', [
    ((.3, .4, 170), True),  # exactly 0.5 m, no turn
    ((.499, 0, -161), False),  # 29 degrees across the wrap
    ((0, 0, -160), True),  # 30 degrees, no movement
    ((0, 0, 140), True),
    ((0, 0, 140.001), False),
    ((0, 0, 170), False),
])
def test_view_gate_displacement_or_shortest_turn(pose, eligible):
    verify = mock.Mock(return_value=['yes'])
    log = mock.Mock()
    poses = iter([(0, 0, 170), pose])
    decision = TwoVoteDecision(verify, view_pose=lambda: next(poses), log=log)
    frame = [Proposal([0, 0, 1, 1], cloud(1, 0), 2)]
    assert decision.select(frame, None, {'step': 1}) == []
    assert decision.select(frame, None, {'step': 2}) == ([0] if eligible else [])
    assert verify.call_count == decision.verification_calls == 1 + int(eligible)
    event, = [c.kwargs for c in log.call_args_list if c.args[0] == 'vlfm_vote_view']
    assert event['first_yes_step'] == 1 and event['eligible'] == eligible


def test_view_gate_retains_first_pose_and_filters_each_track_separately():
    a = Proposal([0, 0, 1, 1], cloud(1, 0), 2)
    b = Proposal([2, 0, 3, 1], cloud(4, 0), 2)
    pose = [0, 0, 0]
    verify = mock.Mock(side_effect=[['yes'], ['yes'], ['unknown'], ['no'], ['yes'], ['yes'], ['yes']])
    decision = TwoVoteDecision(verify, view_pose=lambda: pose)
    assert decision.select([a], None, {'step': 1}) == []
    pose[0] = .25
    assert decision.select([a, a, b], None, {'step': 2}) == []
    assert verify.call_args.args[2]['box_indices'] == [2]
    pose[0] = .5
    # Reordering boxes must not transfer the first pose from a to b.
    for step in (3, 4, 5):
        assert decision.select([b, a], None, {'step': step}) == ([1] if step == 5 else [])
        assert verify.call_args.args[2]['box_indices'] == [1]
    assert decision.select([a], None, {'step': 6}) == [0]  # geometry only
    assert verify.call_count == 5
    decision.withdraw('target_map_cleared')
    pose[0] = 1.
    assert decision.select([a], None, {'step': 7}) == []
    decision.reset()
    pose[0] = 2.
    assert decision.select([a], None, {'step': 1}) == []
    assert verify.call_count == 7


def test_nearby_yes_cannot_take_a_better_matching_negative_candidates_vote():
    old = Proposal([0, 0, 1, 1], cloud(1, 0), 2)
    neighbour = Proposal([2, 0, 3, 1], cloud(1.4, 0), 2)
    decision = TwoVoteDecision(mock.Mock(side_effect=[['yes'], ['yes', 'no'], ['yes']]))
    assert decision.select([old], None, {'step': 1}) == []
    assert decision.select([neighbour, old], None, {'step': 2}) == []
    assert decision.select([neighbour], None, {'step': 3}) == [0]


def test_new_rejection_does_not_cancel_a_separately_boxed_yes_in_the_same_batch():
    no = Proposal([0, 0, 1, 1], cloud(2, 0), 2)
    yes = Proposal([2, 0, 3, 1], cloud(2.3, 0), 2)
    decision = RejectionDecision(mock.Mock(return_value=['no', 'yes']), rejection_policy='non_yes')
    assert decision.select([no, yes], None, {'step': 1}) == [1]
    assert decision.select([no, yes], None, {'step': 2}) == [1]


@pytest.mark.parametrize('case', ['no_target', 'move', 'pointnav_stop', 'reached', 'stuck', 'frontier_stop'])
def test_provisional_waypoint_is_not_a_committed_stop(case):
    from types import SimpleNamespace
    import torch
    from nav_bases.vlfm_agent import _CandidateApproachExploration

    class Frontier:
        def _explore(self, observations):
            # Even if the next frontier is near the old waypoint, the discarded STOP
            # must not be present in PointNav's recurrent state.
            assert not self.stale_stop
            return torch.tensor([[0 if case == 'frontier_stop' else 2]])

    class Policy(_CandidateApproachExploration, Frontier):
        _stop_action = torch.tensor([[0]])

        def _pointnav(self, xy, stop):
            assert not stop
            self.stale_stop = case != 'move'
            return torch.tensor([[0 if self.stale_stop else 1]])

    p = Policy()
    goal = np.array([0.5 if case == 'reached' else 3., 0.])
    p.avs = SimpleNamespace(approach_goal=None if case == 'no_target' else goal, release_approach=mock.Mock())
    p.avs_context = lambda: {'step': 99}
    p._pointnav_stop_radius = 0.9
    p._observations_cache = {'robot_xy': np.zeros(2)}
    p._last_approach_xy = np.zeros(2)
    p._stationary_approach_steps = 11 if case == 'stuck' else 0
    p._pointnav_policy = SimpleNamespace(reset=mock.Mock(side_effect=lambda: setattr(p, 'stale_stop', False)))
    p.stale_stop = False
    p._policy_info = {}
    with mock.patch.object(p, '_pointnav', wraps=p._pointnav) as local, mock.patch('utils.instance_verifier.log_instance_verification'):
        action = p._explore({})
    assert action.item() == {'move': 1, 'frontier_stop': 0}.get(case, 2)
    assert local.call_count == int(case in ('move', 'pointnav_stop', 'frontier_stop'))
    if case in ('reached', 'stuck', 'pointnav_stop', 'frontier_stop'):
        p.avs.release_approach.assert_called_once_with('pointnav_stop' if case == 'frontier_stop' else case, {'step': 99})
        p._pointnav_policy.reset.assert_called_once()
    else:
        p.avs.release_approach.assert_not_called()
        p._pointnav_policy.reset.assert_not_called()


@pytest.mark.parametrize('preset, threshold, admission, radius', [
    ('RA', 1, True, None), ('B', 1, False, None), ('E5', 2, False, None), ('E1', 0, False, None),
    ('A0E5', 2, False, None), ('A0E5_view', 2, False, None), ('A0E5_no', 2, False, None),
    *[('A0', 1, False, r) for r in (None, 2, 3, 5)],
])
def test_selection_presets_wire_actual_agent(preset, threshold, admission, radius, monkeypatch):
    from types import SimpleNamespace as NS
    from nav_bases import vlfm_agent as mod
    from nav_bases.vlfm_approach import ApproachDecision
    from tools.run_instance_ablation import settings

    gated = preset == 'A0E5_view'
    monkeypatch.setenv('VLFM_VIEW_GATED_VOTE', str(gated))
    for k, v in settings('A0E5' if preset.startswith('A0E5') else preset, nav_base='vlfm',
                         overrides={'INSTANCE_VERIFICATION_PROMPT': 'match_visible_evidence'}).items():
        monkeypatch.setenv(k, v)
    if preset == 'A0E5_no':
        monkeypatch.setenv('INSTANCE_REJECTION_POLICY', 'no')
    if radius is None:
        monkeypatch.delenv('VLFM_VERIFICATION_RADIUS_M', raising=False)
    else:
        monkeypatch.setenv('VLFM_VERIFICATION_RADIUS_M', str(radius))
    sensor = NS(HFOV=79, WIDTH=640, HEIGHT=480, POSITION=(0, .88, 0))
    config = NS(ENVIRONMENT=NS(MAX_EPISODE_STEPS=1000, ATOMIC_ACTIONS=True),
                SIMULATOR=NS(RGB_SENSOR=sensor, DEPTH_SENSOR=sensor))
    monkeypatch.setattr(mod, 'build_policy_class', lambda: lambda **kw: NS(avs=None))
    monkeypatch.setattr(mod, 'check_servers', lambda: None)
    monkeypatch.setattr(mod.runtime, 'check_assets', lambda groups: None)
    monkeypatch.setattr(mod, 'bypass_proxy_for_local_servers', lambda: None)
    monkeypatch.setattr('utils.runtime_config.config_summary', lambda cfg: {})
    monkeypatch.setattr('utils.log_utils.log_event', lambda *args, **kw: None)
    monkeypatch.setattr('utils.model_client.get_model_client', lambda port: None)
    stages = []

    def verifier(client, rgb, boxes, category, attrs, log_context):
        stages.append(log_context['stage'])
        return ['yes']

    monkeypatch.setattr('utils.instance_verifier.verify_candidate_decisions', verifier)
    a = mod.VLFMNavAgent(config, NS(dataset='instancenav'))
    a.obj_goal, a.goal_attributes = 'chair', {}
    if preset == 'E1':
        assert a.policy.avs is None
        return
    if preset.startswith('A0E5'):
        assert type(a.policy.avs) is TwoVoteDecision
        assert a.policy.avs.exclude_no == (preset == 'A0E5_no')
        candidate = Proposal([0, 0, 4, 4], cloud(1, 1), 2)
        for step, angle in enumerate((150, 150, -180) if gated else (150, 150), 1):
            a.total_steps = step
            a.policy._observations_cache = {'robot_xy': np.zeros(2), 'robot_heading': np.float32(np.deg2rad(angle))}
            accepted = a.policy.avs.select([candidate], None, a.policy.avs_context())
            assert accepted == ([0] if step == (3 if gated else 2) else [])
        assert stages == ['goal_confirmation'] * 2
        return
    assert type(a.policy.avs) is (AVSDecision if preset == 'A0' else ApproachDecision)
    limit = 4 if radius is None else radius
    assert a.policy.avs.distance_threshold == limit
    if preset == 'A0':
        boundary = Proposal([0, 0, 4, 4], cloud(1, 1), limit)
        assert a.policy.avs.select([boundary], None, a.policy.avs_context()) == []
        assert not stages
    candidate = Proposal([0, 0, 4, 4], cloud(1, 1), limit - 0.01)
    for step in range(1, threshold + 1):
        a.total_steps = step
        accepted = a.policy.avs.select([candidate], None, a.policy.avs_context())
        assert accepted == ([0] if step == threshold else [])
    assert stages == ((['candidate_admission'] if admission else []) + ['goal_confirmation']) * threshold


def test_depth_normalisation_matches_vlfm_sensor():
    from nav_bases.vlfm_agent import normalise_depth
    depth = np.array([[0.2, 0.5], [2.75, 9.0]], dtype=np.float32)[..., None]
    np.testing.assert_allclose(normalise_depth(depth), [[0, 0], [0.5, 1]], atol=1e-6)


def test_instancenav_targets_map_to_vlfm_classes():
    from nav_bases.vlfm_agent import vlfm_target_name
    assert vlfm_target_name('instancenav', 'plant') == 'potted plant'
    assert vlfm_target_name('instancenav', 'tv_monitor') == 'tv'
    assert vlfm_target_name('coin', 'office_chair') == 'office chair'
    with pytest.raises(ValueError):
        vlfm_target_name('instancenav', 'lamp')


def test_recall_reuses_scores_never_reads_future_frames_or_prior_episodes():
    from nav_bases.vlfm_recall import EvidenceRecall
    itm = mock.Mock()
    client = mock.Mock()
    recall = EvidenceRecall(itm, client, 500)
    recall.reset('chair', {'intrinsic_attributes': 'blue chair'})
    rgb = np.zeros((32, 64, 3), np.uint8)
    depth = np.full(rgb.shape[:2], .3)
    transform = np.eye(4)
    for step in range(1, 10):
        transform[0, 3] = max(0, step - 2)
        itm.cosine.return_value = step / 10
        assert recall.cosine(rgb, 'chair') == step / 10
        recall.observe(step, rgb, depth, transform, 100)
        if step == 2:
            assert [v.step for v in recall.views] == [2]
    assert [v.step for v in recall.views] == [9, 8, 7, 6, 5, 4]
    assert recall.views[-1].transform[0, 3] == 2
    assert recall.retrieve({'step': 450}, False) is None
    client.complete.assert_not_called()
    client.complete.side_effect = ['{"image_index":1}', '{"bbox_2d":[250,250,750,750]}']
    view, box = recall.retrieve({'step': 451}, False)
    assert (view.step, box) == (8, [16, 8, 48, 24])
    assert recall.retrieve({'step': 452}, True) is None
    assert client.complete.call_count == 2 and itm.cosine.call_count == 9
    recall.reset('bed', {'intrinsic_attributes': 'red bed'})
    assert not recall.views and not recall.used and recall.score is None
    assert recall.retrieve({'step': 20}, True) is None


def test_recall_can_abstain_at_frontier_stop_and_rejects_malformed_boxes():
    from nav_bases.vlfm_recall import EvidenceRecall, parse_box
    recall = EvidenceRecall(mock.Mock(), mock.Mock(), 1000, stop_only=True)
    recall.score = .3
    recall.observe(1, np.zeros((10, 10, 3), np.uint8), np.ones((10, 10)), np.eye(4), 10)
    recall.client.complete.return_value = '{"bbox_2d":[]}'
    assert recall.retrieve({'step': 980}, False) is None and not recall.used
    recall.client.complete.assert_not_called()
    assert recall.retrieve({'step': 981}, True) is None and recall.used
    assert parse_box('[250,250,750,750]', (64, 32)) == [16, 8, 48, 24]
    for raw in ('{"bbox_2d":[4,5,0,1]}', '{"bbox_2d":[0,0,1024,200]}', '{"bbox_2d":[false,0,1000,1000]}'):
        with pytest.raises(ValueError):
            parse_box(raw, (640, 480))


@pytest.mark.parametrize('threshold,kept', [(None, [0]), ('0.05', [0, 1]), ('0.20', [])])
def test_defer_iou_threshold_on_unboxed_localization(monkeypatch, threshold, kept):
    from nav_bases.vlfm_recall import DeferredMatch, EvidenceRecall
    from nav_bases.vlfm_runtime import validate_avs_settings
    monkeypatch.setenv('VLFM_DEFER_DISPUTED', 'true')
    monkeypatch.setenv('ENABLE_CANDIDATE_APPROACH', 'false')
    monkeypatch.setenv('VERIFY_BEFORE_CANDIDATE', 'false')
    monkeypatch.setenv('ENABLE_INSTANCE_CONFIRMATION', 'true')
    monkeypatch.setenv('PSGNAV_MODEL_BACKEND', 'openai')
    if threshold is None:
        monkeypatch.delenv('VLFM_DEFER_IOU', raising=False)
    else:
        monkeypatch.setenv('VLFM_DEFER_IOU', threshold)
    memory = EvidenceRecall(mock.Mock(), mock.Mock(), 500)
    memory.reset('chair', {'intrinsic_attributes': 'blue chair ' * 15})
    memory.client.complete.return_value = '[0,0,1000,1000]'
    avs = DeferredMatch(mock.Mock(return_value=['yes', 'yes']), evidence=memory,
                        pose=lambda: (0., 0., 0.), defer_iou=validate_avs_settings()['defer_iou'])
    # The two proposals cover exactly 10% and 5% of the localized box.
    items = [Proposal([0, 0, w, 20], cloud(2, w), 2.) for w in (2, 1)]
    assert avs.select(items, np.zeros((20, 20, 3), np.uint8), {'step': 1}) == kept
    assert bool(avs.fallback) == (not kept)


@pytest.mark.parametrize('long_query', [False, True])
def test_disputed_matches_are_reversible_once_a_view_changes_or_exploration_ends(long_query):
    from nav_bases.vlfm_recall import DeferredMatch, EvidenceRecall
    memory = EvidenceRecall(mock.Mock(), mock.Mock(), 500)
    memory.reset('chair', {'intrinsic_attributes': 'blue chair ' * (15 if long_query else 1)})
    memory.client.complete.side_effect = (['{"bbox_2d":[700,700,900,900]}', '{"bbox_2d":[0,0,400,400]}']
                                          if long_query else ['{"overall":"conflict"}', '{"overall":"support"}'])
    verify = mock.Mock(return_value=['yes'])
    pose = mock.Mock(return_value=(0., 0., 0.))
    avs = DeferredMatch(verify, evidence=memory, pose=pose)
    item = Proposal([0, 0, 4, 4], cloud(2, 1), 2.)
    rgb = np.zeros((10, 10, 3), np.uint8)
    assert avs.select([item], rgb, {'step': 1}) == []
    assert not avs.is_committed and avs.take_fallback(2, False) is None
    assert avs.select([item], rgb, {'step': 2}) == [] and verify.call_count == 1
    pose.return_value = (1., 0., 0.)
    assert avs.select([item], rgb, {'step': 3}) == [0] and verify.call_count == 2
    avs.reset()
    assert avs.fallback is None and not avs.disputes
    memory.client.complete.side_effect = None
    memory.client.complete.return_value = '{"bbox_2d":[700,700,900,900]}' if long_query else '{"overall":"conflict"}'
    assert avs.select([item], rgb, {'step': 8}) == []
    step, indices, points = avs.take_fallback(12, True)
    assert (step, indices) == (8, [0])
    np.testing.assert_array_equal(points, item.cloud)
    assert avs.take_fallback(13, True) is None


@pytest.mark.parametrize('response,kept', [
    ('{"bbox_2d":[]}', []), ('[700,700,900,900]', []), ('[[0,0]]', [0, 1]),
    ('[0,0,400,400]', [0]), ('[500,0,900,400]', [1])])
def test_ground_check_keeps_localized_positives_and_defers_valid_empty_answers(response, kept):
    from nav_bases.vlfm_recall import DeferredMatch, EvidenceRecall
    memory = EvidenceRecall(mock.Mock(), mock.Mock(), 500)
    memory.reset('chair', {'intrinsic_attributes': 'blue chair'})
    memory.client.complete.return_value = response
    avs = DeferredMatch(mock.Mock(return_value=['yes', 'yes']), evidence=memory,
                        pose=lambda: (0., 0., 0.), ground_check=True)
    rgb = np.zeros((10, 10, 3), np.uint8)
    items = [Proposal([x, 0, x+4, 4], cloud(2, x), 2.) for x in (0, 5)]
    assert avs.select(items, rgb, {'step': 1}) == kept
    assert bool(avs.fallback) == (not kept)
    assert np.array_equal(np.asarray(memory.client.complete.call_args.kwargs['image']), rgb)


@pytest.mark.parametrize('response,kept', [
    ('{"bbox_2d":[]}', [0, 1]), ('[700,700,900,900]', []), ('[[0,0]]', [0, 1]),
    ('[0,0,400,400]', [0]), ('[500,0,900,400]', [1])])
def test_uniform_check_uses_original_localization_and_abstains_on_empty(response, kept):
    from nav_bases.vlfm_recall import DeferredMatch, EvidenceRecall
    memory = EvidenceRecall(mock.Mock(), mock.Mock(), 500)
    memory.reset('chair', {'intrinsic_attributes': 'blue chair'})
    memory.client.complete.return_value = response
    avs = DeferredMatch(mock.Mock(return_value=['yes', 'yes']), evidence=memory,
                        pose=lambda: (0., 0., 0.), uniform_check=True)
    items = [Proposal([x, 0, x+4, 4], cloud(2, x), 2.) for x in (0, 5)]
    assert avs.select(items, np.zeros((10, 10, 3), np.uint8), {'step': 1}) == kept
    assert bool(avs.fallback) == (not kept)
    prompt = memory.client.complete.call_args_list[0].args[0]
    assert 'bbox_2d' in prompt and 'generic category match' not in prompt


@pytest.mark.parametrize('decision,keep,retain', [
    ('match', True, False), ('unclear', False, True), ('conflict', False, False)])
def test_context_check_uses_only_nearby_past_views(decision, keep, retain):
    from nav_bases.vlfm_recall import DeferredMatch, EvidenceRecall
    memory = EvidenceRecall(mock.Mock(), mock.Mock(), 500)
    memory.reset('chair', {'intrinsic_attributes': 'blue chair'})
    memory.client.complete.return_value = '{"decision":"' + decision + '"}'
    pose = mock.Mock()
    avs = DeferredMatch(mock.Mock(return_value=['yes']), evidence=memory, pose=pose, context_check=True)
    rgb = np.zeros((24, 32, 3), np.uint8)
    for t, p in enumerate([(0, 0, 30), (3, 0, -30), (0, 0, 90)], 1):
        pose.return_value = p
        avs.select([], rgb, {'step': t})
    pose.return_value = (0, 0, 0)
    item = Proposal([0, 0, 12, 12], cloud(2, 1), 2.)
    assert bool(avs.select([item], rgb, {'step': 4})) == keep
    assert bool(avs.fallback) == retain
    assert len(memory.client.complete.call_args.kwargs['images']) == 2
    avs.reset()
    assert not avs.recent


@pytest.mark.parametrize('env,ok', [
    ({'VLFM_DEFER_DISPUTED': 'uniform', 'ENABLE_CANDIDATE_APPROACH': 'false',
      'ENABLE_INSTANCE_CONFIRMATION': 'true', 'PSGNAV_MODEL_BACKEND': 'openai'}, True),
    ({'VLFM_DEFER_DISPUTED': 'ground', 'ENABLE_CANDIDATE_APPROACH': 'false',
      'ENABLE_INSTANCE_CONFIRMATION': 'true', 'PSGNAV_MODEL_BACKEND': 'openai'}, True),
    ({'ENABLE_CANDIDATE_APPROACH': 'false', 'VLFM_EVIDENCE_RECALL': 'true',
      'ENABLE_INSTANCE_CONFIRMATION': 'true', 'PSGNAV_MODEL_BACKEND': 'openai'}, True),
    ({'ENABLE_CANDIDATE_APPROACH': 'false', 'VLFM_EVIDENCE_RECALL': 'stop', 'VLFM_DEFER_DISPUTED': 'true',
      'ENABLE_INSTANCE_CONFIRMATION': 'true', 'PSGNAV_MODEL_BACKEND': 'siliconflow',
      'QWEN_MODEL_NAME': 'Qwen/Qwen3-VL-8B-Instruct'}, True),
    ({'ENABLE_CANDIDATE_APPROACH': 'false', 'VLFM_EVIDENCE_RECALL': 'stop',
      'ENABLE_INSTANCE_CONFIRMATION': 'true', 'PSGNAV_MODEL_BACKEND': 'siliconflow',
      'QWEN_MODEL_NAME': 'other'}, False),
    ({'ENABLE_CANDIDATE_APPROACH': 'false', 'VLFM_EVIDENCE_RECALL': 'true',
      'INSTANCE_CONFIRMATION_THRESHOLD': '2', 'INSTANCE_CONFIRMATION_COUNT_UNIT': 'frame'}, False),
    ({'ENABLE_INSTANCE_CONFIRMATION': 'false'}, True),
    ({'ENABLE_CANDIDATE_APPROACH': 'false'}, True),
    ({'ENABLE_CANDIDATE_APPROACH': 'true'}, True),
    ({'ENABLE_CANDIDATE_APPROACH': 'true', 'VERIFY_BEFORE_CANDIDATE': 'true'}, True),
    ({'ENABLE_CANDIDATE_APPROACH': 'true', 'INSTANCE_CONFIRMATION_THRESHOLD': '2',
      'INSTANCE_CONFIRMATION_COUNT_UNIT': 'frame'}, True),
    ({'ENABLE_CANDIDATE_APPROACH': 'true', 'INSTANCE_CONFIRMATION_THRESHOLD': '2',
      'INSTANCE_CONFIRMATION_COUNT_UNIT': 'detection'}, False),
    ({'ENABLE_CANDIDATE_APPROACH': 'false', 'INSTANCE_CONFIRMATION_THRESHOLD': '2'}, False),
    ({'ENABLE_CANDIDATE_APPROACH': 'false', 'INSTANCE_CONFIRMATION_THRESHOLD': '2',
      'INSTANCE_CONFIRMATION_COUNT_UNIT': 'frame'}, True),
    ({'VLFM_VIEW_GATED_VOTE': 'true', 'ENABLE_CANDIDATE_APPROACH': 'false'}, False),
    ({'VLFM_VIEW_GATED_VOTE': 'true', 'ENABLE_CANDIDATE_APPROACH': 'true',
      'INSTANCE_CONFIRMATION_THRESHOLD': '2', 'INSTANCE_CONFIRMATION_COUNT_UNIT': 'frame'}, False),
    ({'VLFM_VIEW_GATED_VOTE': 'true', 'ENABLE_CANDIDATE_APPROACH': 'false',
      'INSTANCE_CONFIRMATION_THRESHOLD': '2', 'INSTANCE_CONFIRMATION_COUNT_UNIT': 'frame'}, True),
    ({'ENABLE_CANDIDATE_APPROACH': 'false', 'INSTANCE_REJECTION_POLICY': 'no'}, True),
    ({'ENABLE_CANDIDATE_APPROACH': 'false', 'INSTANCE_REJECTION_POLICY': 'non_yes'}, True),
    ({'ENABLE_CANDIDATE_APPROACH': 'false', 'INSTANCE_REJECTION_POLICY': 'no', 'VLFM_GATE_ONLY': 'true'}, False),
    ({'ENABLE_CANDIDATE_APPROACH': 'true', 'INSTANCE_REJECTION_POLICY': 'no'}, False),
    ({'ENABLE_CANDIDATE_APPROACH': 'false', 'INSTANCE_REJECTION_POLICY': 'no',
      'INSTANCE_CONFIRMATION_THRESHOLD': '2', 'INSTANCE_CONFIRMATION_COUNT_UNIT': 'frame'}, True),
    ({'ENABLE_CANDIDATE_APPROACH': 'false', 'INSTANCE_REJECTION_POLICY': 'no',
      'VLFM_VIEW_GATED_VOTE': 'true', 'INSTANCE_CONFIRMATION_THRESHOLD': '2', 'INSTANCE_CONFIRMATION_COUNT_UNIT': 'frame'}, False),
    ({'ENABLE_CANDIDATE_APPROACH': 'false', 'INSTANCE_REJECTION_POLICY': 'non_yes',
      'INSTANCE_CONFIRMATION_THRESHOLD': '2', 'INSTANCE_CONFIRMATION_COUNT_UNIT': 'frame'}, False),
])
def test_vlfm_avs_supported_settings(env, ok):
    from nav_bases.vlfm_agent import validate_avs_settings
    keys = ['ENABLE_INSTANCE_CONFIRMATION', 'ENABLE_CANDIDATE_APPROACH', 'INSTANCE_CONFIRMATION_THRESHOLD',
            'INSTANCE_REJECTION_POLICY', 'VERIFY_BEFORE_CANDIDATE', 'VLFM_GATE_ONLY', 'INSTANCE_CONFIRMATION_COUNT_UNIT',
            'VLFM_VIEW_GATED_VOTE', 'VLFM_EVIDENCE_RECALL', 'VLFM_DEFER_DISPUTED']
    clean = {k: v for k, v in os.environ.items() if k not in keys}
    with mock.patch.dict(os.environ, {**clean, 'VERIFY_BEFORE_CANDIDATE': 'false', **env}, clear=True):
        if ok:
            validate_avs_settings()
        else:
            with pytest.raises(ValueError):
                validate_avs_settings()


def test_psgnav_entry_point_does_not_reference_the_vlfm_base():
    source = (ROOT / 'PSG_Nav.py').read_text()
    assert 'nav_bases' not in source and 'vlfm' not in source.lower()
    for package in ('utils', 'configs', 'graph'):
        for path in (ROOT / package).rglob('*.py'):
            assert 'nav_bases' not in path.read_text(), path


def test_vlfm_entry_point_only_swaps_the_agent_class():
    tree = ast.parse((ROOT / 'VLFM_Nav.py').read_text())
    assigns = [node for node in ast.walk(tree) if isinstance(node, ast.Assign)]
    targets = {ast.unparse(t) for node in assigns for t in node.targets}
    assert targets == {"os.environ['NAV_BASE']", 'PSG_Nav.PSG_Nav_Agent'}


def _launcher_commands(*extra):
    env = {**os.environ, 'PSGNAV_PYTHON': '/bin/true'}
    script = ROOT / 'scripts/run_instance100.sh'
    text = script.read_text()
    return text, subprocess.run(['bash', '-n', str(script)], capture_output=True, env=env)


def test_launcher_defaults_to_psgnav():
    text, result = _launcher_commands()
    assert result.returncode == 0, result.stderr
    assert ': "${NAV_BASE:=psgnav}"' in text
    assert '  psgnav) nav_entry=PSG_Nav.py ;;' in text
    # Both evaluation commands go through the switch; no command hard-codes an entry point.
    commands = [line for line in text.splitlines()
                if '"$psgnav_python" -u' in line and 'tools/' not in line]
    assert len(commands) == 2 and all('"${nav_entry}"' in line for line in commands)


def test_launcher_rejects_unknown_base():
    result = subprocess.run(['bash', str(ROOT / 'scripts/run_instance100.sh'), '--nav-base', 'sgnav',
                             '--check-only'], capture_output=True, text=True, cwd=ROOT,
                            env={**os.environ, 'PSGNAV_PYTHON': '/bin/true'})
    assert result.returncode == 2 and 'NAV_BASE must be psgnav, vlfm or cow' in result.stderr


@pytest.mark.parametrize('script,other', [
    ('run_instance100.sh', ['--full']),
    ('run_coin.sh', ['--full']),
    ('run_coin.sh', ['--subset', '100']),
    ('run_coin.sh', ['--split', 'val_seen']),
    ('run_coin.sh', ['--config', 'configs/coin_contextnav.yaml']),
    ('run_coin.sh', ['--seed', '78']),
])
def test_frozen_exploration_rejects_conflicting_selection(script, other):
    for args in (['--explore', *other], [*other, '--explore']):
        result = subprocess.run(['bash', str(ROOT / 'scripts' / script), '--check-only', *args],
                                env={**os.environ, 'PSGNAV_PYTHON': '/bin/true'}, cwd=ROOT,
                                capture_output=True, text=True)
        assert result.returncode == 2 and '--explore' in result.stderr, result.stderr


def _coin_launcher(tmp_path, script, *options):
    """Run a CoIN launcher with --check-only --full; a fake python records NAV_BASE."""
    fake_python = tmp_path / 'python'
    capture = tmp_path / 'capture'
    fake_python.write_text('#!/bin/bash\necho "$NAV_BASE" >> "$NAV_BASE_CAPTURE"\n'
                           'if [[ "$1" == "-" ]]; then cat >/dev/null; fi\n')
    fake_python.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k not in ('NAV_BASE', 'ENABLE_CANDIDATE_APPROACH',
                                                            'ENABLE_INSTANCE_CONFIRMATION')}
    env.update(PSGNAV_PYTHON=str(fake_python), NAV_BASE_CAPTURE=str(capture))
    result = subprocess.run(['bash', script, '--check-only', '--full', *options], env=env,
                            capture_output=True, text=True, cwd=ROOT)
    lines = capture.read_text().splitlines() if capture.exists() else []
    return result, lines[-1] if lines else None


def test_coin_launcher_defaults_to_psgnav(tmp_path):
    text = (ROOT / 'scripts/run_coin.sh').read_text()
    assert ': "${NAV_BASE:=psgnav}"' in text and '  psgnav) nav_entry=PSG_Nav.py ;;' in text
    commands = [line for line in text.splitlines() if '"$psgnav_python" -u' in line and 'tools/' not in line]
    assert commands == ['nav_cmd=("$psgnav_python" -u "$nav_entry" --dataset coin --dataset_split "$split" '
                        '--config "$config"']
    result, base = _coin_launcher(tmp_path, 'scripts/run_coin.sh')
    assert result.returncode == 0, result.stderr
    assert base == 'psgnav' and 'NAV_BASE: psgnav' in result.stdout


def test_coin_launcher_runs_vlfm_variants(tmp_path):
    result, base = _coin_launcher(tmp_path, 'scripts/run_coin.sh', '--nav-base', 'vlfm',
                                  '--enable-instance-confirmation', 'false')
    assert result.returncode == 0, result.stderr
    assert base == 'vlfm'
    result, base = _coin_launcher(tmp_path, 'scripts/run_coin_e0.sh', '--nav-base', 'vlfm')
    assert result.returncode == 0, result.stderr
    assert base == 'vlfm' and 'NAV_BASE: vlfm' in result.stdout
    result, base = _coin_launcher(tmp_path, 'scripts/run_coin.sh', '--nav-base', 'vlfm',
                                  '--enable-candidate-approach', 'false', '--instance-confirmation-threshold', '2',
                                  '--instance-confirmation-count-unit', 'frame', '--vlfm-view-gated-vote', 'true')
    assert result.returncode == 0, result.stderr
    assert base == 'vlfm' and 'VLFM_VIEW_GATED_VOTE: true' in result.stdout


@pytest.mark.parametrize('options,message', [
    (['--vlfm-view-gated-vote', 'true'], '--vlfm-view-gated-vote requires VLFM'),
    (['--nav-base', 'sgnav'], 'NAV_BASE must be psgnav, vlfm or cow'),
    (['--nav-base', 'vlfm'], 'Select --enable-candidate-approach'),  # Require an explicit VLFM approach mode.
])
def test_coin_launcher_rejects_bad_vlfm_settings(tmp_path, options, message):
    result, base = _coin_launcher(tmp_path, 'scripts/run_coin.sh', *options)
    assert result.returncode == 2 and message in result.stderr and base is None


def test_vlfm_policy_uses_official_settings_on_every_benchmark():
    source = (ROOT / 'nav_bases/vlfm_agent.py').read_text()
    assert 'settings = dict(VLFM_POLICY_DEFAULTS)\n' in source
    from nav_bases.vlfm_agent import VLFM_POLICY_DEFAULTS
    assert (VLFM_POLICY_DEFAULTS['pointnav_stop_radius'], VLFM_POLICY_DEFAULTS['non_coco_threshold'],
            VLFM_POLICY_DEFAULTS['max_obstacle_height'], VLFM_POLICY_DEFAULTS['agent_radius']) == (0.9, 0.4, 0.88, 0.18)


def test_detections_vlfm_discards_are_never_verified():
    from nav_bases.vlfm_agent import vlfm_range_ids
    # Mask at the image edge (too_offset): VLFM deletes the whole cloud, so no verification.
    assert vlfm_range_ids(True, [1.2, 1.3], 5.0) is None
    # No point within 95% of max depth: no lasting target either.
    assert vlfm_range_ids(False, [4.9, 5.0], 5.0) is None
    ids = vlfm_range_ids(False, [1.2, 4.9], 5.0)
    assert ids[0] == 1 and 0 < ids[1] < 1


def test_proposal_skips_what_vlfm_discards():
    source = (ROOT / 'nav_bases/vlfm_agent.py').read_text()
    body = source.split('def _proposal', 1)[1].split('return VLFMPolicy', 1)[0]
    assert 'vlfm_range_ids(too_offset(mask), local_cloud[:, 0], max_depth)' in body
    assert 'if within_range is None:\n                # VLFM keeps no point' in body


def test_ablation_launcher_nav_base():
    import sys
    sys.path.insert(0, str(ROOT / 'tools'))
    from run_instance_ablation import launch_command, settings
    # Old PSG-Nav manifests omit NAV_BASE; replaying a generated command is unambiguous.
    assert 'NAV_BASE' not in settings('A0')
    cmd = launch_command(settings('A0'), '0,1', 't')
    assert cmd[cmd.index('--nav-base') + 1] == 'psgnav'
    assert settings('A0', nav_base='vlfm') == {**settings('A0'), 'NAV_BASE': 'vlfm'}
    cmd = launch_command(settings('E1', nav_base='vlfm'), '0', 't')
    assert cmd[cmd.index('--nav-base') + 1] == 'vlfm'


@pytest.mark.parametrize('machine', ['local', '5070ti', 'h20', 'l20'])
def test_machine_queue_and_its_launchers_exist(machine):
    queue = ROOT / 'scripts' / f'run_continuous_evaluation_{machine}.sh'
    subprocess.run(['bash', '-n', str(queue)], check=True)
    launchers = re.findall(r'\bbash (scripts/[\w.-]+\.sh)', queue.read_text())
    assert launchers
    for launcher in launchers:
        assert (ROOT / launcher).is_file(), launcher


def test_local_vlfm_servers_bypass_the_proxy():
    from nav_bases.vlfm_agent import bypass_proxy_for_local_servers
    env = {'HTTP_PROXY': 'http://127.0.0.1:9981', 'no_proxy': 'example.org'}
    bypass_proxy_for_local_servers(env)
    assert env['NO_PROXY'] == 'localhost,127.0.0.1,::1'
    assert env['no_proxy'] == 'example.org,localhost,127.0.0.1,::1'
    assert env['HTTP_PROXY'] == 'http://127.0.0.1:9981'  # remote traffic keeps its proxy
    bypass_proxy_for_local_servers(env)
    assert env['no_proxy'] == 'example.org,localhost,127.0.0.1,::1'  # idempotent
