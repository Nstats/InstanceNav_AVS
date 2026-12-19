"""AVS instance decision for a base that keeps a target-object map (VLFM).

The base proposes detections of the goal category; AVS decides which may enter the
target map, i.e. which may become the navigation goal and end the episode with STOP:

* A detection is verified only within ``distance_threshold`` metres (4 m, as PSG-Nav).
  All eligible boxes of one frame go to the VLM in one request (numbered red boxes on
  the whole RGB frame, full description), through utils.instance_verifier.
* One yes commits: the yes boxes enter the target map and verification stops.
* no / unknown leave no trace: nothing is stored, the box is verified again when it is
  seen again within the distance. Farther boxes are ignored (A0: an unconfirmed
  candidate never becomes the goal).
* After the commit, detections of the same instance (within ``same_instance_m`` of the
  committed points) still refine the target map, as the base does for its target.
  Other detections are ignored. If the base later removes every committed point (VLFM
  clears ephemeral far detections), the commit is withdrawn and verification resumes.

This module has no VLFM or habitat imports, so it is unit-tested on its own.
"""
from dataclasses import dataclass
import math
from typing import Callable, List, Optional, Sequence

import numpy as np


@dataclass
class Proposal:
    box: Sequence[float]          # pixel xyxy on the RGB frame
    cloud: Optional[np.ndarray]   # global points (N, >=3) or None if unusable
    distance: Optional[float]     # metres from the camera to the closest point


class AVSDecision:
    def __init__(self, verify: Callable, distance_threshold: float = 4.0, same_instance_m: float = 0.8,
                 log: Optional[Callable] = None, *, gate_only: bool = False):
        self._verify = verify
        self.gate_only = gate_only
        self.distance_threshold = float(distance_threshold)
        self.same_instance_m = float(same_instance_m)
        self._log = log or (lambda *args, **kwargs: None)
        self.reset()

    def reset(self):
        self.committed: List[np.ndarray] = []
        self.commit_count = 0
        self.verification_calls = 0

    @property
    def is_committed(self):
        return bool(self.committed)

    def withdraw(self, reason, context=None):
        if self.committed:
            self._log('vlfm_commit_withdrawn', context=context, reason=reason)
        self.committed = []

    def _committed_distance(self, cloud):
        tree = _cloud_tree(np.concatenate([c[:, :2] for c in self.committed], axis=0))
        return _cloud_distance(tree, cloud, self.same_instance_m)

    def _same_instance(self, cloud):
        return bool(np.isfinite(self._committed_distance(cloud)))

    def _answers(self, proposals, indices, rgb, context):
        self.verification_calls += 1
        return self._verify(rgb, [list(map(float, proposals[i].box)) for i in indices],
                            {**(context or {}), 'stage': 'goal_confirmation', 'box_indices': indices})

    def _confirm(self, proposals, indices, rgb, context):
        answers = self._answers(proposals, indices, rgb, context)
        return [i for i, answer in zip(indices, answers) if answer == 'yes']

    def select(self, proposals: Sequence[Proposal], rgb, context=None) -> List[int]:
        """Indices of the proposals that may enter the target map in this frame."""
        usable = [i for i, p in enumerate(proposals) if p.cloud is not None and len(p.cloud)]
        if self.committed:
            same = [i for i in usable if self._same_instance(proposals[i].cloud)]
            self.committed.extend(proposals[i].cloud for i in same)
            return same
        eligible = [i for i in usable if proposals[i].distance < self.distance_threshold]
        if not eligible:
            return []
        accepted = eligible if self.gate_only else self._confirm(proposals, eligible, rgb, context)
        if accepted:
            self.committed = [proposals[i].cloud for i in accepted]
            self.commit_count += 1
            self._log('vlfm_commit', context=context, box_indices=accepted,
                      distances_m=[round(float(proposals[i].distance), 3) for i in accepted])
        return accepted


def _cloud_tree(cloud):
    from scipy.spatial import cKDTree
    return cKDTree(cloud[:, :2])


def _cloud_distance(tree, cloud, radius):
    distances, _ = tree.query(cloud[:, :2], k=1, distance_upper_bound=radius)
    return float(distances.min())


class _ExclusionMemory(AVSDecision):
    """Keep rejected geometry until episode reset, including across map withdrawals."""

    def reset(self):
        super().reset()
        self.rejected = []

    def _excluded(self, cloud):
        return any(np.isfinite(_cloud_distance(tree, cloud, self.same_instance_m)) for tree in self.rejected)

    def _exclude(self, proposal, context, i, answer):
        self.rejected.append(_cloud_tree(proposal.cloud))
        self._log('vlfm_candidate_excluded', context=context, box_index=i, answer=answer)

    def _same_instance(self, cloud):
        if not self.rejected:
            return super()._same_instance(cloud)
        # If two close instances got different verdicts in the same frame,
        # refine the accepted one only when its recorded geometry is closer.
        accepted = self._committed_distance(cloud)
        return np.isfinite(accepted) and all(
            accepted < _cloud_distance(tree, cloud, self.same_instance_m) for tree in self.rejected)


class RejectionDecision(_ExclusionMemory):
    def __init__(self, verify, *, rejection_policy, **kwargs):
        if rejection_policy not in ('no', 'non_yes'):
            raise ValueError('Expected no or non_yes rejection policy')
        self.rejection_policy = rejection_policy
        super().__init__(verify, **kwargs)

    def _confirm(self, proposals, indices, rgb, context):
        kept = [i for i in indices if not self._excluded(proposals[i].cloud)]
        if not kept:
            return []
        answers = self._answers(proposals, kept, rgb, context)
        positives = []
        for i, answer in zip(kept, answers):
            if answer == 'yes':
                positives.append(i)
            elif answer == 'no' or self.rejection_policy == 'non_yes':
                self._exclude(proposals[i], context, i, answer)
        # Each current box gets its own verdict. A newly rejected neighbour
        # affects future observations, not a different yes box in this batch.
        return positives


class TwoVoteDecision(_ExclusionMemory):
    """A first yes is evidence only. A later step must verify the same geometry."""

    def __init__(self, *args, view_pose=None, exclude_no=False, **kwargs):
        self.exclude_no = exclude_no
        # Only the view-gated ablation supplies a current (x, y, yaw_deg) callback.
        self.view_pose = view_pose
        super().__init__(*args, **kwargs)

    def reset(self):
        super().reset()
        self.first_votes = []

    def withdraw(self, reason, context=None):
        super().withdraw(reason, context)
        self.first_votes.clear()

    def _match_first_votes(self, proposals, indices):
        # Associate all visible eligible boxes before reading answers: a nearby
        # positive must not take the first vote of a better-matching negative.
        pairs = []
        for track, vote in enumerate(self.first_votes):
            if vote is None:  # Keep track IDs stable when a later no invalidates a vote.
                continue
            _, tree, _ = vote
            for i in indices:
                distance = _cloud_distance(tree, proposals[i].cloud, self.same_instance_m)
                if np.isfinite(distance):
                    pairs.append((distance, i, track))
        matched, used = {}, set()
        for _, i, track in sorted(pairs):
            if i not in matched and track not in used:
                matched[i] = track
                used.add(track)
        return matched

    def _view_changed(self, track, pose, context, box_index):
        first_step, _, (x, y, heading) = self.first_votes[track]
        distance = math.hypot(pose[0] - x, pose[1] - y)
        turn = abs((pose[2] - heading + 180) % 360 - 180)
        # Allow for float32 GPS/compass roundoff at two forward steps or one turn.
        eligible = context['step'] > first_step and (distance >= 0.5 - 1e-5 or turn >= 30 - 1e-4)
        self._log('vlfm_vote_view', context=context, box_index=box_index, track_id=track,
                  first_yes_step=first_step, displacement_m=distance, heading_change_deg=turn,
                  eligible=eligible)
        return eligible

    def _confirm(self, proposals, indices, rgb, context):
        step = context['step']
        if self.exclude_no:
            indices = [i for i in indices if not self._excluded(proposals[i].cloud)]
            if not indices:
                return []
        # Duplicate detections of one box must share the same first vote.
        boxes = {i: tuple(proposals[i].box) for i in indices}
        representatives = {box: i for i, box in boxes.items()}
        matched = self._match_first_votes(proposals, representatives.values())
        tracks = {boxes[i]: track for i, track in matched.items()}
        pose = None
        if self.view_pose is not None:
            pose = tuple(map(float, self.view_pose()))
            if len(pose) != 3 or not all(map(math.isfinite, pose)):
                raise ValueError('View-gated confirmation requires finite x, y and heading in degrees')
            # Match before filtering. Other candidates must still get their first vote.
            indices = [i for i in indices if boxes[i] not in tracks
                       or self._view_changed(tracks[boxes[i]], pose, context, i)]
            if not indices:
                return []
        answers = self._answers(proposals, indices, rgb, context)
        accepted = []
        vetoed = {boxes[i] for i, answer in zip(indices, answers) if answer == 'no'} if self.exclude_no else set()
        for i, answer in zip(indices, answers):
            track = tracks.get(boxes[i])
            previous_step = None
            if track is not None:
                previous_step = self.first_votes[track][0]
                if answer == 'yes' and step > previous_step and boxes[i] not in vetoed:
                    accepted.append(i)
            elif answer == 'yes':
                track = len(self.first_votes)
                self.first_votes.append((step, _cloud_tree(proposals[i].cloud), pose))
                tracks[boxes[i]] = track
            if self.exclude_no and answer == 'no':
                self._exclude(proposals[i], context, i, answer)
            self._log('vlfm_vote_observation', context=context, box_index=i, answer=answer,
                      track_id=track, first_yes_step=previous_step, confirmed=i in accepted)
        # Suppress only the matched vote, never a separate neighbour in the same batch.
        if vetoed:
            for box in vetoed:
                if box in tracks:
                    self.first_votes[tracks[box]] = None
        return accepted
