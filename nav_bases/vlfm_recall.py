"""One optional text-guided retrieval when VLFM is about to stop exploring.

The gallery sees only existing category scores, RGB-D and estimated camera poses.
It never reads simulator labels, target distances or evaluation outcomes.
"""
from collections import deque
from dataclasses import dataclass
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from nav_bases.avs_decision import AVSDecision, _cloud_distance, _cloud_tree
from utils.instance_verifier import _candidate_image, log_instance_verification
from utils.model_client import ModelOutputTruncatedError


@dataclass
class View:
    step: int
    score: float
    rgb: np.ndarray
    depth: np.ndarray
    transform: np.ndarray
    focal: float


def _json_object(raw):
    result = json.loads(raw)
    if isinstance(result, list) and len(result) == 1:
        result = result[0]
    if not isinstance(result, dict):
        raise ValueError('Expected one JSON object')
    return result


def parse_box(raw, size):
    payload = json.loads(raw)
    if payload == []:
        return None
    # Flash also emits the four requested coordinates without the outer object.
    box = payload if isinstance(payload, list) and len(payload) == 4 else _json_object(raw)['bbox_2d']
    if isinstance(box, list) and len(box) == 1 and isinstance(box[0], list):
        box = box[0]
    if box == []:
        return None
    if (not isinstance(box, list) or len(box) != 4 or
            any(type(x) not in (int, float) or not 0 <= x <= 1000 for x in box)):
        raise ValueError('Invalid normalized coordinates')
    pixels = [round(x * s / 1000) for x, s in zip(box, size * 2)]
    if pixels[0] >= pixels[2] or pixels[1] >= pixels[3]:
        raise ValueError('Empty box')
    return pixels


def _ask(client, prompt, images, parse, context):
    """Keep transport errors distinct from negative answers and record all new requests."""
    if os.environ.get('INSTANCE_VERIFICATION_RECORD_INPUTS', '').lower() in ('1', 'yes', 'true') and os.environ.get('PSGNAV_LOG_FILE'):
        from utils.collection_recorder import save_image
        directory = Path(os.environ['PSGNAV_LOG_FILE']).resolve().with_suffix('.verification')
        context = dict(context, collect_directory=str(directory),
                       recall_images=[save_image(directory, image) for image in images])
    args = {'image': images[0]} if len(images) == 1 else {'images': images}
    for attempt in range(3):
        request = prompt if not attempt else prompt + f'\nAttempt {attempt+1}. Return just one valid JSON object.'
        log_instance_verification('recall_request', context=context, prompt=request, attempt=attempt+1)
        try:
            raw = client.complete(request, **args, response_format={'type': 'json_object'}, max_tokens=256)
            log_instance_verification('recall_answer', context=context, answer=raw, attempt=attempt+1)
            return parse(raw)
        except (ValueError, TypeError, KeyError, ModelOutputTruncatedError) as error:
            log_instance_verification('recall_format_error', context=context, error=str(error), attempt=attempt+1)
    # An unusable optional check supplies no evidence. Keep the original action.
    # Transport errors are propagated by ModelClient and retain the normal evaluation retry semantics.
    log_instance_verification('recall_abstain', context=context, reason='invalid_format')
    return None


def locate(client, image, category, description, context, *, require_evidence=False):
    prompt = (
        f'Locate the particular {category} described by the search query in this photograph. The photograph '
        'may be taken from another side or may show a different place. Ignore caption noise and allow partial '
        'visibility. Examine the candidates and their surroundings. Select the candidate that best matches the '
        'reliable details. If the category is absent or all candidates clearly conflict with the query, return '
        f'an empty list.\nSearch query:\n{description}\n'
        'Output one JSON object with a single key "bbox_2d". Its value must be the bounding box '
        '[x_min, y_min, x_max, y_max] tightly enclosing the selected object, using integer coordinates '
        'normalized to 0-1000, or [] if none. Do not box the surroundings. Output only JSON.')
    if require_evidence:
        prompt += (
            '\nBefore selecting, look for a distinctive visual cue or a specific spatial relation to a '
            'nearby landmark from the query. Check the actual contents of the photograph. A generic '
            'category match by itself is insufficient. If there is no identifying evidence, use [].')

    def parse(raw):
        box = parse_box(raw, image.size)
        # Keep a valid abstention distinct from three failed attempts to parse the output.
        return [] if require_evidence and box is None else box

    return _ask(client, prompt, [image], parse, dict(context, stage='locate'))


class EvidenceRecall:
    """Keep the best category view per local pose neighborhood and read the gallery once."""

    capacity = 6
    reserve = 50

    def __init__(self, itm, client, budget, *, stop_only=False):
        self.itm, self.client, self.budget = itm, client, budget
        self.stop_only = stop_only
        self.reset('', {})

    def reset(self, category, attributes):
        self.category = category
        self.description = '\n'.join(attributes.get(k) or '' for k in
                                     ('intrinsic_attributes', 'extrinsic_attributes')).strip()
        self.views = []
        self.used = False
        self.score = None

    def cosine(self, image, txt):
        # ITMPolicyV2 computes a single cosine per observation before updating the object map.
        self.score = self.itm.cosine(image, txt)
        return self.score

    def observe(self, step, rgb, depth, transform, focal):
        if self.used or self.score is None or not np.isfinite(self.score):
            return
        if len(self.views) == self.capacity and self.score <= self.views[-1].score:
            return
        # Camera +x is forward. Suppress nearly identical views without using object identities.
        nearby = [v for v in self.views
                  if np.linalg.norm(transform[:2, 3] - v.transform[:2, 3]) < 1.0
                  and transform[:2, 0] @ v.transform[:2, 0] > np.cos(np.pi / 4)]
        if any(v.score >= self.score for v in nearby):
            return
        replaced = {v.step for v in nearby}
        self.views = [v for v in self.views if v.step not in replaced]
        self.views.append(View(step, self.score, rgb.copy(), depth.copy(), transform.copy(), focal))
        self.views.sort(key=lambda v: -v.score)
        del self.views[self.capacity:]

    @staticmethod
    def localize(view, mask, min_depth, max_depth):
        """Project the visible surface in its original camera frame, including close observations."""
        from vlfm.utils.geometry_utils import get_point_cloud, transform_points
        depth = view.depth
        valid = (mask > 0) & (depth > 0) & (depth < 1)
        if not valid.any():
            return None
        metric = min_depth + depth * (max_depth - min_depth)
        # Ignore leaks through the mask into the background. Keep a bounded set of surface points.
        valid &= np.abs(metric - np.median(metric[valid])) <= 0.25
        if not valid.any():
            return None
        points = get_point_cloud(metric, valid, view.focal, view.focal)
        world = transform_points(view.transform, points[::max(1, int(np.ceil(len(points) / 5000)))])
        return np.column_stack((world, np.ones(len(world))))

    def retrieve(self, context, stopping):
        if self.used or not self.views:
            return None
        if not stopping and (self.stop_only or self.budget - context['step'] >= self.reserve):
            return None
        self.used = True
        context = dict(context, trigger='explore_stop' if stopping else 'budget',
                       view_steps=[v.step for v in self.views],
                       view_scores=[round(float(v.score), 6) for v in self.views])
        images = [Image.fromarray(v.rgb[..., :3]) for v in self.views]
        choice = 0
        if len(images) > 1:
            prompt = (
                f'Find the specific {self.category} described here:\n{self.description}\n'
                'These are different views visited during one search. Compare the visible objects and '
                'their local surroundings. Select the image showing the most plausible matching instance. '
                'Allow partial views and noisy descriptions. If none shows a plausible candidate, choose -1. '
                f'Return only a JSON object with key "image_index" and an integer from -1 to {len(images)-1}.')

            def parse_choice(raw):
                i = _json_object(raw)['image_index']
                if type(i) is not int or not -1 <= i < len(images):
                    raise ValueError('Invalid image index')
                return i
            choice = _ask(self.client, prompt, images, parse_choice, dict(context, stage='retrieve'))
        if choice is None or choice == -1:
            return None
        v = self.views[choice]
        box = locate(self.client, images[choice], self.category, self.description, dict(context, source_step=v.step))
        return (v, box) if box else None


_AREA_PROMPT = """We are searching for a particular {category}. The photographs show one local area. The text is a search query, not a caption. They may be from the wrong place. Identify what is actually visible before comparing it with the query.
Query:
{text}
Assess whether this area contains the intended instance. If there are several similar objects, consider whether ANY one fits. Judge three questions separately.
appearance: Is the object's specified visual appearance supported or contradicted? For a picture, consider what it depicts.
context: Do the described surrounding objects, room and spatial relations match what is visible around it?
overall: Is there a specific match to the instance in this area when considering all the evidence?
For each use "support" for clear positive evidence specific to the description, "conflict" for clear incompatibility, "unclear" for insufficient or ambiguous evidence. Use "unspecified" only for a cue the query never mentions. Matching only the category does not count as support. An unobserved or occluded detail is not a conflict. Avoid assuming an unseen feature exists. A different camera angle can change left and right.
Output only one JSON object with keys appearance, context, overall, each a single string. Format example: {{"appearance":"unclear","context":"unclear","overall":"unclear"}}. Do not put the object inside a list."""


def _conflict(raw):
    answer = _json_object(raw)['overall']
    if answer not in ('support', 'unclear', 'conflict', 'unspecified'):
        raise ValueError('Invalid area verdict')
    return answer == 'conflict'


def _overlap(a, b):
    def area(box):
        return max(0., box[2]-box[0]) * max(0., box[3]-box[1])
    shared = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    return shared / max(1., area(a)+area(b)-shared)


class DeferredMatch(AVSDecision):
    """A disputed positive is an option for later, never a permanent exclusion."""

    def __init__(self, verify, *, evidence, pose, context_check=False, ground_check=False,
                 uniform_check=False, defer_iou=0.10, **kwargs):
        self.evidence = evidence
        self.pose = pose
        self.context_check = context_check
        self.ground_check = ground_check
        self.uniform_check = uniform_check
        self.defer_iou = defer_iou
        super().__init__(verify, **kwargs)

    def reset(self):
        super().reset()
        self.fallback = None
        self.disputes = []
        self.recent = deque(maxlen=12)

    def select(self, proposals, rgb, context=None):
        result = super().select(proposals, rgb, context)
        if self.context_check and not self.is_committed:
            self.recent.append((context['step'], self.pose(), rgb.copy()))
        return result

    def _context_verdict(self, proposals, yes, rgb, context):
        x, y, heading = self.pose()
        neighbors = {}
        for t, (px, py, h), frame in reversed(self.recent):
            offset = (h-heading+180) % 360-180
            distance = np.hypot(x-px, y-py)
            if distance <= .75 and 25 <= abs(offset) <= 65:
                side = 'left' if offset > 0 else 'right'
                score = abs(abs(offset)-30) / 30 + distance
                if side not in neighbors or neighbors[side][0] > score:
                    neighbors[side] = (score, t, frame)
        ev = self.evidence
        images = [_candidate_image(rgb, [proposals[i].box for i in yes])]
        prompt = (f'The search query is: {ev.description}\n'
                  f'Image 0 shows candidate boxes for a particular {ev.category}. ')
        for side, (_, t, frame) in neighbors.items():
            prompt += f'Image {len(images)} is an earlier view looking to the {side} of image 0. '
            images.append(Image.fromarray(frame[..., :3]))
        prompt += (
            'Only judge the outlined candidates in image 0. The other views can show nearby landmarks, '
            'but their objects are not necessarily the same instance. A detection can be a mistake. '
            'Check that at least one box really contains the right kind of object. '
            'Then check for a distinctive visible feature or a specific surrounding relation in the query. '
            'A generic example of the category alone is insufficient. Do not assume unseen details. '
            'Return one JSON object with key "decision". Use "match" for positive identifying evidence '
            'without a clear contradiction, "conflict" for a wrong category or clear incompatibility of '
            'all candidates, and "unclear" when the available views are insufficient.')

        def parse(raw):
            choice = _json_object(raw)['decision']
            if choice not in ('match', 'conflict', 'unclear'):
                raise ValueError('Invalid context verdict')
            return choice

        return _ask(ev.client, prompt, images, parse, dict(context, stage='context',
                    view_steps=[context['step']] + [v[1] for v in neighbors.values()]))

    def _confirm(self, proposals, indices, rgb, context):
        step = context['step']
        ev = self.evidence
        if ev.budget - step < ev.reserve:
            return super()._confirm(proposals, indices, rgb, context)
        x, y, heading = self.pose()
        # No extra queries for minor variations of an already disputed view.
        def fresh(i):
            for tree, px, py, angle in self.disputes:
                if (np.hypot(x-px, y-py) < 1.0 and abs((heading-angle+180) % 360-180) < 45 and
                        np.isfinite(_cloud_distance(tree, proposals[i].cloud, self.same_instance_m))):
                    return False
            return True

        eligible = [i for i in indices if fresh(i)]
        if not eligible:
            return []
        yes = super()._confirm(proposals, eligible, rgb, context)
        if not yes:
            return []
        verdict = None
        if self.context_check:
            verdict = self._context_verdict(proposals, yes, rgb, context)
            accepted = yes if verdict in (None, 'match') else []
        elif not (self.ground_check or self.uniform_check) and len(ev.description.split()) <= 24:
            image = Image.fromarray(rgb[..., :3])
            prompt = _AREA_PROMPT.format(category=ev.category, text=ev.description)
            conflict = _ask(ev.client, prompt, [image], _conflict, dict(context, stage='area'))
            accepted = [] if conflict else yes
        else:
            image = Image.fromarray(rgb[..., :3])
            box = locate(ev.client, image, ev.category, ev.description, context, require_evidence=self.ground_check)
            accepted = [i for i in yes if box is None or (box and _overlap(proposals[i].box, box) >= self.defer_iou)]
            if self.ground_check and not accepted:
                verdict = 'alternative' if box else 'unlocated'
        if accepted:
            return accepted
        if self.fallback is None and verdict != 'conflict':
            self.fallback = (step, yes, np.concatenate([proposals[i].cloud for i in yes]))
        for i in yes:
            self.disputes.append((_cloud_tree(proposals[i].cloud), x, y, heading))
        self._log('vlfm_defer', context=context, box_indices=yes, verdict=verdict,
                  retained_step=self.fallback[0] if self.fallback else None)
        return []

    def take_fallback(self, step, stopping):
        if self.fallback is None or (not stopping and self.evidence.budget - step >= self.evidence.reserve):
            return None
        result = self.fallback
        self.fallback = None
        return result
