"""CoW (FBE + OWL-ViT B/32) in the project's Habitat evaluation loop."""
from collections import defaultdict
from datetime import datetime
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from configs.dataset_categories import dataset_to_unified_name
from nav_bases.avs_decision import AVSDecision, Proposal
from nav_bases.cow_runtime import OWLVIT_REVISION, UPSTREAM_REVISION, runtime_path, validate_settings
from utils.instance_verifier import log_instance_verification, verify_candidate_decisions
from utils.log_utils import code_version, log_event
from utils.model_client import diff_api_timing, get_model_client, snapshot_api_timing
from utils.runtime_config import config_summary

# Native CoW detector and depth projection both use a 224 x 224 grid.
GRID = 224
ACTIONS = {'Stop': 0, 'MoveAhead': 1, 'RotateLeft': 2, 'RotateRight': 3}


class CameraGrid:
    def __init__(self, rgb, depth):
        if (rgb.POSITION != depth.POSITION or rgb.ORIENTATION != depth.ORIENTATION
                or depth.NORMALIZE_DEPTH):
            raise ValueError('CoW needs co-located RGB and metric depth cameras.')
        self.aspect = depth.HEIGHT / depth.WIDTH
        self.scale_x = math.tan(math.radians(rgb.HFOV / 2)) / math.tan(math.radians(depth.HFOV / 2))
        self.scale_y = self.scale_x * (rgb.HEIGHT / rgb.WIDTH) / self.aspect

    def depth_pixels(self, rows, cols):
        mid = (GRID - 1) / 2
        depth_rows = ((rows - mid) * self.scale_y + mid).round().long()
        depth_cols = ((cols - mid) * self.scale_x + mid).round().long()
        return depth_rows, depth_cols

    def align_attention(self, attention):
        if self.scale_x == 1 and self.scale_y == 1:
            return attention
        rows, cols = self.depth_pixels(*torch.where(attention > 0))
        valid = (rows >= 0) & (rows < GRID) & (cols >= 0) & (cols < GRID)
        aligned = torch.zeros_like(attention)
        aligned[rows[valid], cols[valid]] = 1
        return aligned


class VerifiedTargets:
    """Keep box identities until CoW has projected and filtered their center points."""

    def __init__(self, policy, camera, verify, context):
        self.policy = policy
        self.camera = camera
        self.context = context
        self.decision = AVSDecision(verify, log=self.log_decision)
        self.native_fill = policy.fbe._fill_occupied
        self.native_reset = policy.fbe.reset
        policy.localize_object = self.tag_boxes
        policy.fbe._fill_occupied = self.fill_occupied
        policy.fbe.reset = self.reset_map

    @staticmethod
    def log_decision(event, **fields):
        log_instance_verification(event.replace('vlfm_', 'cow_', 1), **fields)

    def reset_map(self):
        self.decision.withdraw('target_map_cleared', self.context())
        self.native_reset()

    def tag_boxes(self, observations):
        from src.models.localization.clip_owl import post_process

        self.rgb = observations['rgb']
        height, width = self.rgb.shape[:2]
        detector = self.policy.clip_module
        # Same detector call, class text, threshold and center rounding as ClipOwl.forward.
        text = detector.sentence_lookup[observations['object_goal']]
        inputs = detector.processor(text=[[text]], images=self.policy.transform(self.rgb), return_tensors='pt',
                                    truncation=True).to(detector.device)
        output = detector.model(**inputs)
        result = post_process(output, torch.tensor([[GRID, GRID]]))[0]
        boxes = result['boxes'][result['scores'] >= detector.threshold].tolist()
        self.boxes = defaultdict(list)
        tags = torch.zeros((GRID, GRID))
        for box in boxes:
            x1, y1, x2, y2 = (int(round(x, 2)) for x in box)
            row, col = int((y1 + y2) / 2), int((x1 + x2) / 2)
            if not (0 <= row < GRID and 0 <= col < GRID):
                continue
            r, c = self.camera.depth_pixels(torch.tensor(row), torch.tensor(col))
            r, c = int(r), int(c)
            if not (0 <= r < GRID and 0 <= c < GRID):
                continue
            scaled = np.asarray(box) * [width / GRID, height / GRID, width / GRID, height / GRID]
            scaled = np.clip(scaled, 0, [width - 1, height - 1, width - 1, height - 1])
            tag = r * GRID + c + 1
            self.boxes[tag].append(scaled.tolist())
            tags[r, c] = tag
        return tags

    def fill_occupied(self, voxels, tags, heights, floor_mask):
        # The native mapper already removed holes/ceilings. Floor and existing walls
        # cannot become an ROI either. Only the target confidence channel is gated.
        from src.models.exploration.frontier_based_exploration import VoxelType

        fbe = self.policy.fbe
        confidence = torch.zeros_like(tags)
        proposals, positions = [], []
        for index in torch.where((tags[:, 0] > 0) & ~floor_mask)[0].tolist():
            voxel = tuple(voxels[index].int().tolist())
            if voxel in fbe.voxels and fbe.voxels.nodes[voxel]['voxel_type'] == VoxelType.WALL:
                continue
            tag = int(tags[index, 0])
            r, c = divmod(tag - 1, GRID)
            point = self.camera_points[:, r, c]
            world = fbe.camera_to_agent[:3, :3] @ point + fbe.camera_to_agent[:3, 3]
            # AVS uses the first two axes for horizontal same-instance association.
            cloud = world[[0, 2, 1]].numpy().reshape(1, 3)
            distance = float(point.norm())
            for box in self.boxes[tag]:
                proposals.append(Proposal(box, cloud, distance))
                positions.append(index)
        for selected in self.decision.select(proposals, self.rgb, self.context()):
            confidence[positions[selected]] = 1
        return self.native_fill(voxels, confidence, heights, floor_mask)


class CoWNavAgent:
    nav_base = 'cow'

    def __init__(self, task_config, args):
        from src.models.agent_fbe_owl import AgentFbeOwl
        from src.models.exploration import frontier_based_exploration
        from src.simulation.constants import HABITAT_OBJECT_TYPES, HABITAT_OBJECT_TYPES_CLIP
        from src.simulation.utils import depth_frame_to_camera_space_xyz_thor_grid

        self.args, self.config, self.dataset = args, task_config, args.dataset
        if self.dataset not in ('instancenav', 'coin') or not task_config.ENVIRONMENT.ATOMIC_ACTIONS:
            raise ValueError('CoW supports atomic-action InstanceNav and CoIN evaluation.')
        settings = validate_settings()
        torch.set_num_threads(int(os.environ.get('PSGNAV_TORCH_THREADS', '4')))
        tf32 = os.environ.get('PSGNAV_TF32', '1') == '1'
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = tf32
        rgb, self.depth = task_config.SIMULATOR.RGB_SENSOR, task_config.SIMULATOR.DEPTH_SENSOR
        self.camera = CameraGrid(rgb, self.depth)
        self.category_prompts = dict(zip(HABITAT_OBJECT_TYPES, HABITAT_OBJECT_TYPES_CLIP))
        threshold = json.loads((runtime_path() / 'upstream/hparams/habitat.json').read_text())['owl-b32-openai']
        self.policy = AgentFbeOwl('ViT-B/32', [], [], [], 90, rgb.HEIGHT, rgb.WIDTH,
                                  self.depth.POSITION[1], 0.15, threshold, torch.device('cuda:0'), center_only=True)
        # Keep the native nine-turn scan while projecting with the actual depth intrinsics.
        self.policy.fbe.fov = self.depth.HFOV
        self.mapper_module = frontier_based_exploration
        self.native_project = depth_frame_to_camera_space_xyz_thor_grid
        self.model_client = None
        self.gate = None
        if settings['avs']:
            self.model_client = get_model_client(getattr(args, 'server_port', None))
            self.gate = VerifiedTargets(self.policy, self.camera, self.verify, self.context)
        else:
            detect = self.policy.localize_object
            self.policy.localize_object = lambda obs: self.camera.align_attention(detect(obs))
        self.experiment_name = f'gpu{args.worker_gpu}' if args.work_queue else 'experiment_0'
        if args.split_l >= 0:
            self.experiment_name += f'/[{args.split_l}:{args.split_r}]'
        self.timestamp = args.timestamp or datetime.now().strftime('%m%d_%H%M')
        self.count_episodes = -1
        log_event('Run Header', code_version=code_version(), nav_base='cow', cow_revision=UPSTREAM_REVISION,
                  owlvit_revision=OWLVIT_REVISION, detector_threshold=threshold, avs=settings,
                  verification_distance_m=4.0 if settings['avs'] else None,
                  verification_prompt=os.environ.get('INSTANCE_VERIFICATION_PROMPT'), vlm=os.environ.get('VLM'),
                  max_episode_steps=task_config.ENVIRONMENT.MAX_EPISODE_STEPS, habitat_config=config_summary(task_config))

    def context(self):
        return dict(episode=self.count_episodes, step=self.total_steps, category=self.obj_goal,
                    mode='instance_match', nav_base='cow')

    def verify(self, rgb, boxes, context):
        # FBE can rebuild its map twice from the same observation during recovery.
        key = tuple(map(tuple, boxes))
        if key not in self.frame_answers:
            self.frame_answers[key] = verify_candidate_decisions(
                self.model_client, rgb, boxes, self.obj_goal, self.attributes, log_context=context)
        return self.frame_answers[key]

    def reset(self):
        ep = self.simulator._env.current_episode
        self.dataset_goal_category = ep.object_category
        self.obj_goal = dataset_to_unified_name(ep.object_category, self.dataset)
        self.attributes = getattr(ep, 'goal_attributes', None)
        if self.gate and not self.attributes:
            raise ValueError('CoW instance verification needs the episode goal description.')
        category = ep.object_category
        name = self.category_prompts.get(category, category.replace('_', ' '))
        self.policy.clip_module.sentence_lookup[category] = f'a photo of a {name}.'
        self.count_episodes += 1
        self.total_steps = self.found_goal_times = 0
        self.found_goal = False
        self.full_pose = None
        if self.gate:
            self.gate.decision.reset()
        self.policy.reset()
        self.policy.action_queue = []
        self.policy.rotation_counter = 0
        self.api_baseline = snapshot_api_timing()
        print(f'[Episode {self.count_episodes}] nav_base=cow dataset={self.dataset} '
              f'scene={Path(ep.scene_id).name} goal={self.obj_goal} cow_target={name!r}', flush=True)

    def project(self, depth_frame, mask, fov):
        points = self.native_project(depth_frame, mask, fov)
        points[1] *= self.camera.aspect
        if self.gate:
            self.gate.camera_points = points
        return points

    @torch.no_grad()
    def act(self, observations):
        raw = observations['depth']
        valid = (raw > self.depth.MIN_DEPTH) & (raw < self.depth.MAX_DEPTH)
        inputs = dict(rgb=observations['rgb'], depth=np.where(valid, raw, 0).astype(np.float32, copy=False),
                      object_goal=self.dataset_goal_category)
        self.total_steps += 1
        self.frame_answers = {}
        # Upstream's projector assumes a square camera. Scope the calibrated projector
        # to this CoW action so agents using a different camera cannot inherit it.
        previous = self.mapper_module.depth_frame_to_camera_space_xyz_thor_grid
        self.mapper_module.depth_frame_to_camera_space_xyz_thor_grid = self.project
        try:
            action = self.policy.act(inputs)
        finally:
            self.mapper_module.depth_frame_to_camera_space_xyz_thor_grid = previous
        self.found_goal = self.policy.fbe.poll_roi_exists()
        self.found_goal_times += int(self.found_goal)
        if self.gate and not self.found_goal:
            self.gate.decision.withdraw('target_map_cleared', self.context())
        # Odometry sensors are used here only for the shared benchmark's trajectory log.
        x, y = observations['gps']
        heading = float(np.asarray(observations['compass']).reshape(-1)[0])
        self.full_pose = np.array([x, y, np.rad2deg(heading)])
        return {'action': ACTIONS[action]}

    def update_metrics(self, metrics):
        self.metrics = metrics

    def api_timing_delta(self):
        return diff_api_timing(self.api_baseline, snapshot_api_timing())
