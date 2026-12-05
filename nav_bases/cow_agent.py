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
CONFIRMED_STOP_M = 0.9
BLOCKED_MOVE_M = 0.05
BLOCKED_EXPLORE_ATTEMPTS = 3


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
        self.native_explore = policy.explore
        self.native_fill = policy.fbe._fill_occupied
        self.native_reset = policy.fbe.reset
        self.after_non_yes = False
        self.reset_frontiers()
        self.reset_approach()
        policy.localize_object = self.tag_boxes
        policy.fbe._fill_occupied = self.fill_occupied
        policy.fbe.reset = self.reset_map

    @staticmethod
    def log_decision(event, **fields):
        log_instance_verification(event.replace('vlfm_', 'cow_', 1), **fields)

    def reset_map(self):
        self.decision.withdraw('target_map_cleared', self.context())
        # Frontier coordinates belong to the old map. The last answer still
        # belongs to this episode, even if native exploration has to rescan.
        self.reset_frontiers()
        self.reset_approach()
        self.native_reset()

    def reset_frontiers(self):
        self.frontier = None
        self.explore_departure = None
        self.blocked_forwards = 0
        self.stall_position = None
        self.skipped_frontiers = set()

    def plan_alternate(self):
        fbe = self.policy.fbe
        for point in tuple(fbe.exploration_targets):
            if point in self.skipped_frontiers or point in fbe.visited_frontiers:
                continue
            # Ask the native A* and local planner for an actual movement plan.
            # If one point is disconnected or has no executable step, try the next.
            fbe.exploration_targets = [point]
            actions = fbe.actions_toward_next_frontier()
            if actions:
                self.policy.action_queue.extend(actions)
                self.frontier = point
                return
        self.frontier = None
        fbe.exploration_targets = []  # Native explore will rescan.

    def explore(self, observations, attention):
        from src.models.exploration.frontier_based_exploration import VoxelType

        policy, fbe = self.policy, self.policy.fbe
        gps = np.asarray(observations['gps'])
        if self.explore_departure is not None:
            moved = np.linalg.norm(gps - self.explore_departure)
            self.blocked_forwards = self.blocked_forwards + 1 if moved < BLOCKED_MOVE_M else 0
            self.explore_departure = None
        if self.stall_position is not None and np.linalg.norm(gps - self.stall_position) >= 2 * fbe.forward_dist:
            self.stall_position = None
            self.skipped_frontiers.clear()

        stalled_frontier = None
        if self.after_non_yes and self.blocked_forwards >= BLOCKED_EXPLORE_ATTEMPTS and self.frontier is not None:
            stalled_frontier = self.frontier
            self.skipped_frontiers.add(stalled_frontier)
            self.skipped_frontiers.update(fbe._get_neighbors_twentyfour(stalled_frontier))
            self.stall_position = gps.copy()
            self.blocked_forwards = 0
            policy.action_queue.clear()

        if not policy.action_queue and self.skipped_frontiers:
            self.plan_alternate()
        native_planning = not policy.action_queue
        action = self.native_explore(observations, attention)
        if native_planning:
            # CoW marks the chosen A* path DBG. The first unvisited frontier on
            # this path in native priority order is the one it actually selected.
            self.frontier = next((p for p in fbe.exploration_targets
                                  if p not in fbe.visited_frontiers and p in fbe.voxels
                                  and fbe.voxels.nodes[p]['voxel_type'] == VoxelType.DBG), None)
        if stalled_frontier is not None:
            self.log_decision('cow_non_yes_exploration_replan', context=self.context(),
                              from_frontier=list(map(int, stalled_frontier)),
                              to_frontier=list(map(int, self.frontier)) if self.frontier is not None else None)
        if self.after_non_yes and action == 'MoveAhead':
            self.explore_departure = gps.copy()
        return action

    def reset_approach(self):
        self.detouring = False
        self.previous_gps = None
        self.departure = None
        self.blocked = defaultdict(int)
        self.visits = defaultdict(int)

    def navigate(self, observations, attention):
        """Called by CoW after updating its map and switching to a verified ROI."""
        fbe = self.policy.fbe
        roi, approach_cell = fbe.roi_targets[0]
        position = fbe.camera_to_agent[[0, 2], 3].numpy()
        target = np.array([roi[0], roi[2]]) * fbe.voxel_size_m
        distance = float(np.linalg.norm(position - target))
        queue = self.policy.action_queue
        if distance < CONFIRMED_STOP_M:
            queue.clear()
            self.log_decision('cow_verified_stop', context=self.context(), distance_m=round(distance, 3))
            return 'Stop'

        gps = np.asarray(observations['gps'])
        cell = tuple(np.rint(position / fbe.voxel_size_m).astype(int))
        step_angle = math.radians(fbe.rotation_deg)
        heading = math.atan2(float(fbe.lookat_direction[0]), float(fbe.lookat_direction[2]))
        directions = round(2 * math.pi / step_angle)
        heading_bin = round(heading / step_angle) % directions
        reason = None
        if self.departure is not None:
            if np.linalg.norm(gps - self.previous_gps) < BLOCKED_MOVE_M:
                self.blocked[self.departure] += 1
                reason = 'forward_blocked'
                queue.clear()
            else:
                self.visits[cell] += 1
        self.departure = None
        self.previous_gps = gps.copy()

        if not queue and not self.detouring and reason is None:
            plan = fbe.action_towards_next_roi()
            # A native short path returns a lone left turn or STOP even without
            # a usable approach point. A real movement plan contains MoveAhead.
            if 'MoveAhead' in plan:
                queue.extend(plan)
            else:
                reason = 'no_approach_step'
        if reason and not self.detouring:
            self.detouring = True
            self.log_decision('cow_verified_replan', context=self.context(), reason=reason,
                              distance_m=round(distance, 3))
        if not queue:
            queue.extend(self.detour_actions(fbe, position, target, approach_cell, cell,
                                             heading, heading_bin, step_angle, directions))
        action = queue.pop(0)
        if action == 'MoveAhead':
            self.departure = (cell, heading_bin)
        return action

    def detour_actions(self, fbe, position, target, approach_cell, cell, heading,
                       heading_bin, step_angle, directions):
        """Choose a different physical departure while retaining the verified goal."""
        import networkx as nx
        from src.models.exploration.frontier_based_exploration import VoxelType

        graph = fbe.voxels
        routes = (nx.single_source_dijkstra_path_length(graph, approach_cell, weight='weight')
                  if approach_cell in graph else {})
        options = []
        for turns in range(-(directions // 2), (directions + 1) // 2):
            angle = heading + turns * step_angle
            endpoint = position + fbe.forward_dist * np.array([math.sin(angle), math.cos(angle)])
            x, z = np.rint(endpoint / fbe.voxel_size_m).astype(int)
            node = (x, fbe.floor_height_vox, z)
            occupied = (node in graph and
                        graph.nodes[node]['voxel_type'] in (VoxelType.OCCUPIED, VoxelType.WALL))
            remaining = (routes[node] * fbe.voxel_size_m if node in routes
                         else np.linalg.norm(endpoint - target))
            key = (cell, (heading_bin + turns) % directions)
            cost = remaining + self.visits.get((x, z), 0) * fbe.forward_dist
            options.append(((self.blocked.get(key, 0), occupied, node not in routes,
                             cost, abs(turns)), turns))
        turns = min(options)[1]
        return ['RotateLeft' if turns > 0 else 'RotateRight'] * abs(turns) + ['MoveAhead']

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
        previous_calls = self.decision.verification_calls
        accepted = self.decision.select(proposals, self.rgb, self.context())
        if self.decision.verification_calls != previous_calls:
            # Only an actual answered request arms recovery. With multiple boxes
            # any yes wins; merely seeing no eligible proposal is not feedback.
            self.after_non_yes = not accepted
            if accepted:
                self.reset_frontiers()
        for selected in accepted:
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
            self.policy.exploit = self.gate.navigate
            self.policy.explore = self.gate.explore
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
                  max_episode_steps=task_config.ENVIRONMENT.MAX_EPISODE_STEPS, habitat_config=config_summary(task_config),
                  **({'verified_stop_m': CONFIRMED_STOP_M,
                      'non_yes_blocked_attempts': BLOCKED_EXPLORE_ATTEMPTS,
                      'blocked_move_m': BLOCKED_MOVE_M} if self.gate else {}))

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
            self.gate.after_non_yes = False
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
        if self.gate:
            inputs['gps'] = observations['gps']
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
        x, y = observations['gps']
        heading = float(np.asarray(observations['compass']).reshape(-1)[0])
        self.full_pose = np.array([x, y, np.rad2deg(heading)])
        return {'action': ACTIONS[action]}

    def update_metrics(self, metrics):
        self.metrics = metrics

    def api_timing_delta(self):
        return diff_api_timing(self.api_baseline, snapshot_api_timing())
