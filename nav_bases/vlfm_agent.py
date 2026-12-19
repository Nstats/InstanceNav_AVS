"""VLFM (Yokoyama et al., ICRA 2024) as an object-navigation base, with optional AVS.

The official VLFM code bundled under third_party/vlfm supplies the policy:
ITMPolicyV2 (BLIP-2 value map + frontier choice), YOLOv7 / GroundingDINO detection,
MobileSAM masks, the object point-cloud map and the PointNav controller. Only the
habitat glue is replaced, because this repository runs the bundled habitat-lab 0.2.1:

* observations come from our environment as numpy arrays. Depth (metres) is mapped to
  VLFM's sensor convention, 0.5-5.0 m normalised to [0, 1], exactly what the official
  HM3D config gives the policy, so the pretrained PointNav weights see their own input;
* the PointNav checkpoint is loaded as a plain state_dict (tools/export_vlfm_pointnav.py);
* the agent exposes the PSG_Nav_Agent interface that habitat.core.benchmark uses.

CoIN (configs/coin_contextnav.yaml) differs from InstanceNav only in the sensors:
RGB 512x512 at 42 degrees, depth 512x512 at 79 degrees (0-5 m), both at 1.31 m. The
obstacle map and PointNav use the full depth view with its own intrinsics; the object
and value maps pair each RGB pixel with depth resampled onto the RGB grid
(utils/coin_geometry.CoinGeometry) and use the RGB intrinsics, so boxes and masks land
on the right depth. Depth below 0.5 m (including CoIN's 0 m holes) reads 0 after
normalisation, exactly as the official 0.5-5 m sensor reports it. The episode's
category text is the detector target (YOLOv7 for COCO classes, else GroundingDINO with
that text as its only class); the full CoIN instruction is used only by AVS.

ENABLE_INSTANCE_CONFIRMATION=false runs VLFM unchanged (category detection decides the
goal). true adds AVS (nav_bases/avs_decision.py): only a detection the VLM confirms
from within 4 m may enter the target map. Only detections VLFM itself would keep as
a target are verified (vlfm_range_ids): VLFM finds the category, AVS decides the instance. A0 explores via VLFM's value map and frontiers;
With candidate approach enabled, a provisional waypoint can guide exploration before commitment.
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch

from nav_bases import vlfm_runtime as runtime
from nav_bases.vlfm_runtime import validate_avs_settings

ROOT = runtime.ROOT
POINTNAV_WEIGHTS = runtime.asset_path(runtime.POINTNAV)
# Official VLFM HM3D sensor range (config/experiments/vlfm_objectnav_hm3d.yaml via
# habitat objectnav_hm3d): the policy and its maps were built for normalised 0.5-5 m.
VLFM_MIN_DEPTH_M = 0.5
VLFM_MAX_DEPTH_M = 5.0
# VLFMConfig defaults as resolved in the official HM3D run (policy section of its config).
VLFM_POLICY_DEFAULTS = dict(
    text_prompt='Seems like there is a target_object ahead.',
    depth_image_shape=(224, 224), pointnav_stop_radius=0.9, use_max_confidence=False,
    object_map_erosion_size=5, obstacle_map_area_threshold=1.5, min_obstacle_height=0.61,
    max_obstacle_height=0.88, hole_area_thresh=100000, use_vqa=False, vqa_prompt='Is this ',
    coco_threshold=0.8, non_coco_threshold=0.4, agent_radius=0.18,
)
# InstanceNav (HM3D) goal names -> VLFM's HM3D_ID_TO_NAME detector classes.
INSTANCENAV_TO_VLFM = {'chair': 'chair', 'bed': 'bed', 'plant': 'potted plant', 'toilet': 'toilet',
                       'tv_monitor': 'tv', 'sofa': 'couch'}


LOCAL_HOSTS = ('localhost', '127.0.0.1', '::1')


def bypass_proxy_for_local_servers(environ=os.environ):
    """Keep requests to the local VLFM model servers off any HTTP(S)/SOCKS proxy.

    VLFM's clients use requests with the process environment. A shell that exports
    HTTP_PROXY/ALL_PROXY without NO_PROXY sends every localhost request to the proxy,
    which never answers, so the agent hangs in VLFM's 10 x 20 s retry loop. Only the
    local hosts are added; remote traffic (the VLM API) keeps the configured proxy.
    """
    for key in ('NO_PROXY', 'no_proxy'):
        entries = [e.strip() for e in environ.get(key, '').split(',') if e.strip()]
        entries += [host for host in LOCAL_HOSTS if host not in entries]
        environ[key] = ','.join(entries)


def import_vlfm():
    """Make the official VLFM package importable next to habitat-lab 0.2.1.

    The bundle contains no Habitat package. The host retains its Habitat-Lab
    0.2.1 and the adapter uses VLFM's non-habitat discrete PointNav path.
    """
    runtime.activate()
    if 'habitat_baselines' not in sys.modules:
        sys.modules['habitat_baselines'] = None
    import habitat
    if not Path(habitat.__file__).resolve().is_relative_to(ROOT / 'habitat-lab'):
        raise RuntimeError(f'habitat must come from this repository, got {habitat.__file__}')
    import vlfm.policy.utils.pointnav_policy as pointnav_policy
    from nav_bases.vlfm_pointnav import load_discrete_pointnav_policy
    # WrappedPointNavResNetPolicy resolves this name at construction (this process only).
    pointnav_policy.load_pointnav_policy = load_discrete_pointnav_policy
    from vlfm.policy.itm_policy import ITMPolicyV2
    return ITMPolicyV2


def check_servers():
    from tools.vlfm_servers import configured_ports, probe
    missing = [f'{name}={port}' for name, port in configured_ports().items() if not probe(name, port)]
    if missing:
        raise RuntimeError('VLFM model servers are not listening (' + ', '.join(missing)
                           + '); start them with scripts/launch_perception_servers.sh')


def vlfm_target_name(dataset, category):
    if dataset == 'instancenav':
        if category not in INSTANCENAV_TO_VLFM:
            raise ValueError(f'No VLFM detector class for InstanceNav category {category!r}')
        return INSTANCENAV_TO_VLFM[category]
    # Open-vocabulary datasets (CoIN): the episode's category text is the detector prompt.
    return category.replace('_', ' ').strip()


def normalise_depth(depth_m):
    """Metric depth -> VLFM's normalised depth (habitat clips to [0.5, 5] then scales)."""
    depth = np.asarray(depth_m, dtype=np.float32)
    depth = depth.reshape(depth.shape[:2])
    depth = np.where(np.isfinite(depth), depth, VLFM_MIN_DEPTH_M)
    depth = np.clip(depth, VLFM_MIN_DEPTH_M, VLFM_MAX_DEPTH_M)
    return (depth - VLFM_MIN_DEPTH_M) / (VLFM_MAX_DEPTH_M - VLFM_MIN_DEPTH_M)


def vlfm_range_ids(offset, forward_depth_m, max_depth):
    """Per-point range ids as ObjectPointCloudMap.update_map assigns them, or None.

    VLFM marks points within 95% of max_depth with id 1 and the rest of a detection
    with one random id; a detection whose mask hugs the left or right image edge
    (too_offset) gets the random id on every point. update_explored deletes every
    non-1 id once its points fall inside the 2.5 m view cone, and the target cloud is
    built from id-1 points whenever any exist. A detection with no id-1 point is
    therefore never a lasting VLFM target, and None tells the caller to skip it
    instead of sending it to the VLM.
    """
    if offset:
        return None
    ids = (np.asarray(forward_depth_m) <= max_depth * 0.95).astype(np.float32)
    if not ids.any():
        return None
    ids[ids == 0] = np.random.rand()
    return ids


class _CandidateApproachExploration:
    """VLFM explores normally unless AVS has an unconfirmed waypoint (B/RA/E5)."""

    def _reset(self):
        super()._reset()
        self._last_approach_xy = None
        self._stationary_approach_steps = 0

    def _explore(self, observations):
        # Called by VLFM only after initialization, and only without a confirmed map goal.
        goal = getattr(self.avs, 'approach_goal', None)
        if goal is None:
            self._last_approach_xy = None
            self._stationary_approach_steps = 0
            return super()._explore(observations)
        robot = self._observations_cache['robot_xy']
        previous = getattr(self, '_last_approach_xy', None)
        self._stationary_approach_steps = (self._stationary_approach_steps + 1 if previous is not None
                                           and np.linalg.norm(robot - previous) < 0.05 else 0)
        self._last_approach_xy = robot.copy()
        context = self.avs_context()
        if np.linalg.norm(robot - goal) <= self._pointnav_stop_radius:
            reason = 'reached'
        elif self._stationary_approach_steps >= 12:
            reason = 'stuck'
        else:
            action = self._pointnav(goal, stop=False)
            if action.item() != self._stop_action.item():
                from utils.instance_verifier import log_instance_verification
                log_instance_verification('vlfm_approach_action', context=context,
                                          goal_xy=goal.tolist(), action=int(action.item()))
                return action
            reason = 'pointnav_stop'
        # A provisional waypoint cannot stop the episode. Discard the provisional
        # controller state (including its unexecuted STOP) before a frontier step.
        self.avs.release_approach(reason, context)
        self._pointnav_policy.reset()
        self._policy_info.pop('rho_theta', None)
        self._last_approach_xy = None
        self._stationary_approach_steps = 0
        return super()._explore(observations)


def build_policy_class():
    """ITMPolicyV2 with VLFM's HabitatMixin behaviour, for numpy observations."""
    ITMPolicyV2 = import_vlfm()
    from nav_bases.vlfm_depth import fill_normalized_depth
    from vlfm.mapping.object_point_cloud_map import too_offset
    from vlfm.utils.geometry_utils import get_fov, transform_points, xyz_yaw_to_tf_matrix

    from nav_bases.avs_decision import Proposal

    class VLFMPolicy(_CandidateApproachExploration, ITMPolicyV2):
        _stop_action = torch.tensor([[0]], dtype=torch.long)
        _turn_left = torch.tensor([[2]], dtype=torch.long)

        def __init__(self, *, camera_height, rgb_fov_deg, depth_fov_deg, rgb_width, depth_width,
                     rgb_pixel_map=None, **kwargs):
            super().__init__(**kwargs)
            self._camera_height = float(camera_height)
            self._min_depth, self._max_depth = VLFM_MIN_DEPTH_M, VLFM_MAX_DEPTH_M
            # Obstacle map and PointNav use the depth camera; the object and value maps
            # pair RGB with depth on the RGB pixel grid (identical for InstanceNav).
            self._camera_fov = np.deg2rad(depth_fov_deg)
            self._fx = self._fy = depth_width / (2 * np.tan(self._camera_fov / 2))
            self._rgb_fov = np.deg2rad(rgb_fov_deg)
            self._rgb_fx = rgb_width / (2 * np.tan(self._rgb_fov / 2))
            self._rgb_pixel_map = rgb_pixel_map  # (rows, cols) into depth, or None
            self.avs = None            # AVSDecision when instance confirmation is on
            self.recall = None
            self.avs_context = dict    # callable -> log context of the current step

        # --- HabitatMixin, unchanged in behaviour -------------------------------------
        def _initialize(self):
            """Turn left 30 degrees 12 times to get a 360 view at the beginning."""
            self._done_initializing = not self._num_steps < 11
            return self._turn_left

        def _infer_depth(self, rgb, min_depth, max_depth):
            raise NotImplementedError('VLFM infers depth only without a depth sensor')

        def _cache_observations(self, observations):
            if len(self._observations_cache) > 0:
                return
            rgb = observations['rgb']
            nav_depth = normalise_depth(observations['depth'])
            x, y = observations['gps']
            camera_yaw = float(np.asarray(observations['compass']).reshape(-1)[0])
            depth = fill_normalized_depth(nav_depth)
            # Habitat GPS makes west negative, so flip y
            camera_position = np.array([x, -y, self._camera_height])
            robot_xy = camera_position[:2]
            tf_camera_to_episodic = xyz_yaw_to_tf_matrix(camera_position, camera_yaw)

            self._obstacle_map.update_map(depth, tf_camera_to_episodic, self._min_depth,
                                          self._max_depth, self._fx, self._fy, self._camera_fov)
            frontiers = self._obstacle_map.frontiers
            self._obstacle_map.update_agent_traj(robot_xy, camera_yaw)

            if self._rgb_pixel_map is None:
                rgb_depth, rgb_fx, rgb_fov = depth, self._fx, self._camera_fov
            else:
                rows, cols = self._rgb_pixel_map
                rgb_depth = np.ascontiguousarray(depth[rows[:, None], cols[None, :]])
                rgb_fx, rgb_fov = self._rgb_fx, self._rgb_fov
            self._observations_cache = {
                'frontier_sensor': frontiers,
                'nav_depth': torch.from_numpy(nav_depth[None, :, :, None]).to('cuda'),
                'robot_xy': robot_xy,
                'robot_heading': camera_yaw,
                'object_map_rgbd': [(rgb, rgb_depth, tf_camera_to_episodic, self._min_depth,
                                     self._max_depth, rgb_fx, rgb_fx)],
                'value_map_rgbd': [(rgb, rgb_depth, tf_camera_to_episodic, self._min_depth,
                                    self._max_depth, rgb_fov)],
            }

        # --- AVS: which detections may enter the target map ----------------------------
        def _update_object_map(self, rgb, depth, tf_camera_to_episodic, min_depth, max_depth, fx, fy):
            if self.avs is None:
                return super()._update_object_map(rgb, depth, tf_camera_to_episodic,
                                                  min_depth, max_depth, fx, fy)
            detections = self._get_object_detections(rgb)
            height, width = rgb.shape[:2]
            self._object_masks = np.zeros((height, width), dtype=np.uint8)
            if np.array_equal(depth, np.ones_like(depth)) and detections.num_detections > 0:
                depth = self._infer_depth(rgb, min_depth, max_depth)
            proposals, masks = [], []
            for idx in range(len(detections.logits)):
                box = detections.boxes[idx] * np.array([width, height, width, height])
                mask = self._mobile_sam.segment_bbox(rgb, box.tolist())
                masks.append(mask)
                proposals.append(self._proposal(box, mask, depth, tf_camera_to_episodic,
                                                min_depth, max_depth, fx, fy))
            for idx in self.avs.select(proposals, rgb, self.avs_context()):
                self._object_masks[masks[idx] > 0] = 1
                cloud = proposals[idx].cloud
                if self._target_object in self._object_map.clouds:
                    cloud = np.concatenate((self._object_map.clouds[self._target_object], cloud), axis=0)
                self._object_map.clouds[self._target_object] = cloud
            cone_fov = get_fov(fx, depth.shape[1])
            self._object_map.update_explored(tf_camera_to_episodic, max_depth, cone_fov)
            if self.avs.is_committed and not self._object_map.has_object(self._target_object):
                self.avs.withdraw('target_map_cleared', self.avs_context())
            if self.recall is not None and self._itm is self.recall and not self.avs.commit_count:
                self.recall.observe(self.avs_context()['step'], rgb, depth, tf_camera_to_episodic, fx)
            return detections

        def _explore(self, observations):
            action = super()._explore(observations)
            if self.recall is None or self.avs.commit_count or self.recall.used:
                return action
            context = self.avs_context()
            stopping = action.item() == self._stop_action.item()
            fallback = (self.avs.take_fallback(context['step'], stopping)
                        if getattr(self.avs, 'fallback', None) is not None else None)
            from utils.instance_verifier import log_instance_verification
            if fallback is not None:
                step, indices, cloud = fallback
                source = dict(source='deferred', source_step=step, box_indices=indices)
            else:
                selected = self.recall.retrieve(context, stopping)
                if selected is None:
                    return action
                view, box = selected
                mask = self._mobile_sam.segment_bbox(view.rgb, box)
                cloud = self.recall.localize(view, mask, self._min_depth, self._max_depth)
                if cloud is None:
                    log_instance_verification('recall_invalid_geometry', context=context, source_step=view.step, box=box)
                    return action
                source = dict(source='recall', source_step=view.step, box=box, box_indices=[])
            # Only the returned action is executed. Discard the frontier controller state.
            self._pointnav_policy.reset()
            self._policy_info.pop('rho_theta', None)
            self._object_map.clouds[self._target_object] = cloud
            self.avs.committed = [cloud]
            self.avs.commit_count += 1
            goal = self._get_target_object_location(self._observations_cache['robot_xy'])
            log_instance_verification('vlfm_commit', context=context, **source, goal_xy=goal[:2].tolist())
            return self._pointnav(goal[:2], stop=True)

        def _proposal(self, box, mask, depth, tf_camera_to_episodic, min_depth, max_depth, fx, fy):
            """ObjectPointCloudMap.update_map up to the point where it stores the cloud."""
            object_map = self._object_map
            local_cloud = object_map._extract_object_cloud(depth, mask, min_depth, max_depth, fx, fy)
            if len(local_cloud) == 0:
                return Proposal(box, None, None)
            within_range = vlfm_range_ids(too_offset(mask), local_cloud[:, 0], max_depth)
            if within_range is None:
                # VLFM keeps no point of this detection as a target (see vlfm_range_ids),
                # so it is never verified: AVS only decides on what VLFM would navigate to.
                return Proposal(box, None, None)
            global_cloud = transform_points(tf_camera_to_episodic, local_cloud)
            global_cloud = np.concatenate((global_cloud, within_range[:, None]), axis=1)
            curr_position = tf_camera_to_episodic[:3, 3]
            closest_point = object_map._get_closest_point(global_cloud, curr_position)
            dist = float(np.linalg.norm(closest_point[:3] - curr_position))
            if dist < 1.0:
                # Object is too close to trust as a valid object (as update_map)
                return Proposal(box, None, dist)
            return Proposal(box, global_cloud, dist)

    return VLFMPolicy
class VLFMNavAgent:
    """PSG_Nav_Agent's evaluation interface around the VLFM policy."""

    nav_base = 'vlfm'

    def __init__(self, task_config, args=None):
        from configs.dataset_categories import dataset_to_unified_name
        from utils.log_utils import code_version, log_event
        from utils.runtime_config import config_summary

        self.config = task_config
        self.args = args
        self.dataset = getattr(args, 'dataset', None) or 'hssd'
        self.dataset_to_unified_name = dataset_to_unified_name
        self.max_episode_steps = int(task_config.ENVIRONMENT.MAX_EPISODE_STEPS)
        if not bool(getattr(task_config.ENVIRONMENT, 'ATOMIC_ACTIONS', False)):
            raise ValueError('The VLFM base counts atomic actions; set ENVIRONMENT.ATOMIC_ACTIONS True')
        self.avs_settings = validate_avs_settings(self.dataset)
        self.distance_threshold = self.avs_settings['verification_radius_m']
        sim = task_config.SIMULATOR
        rgb, depth = sim.RGB_SENSOR, sim.DEPTH_SENSOR
        if bool(getattr(depth, 'NORMALIZE_DEPTH', False)):
            raise ValueError('The VLFM base needs metric depth (DEPTH_SENSOR.NORMALIZE_DEPTH False)')
        rgb_pixel_map = None
        if self.dataset == 'coin':
            from utils.coin_geometry import CoinGeometry
            geometry = CoinGeometry.from_config(task_config)
            rgb_pixel_map = (geometry.aligned_rows, geometry.aligned_cols)
        elif (float(rgb.HFOV), int(rgb.WIDTH), int(rgb.HEIGHT)) != (
                float(depth.HFOV), int(depth.WIDTH), int(depth.HEIGHT)):
            raise ValueError('RGB and depth cameras differ; only CoIN has a resampling path')
        toggles = ['ENABLE_INSTANCE_CONFIRMATION', 'INSTANCE_CONFIRMATION_THRESHOLD',
                   'INSTANCE_CONFIRMATION_MODE', 'INSTANCE_VERIFICATION_PROMPT',
                   'INSTANCE_VERIFICATION_SCOPE', 'INSTANCE_REJECTION_POLICY',
                   'ENABLE_CANDIDATE_APPROACH', 'INSTANCE_VERIFICATION_RECORD_INPUTS',
                   'INSTANCE_ABLATION_ID', 'INSTANCE_ABLATION_MANIFEST', 'NAV_BASE']
        log_event('Run Header', code_version=code_version(), nav_base=self.nav_base,
                  vlfm_root=str(runtime.SOURCE), pointnav_weights=str(POINTNAV_WEIGHTS),
                  avs=self.avs_settings, max_episode_steps=self.max_episode_steps,
                  habitat_config=config_summary(task_config),
                  toggles={name: os.environ[name] for name in toggles if name in os.environ})

        runtime.check_assets(['navigation'])
        bypass_proxy_for_local_servers()
        check_servers()
        policy_cls = build_policy_class()
        # The official policy values on every benchmark: on InstanceNav (0.88 m, 0.18 m
        # agent) they equal the agent's own size; CoIN's 1.41 m / 0.17 m agent keeps
        # VLFM's 0.61-0.88 m obstacle band and 0.18 m radius, as Context-Nav's VLFM does.
        settings = dict(VLFM_POLICY_DEFAULTS)
        self.policy = policy_cls(
            pointnav_policy_path=str(POINTNAV_WEIGHTS), visualize=False, compute_frontiers=True,
            camera_height=float(depth.POSITION[1]), rgb_fov_deg=float(rgb.HFOV),
            depth_fov_deg=float(depth.HFOV), rgb_width=int(rgb.WIDTH), depth_width=int(depth.WIDTH),
            rgb_pixel_map=rgb_pixel_map, **settings)
        self.model_client = None
        if self.avs_settings['avs']:
            from nav_bases.avs_decision import AVSDecision
            from utils.instance_verifier import log_instance_verification
            if not self.avs_settings['gate_only']:
                from utils.model_client import get_model_client
                self.model_client = get_model_client(getattr(args, 'server_port', None))
            if self.avs_settings.get('evidence_recall') or self.avs_settings.get('defer_disputed'):
                from nav_bases.vlfm_recall import EvidenceRecall
                self.policy.recall = EvidenceRecall(self.policy._itm, self.model_client, self.max_episode_steps,
                                                    stop_only=self.avs_settings.get('recall_stop_only', False))
                if self.avs_settings['evidence_recall']:
                    self.policy._itm = self.policy.recall
            if self.avs_settings.get('defer_disputed'):
                from nav_bases.vlfm_recall import DeferredMatch
                self.policy.avs = DeferredMatch(self._verify, evidence=self.policy.recall, pose=self._vote_pose,
                                                defer_iou=self.avs_settings['defer_iou'],
                                                context_check=self.avs_settings.get('context_check', False),
                                                ground_check=self.avs_settings.get('ground_check', False),
                                                uniform_check=self.avs_settings.get('uniform_check', False),
                                                distance_threshold=self.distance_threshold, log=log_instance_verification)
            elif self.avs_settings['candidate_approach']:
                from nav_bases.vlfm_approach import ApproachDecision
                self.policy.avs = ApproachDecision(self._verify, distance_threshold=self.distance_threshold,
                                                   admission=self.avs_settings['admission'],
                                                   threshold=self.avs_settings['threshold'], log=log_instance_verification)
            elif self.avs_settings['threshold'] == 2:
                from nav_bases.avs_decision import TwoVoteDecision
                self.policy.avs = TwoVoteDecision(self._verify, distance_threshold=self.distance_threshold,
                                                  exclude_no=self.avs_settings['rejection_policy'] == 'no',
                                                  view_pose=self._vote_pose if self.avs_settings.get('view_gated_vote') else None,
                                                  log=log_instance_verification)
            elif self.avs_settings['rejection_policy'] != 'none':
                from nav_bases.avs_decision import RejectionDecision
                self.policy.avs = RejectionDecision(self._verify, distance_threshold=self.distance_threshold,
                                                     rejection_policy=self.avs_settings['rejection_policy'],
                                                     log=log_instance_verification)
            else:
                self.policy.avs = AVSDecision(self._verify, distance_threshold=self.distance_threshold,
                                              log=log_instance_verification, gate_only=self.avs_settings['gate_only'])
            self.policy.avs_context = self._log_context
        print(f'[VLFM base] avs={self.avs_settings["avs"]} settings={settings} '
              f'rgb_pixel_map={"coin" if rgb_pixel_map is not None else "identity"}', flush=True)

        self.experiment_name = 'experiment_0'
        worker_gpu = getattr(args, 'worker_gpu', None)
        if getattr(args, 'work_queue', None) and worker_gpu is not None:
            self.experiment_name = f'gpu{int(worker_gpu)}'
        if getattr(args, 'split_l', -1) >= 0:
            self.experiment_name += f'/[{args.split_l}:{args.split_r}]'
        from datetime import datetime
        self.timestamp = getattr(args, 'timestamp', None) or datetime.now().strftime('%m%d_%H%M')

        self.count_episodes = -1
        self.total_steps = 0
        self.found_goal = False
        self.found_goal_times = 0
        self.found_possible_goal = False
        self.distance_to_goal = None
        self.full_pose = None
        self.random_nav_periods = []
        self.metrics = {'distance_to_goal': 0., 'spl': 0., 'softspl': 0.}

    # --- verification -------------------------------------------------------------
    def _vote_pose(self):
        # full_pose is set AFTER policy.act. Use the pose of the actual RGB frame.
        obs = self.policy._observations_cache
        x, y = obs['robot_xy']
        return x, y, np.rad2deg(obs['robot_heading'])

    def _log_context(self):
        return {'episode': self.count_episodes, 'step': self.total_steps,
                'category': self.obj_goal, 'mode': 'instance_match', 'nav_base': self.nav_base}

    def _verify(self, rgb, boxes, context):
        from utils.instance_verifier import verify_candidate_decisions
        return verify_candidate_decisions(self.model_client, rgb, boxes, self.obj_goal,
                                          self.goal_attributes, log_context=context)

    # --- benchmark interface --------------------------------------------------------
    def reset(self):
        from utils.model_client import snapshot_api_timing
        episode = self.simulator._env.current_episode
        self.dataset_goal_category = episode.object_category
        self.goal_attributes = getattr(episode, 'goal_attributes', None)
        self.obj_goal = self.dataset_to_unified_name(episode.object_category, self.dataset)
        self.vlfm_target = vlfm_target_name(self.dataset, episode.object_category)
        if self.avs_settings['avs'] and not self.goal_attributes:
            raise ValueError('AVS needs the episode goal description (goal_attributes)')
        self.count_episodes += 1
        self.total_steps = 0
        self.found_goal = False
        self.found_goal_times = 0
        self.found_possible_goal = False
        self.distance_to_goal = None
        self.random_nav_periods = []
        self.metrics = {'distance_to_goal': 0., 'spl': 0., 'softspl': 0.}
        if self.policy.avs is not None:
            self.policy.avs.reset()
        if self.avs_settings.get('evidence_recall') or self.avs_settings.get('defer_disputed'):
            self.policy.recall.reset(self.obj_goal, self.goal_attributes)
        # Open-vocabulary targets go to GroundingDINO with the target as the only class.
        self.policy._non_coco_caption = self.vlfm_target + ' .'
        scene = Path(episode.scene_id).name.replace('.basis.glb', '').replace('.glb', '')
        print(f'[Episode {self.count_episodes}] nav_base=vlfm dataset={self.dataset} scene={scene} '
              f'goal={self.obj_goal} vlfm_target={self.vlfm_target!r}', flush=True)
        self._api_timing_baseline = snapshot_api_timing()

    def act(self, observations):
        if self.total_steps >= self.max_episode_steps:
            return {'action': 0}
        masks = torch.tensor([[self.total_steps > 0]], dtype=torch.bool, device='cuda')
        self.total_steps += 1
        obs = {'rgb': observations['rgb'], 'depth': observations['depth'],
               'gps': np.asarray(observations['gps'], dtype=np.float32),
               'compass': observations['compass'], 'objectgoal': self.vlfm_target}
        try:
            action, _ = self.policy.act(obs, None, None, masks, deterministic=True)
        except StopIteration:
            action = self.policy._stop_action
        action = int(torch.as_tensor(action).reshape(-1)[0].item())
        info = self.policy._policy_info
        self.found_goal = bool(info.get('target_detected', False))
        if self.found_goal:
            self.found_goal_times += 1
        rho_theta = info.get('rho_theta')
        self.distance_to_goal = (float(rho_theta[0]) if self.found_goal and rho_theta is not None
                                 else None)
        x, y = obs['gps']
        heading = float(np.asarray(obs['compass']).reshape(-1)[0])
        self.full_pose = np.array([x, y, np.rad2deg(heading)])
        return {'action': action}

    def update_metrics(self, metrics):
        self.metrics['distance_to_goal'] = metrics['distance_to_goal']
        self.metrics['spl'] = metrics['spl']
        self.metrics['softspl'] = metrics['softspl']
        if 'success' in metrics:
            self.metrics['success'] = metrics['success']

    def api_timing_delta(self):
        from utils.model_client import diff_api_timing, snapshot_api_timing
        current = snapshot_api_timing()
        baseline = getattr(self, '_api_timing_baseline', None)
        return diff_api_timing(current if baseline is None else baseline, current)
