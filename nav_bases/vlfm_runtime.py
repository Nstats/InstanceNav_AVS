"""Repository-local VLFM paths. Import/activate only from the VLFM entry points."""
import argparse
import hashlib
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'third_party' / 'vlfm'
UPSTREAM_REVISION = '584ed56008754fde7997d904983607def8328322'
POINTNAV = 'pointnav_weights_state_dict.pth'
BERT = ('bert-base-uncased/config.json', 'bert-base-uncased/vocab.txt', 'bert-base-uncased/pytorch_model.bin')
ASSETS = {
    'navigation': (POINTNAV,),
    'grounding_dino': ('groundingdino_swint_ogc.pth', *BERT),
    'blip2itm': ('blip2_pretrained.pth', 'eva_vit_g.pth', *BERT),
    'sam': ('mobile_sam.pt',),
    'yolov7': ('yolov7-e6e.pt',),
}
# YOLOv7's official checkpoint contains Python classes, not just tensors. Only this
# exact upstream artifact may enter its pickle loader in the isolated YOLO process.
YOLO_SHA256 = 'b370120a414bf32b5d65fc808e5a32c8d9b3c63902d1bc41894fc9d86eccf9cb'


def asset_dir():
    return Path(os.environ.get('VLFM_ASSET_DIR', ROOT / 'data/vlfm')).expanduser().resolve()


def asset_path(name):
    if name == POINTNAV and os.environ.get('VLFM_POINTNAV_WEIGHTS'):
        return Path(os.environ['VLFM_POINTNAV_WEIGHTS']).expanduser().resolve()
    return asset_dir() / name


def check_assets(groups=ASSETS):
    paths = [asset_path(name) for name in dict.fromkeys(n for group in groups for n in ASSETS[group])]
    missing = [str(path) for path in paths if not path.is_file() or path.stat().st_size == 0]
    if missing:
        raise FileNotFoundError('Missing VLFM assets (copy the actual files, not broken symlinks):\n  '
                                + '\n  '.join(missing) + '\nSee docs/VLFM_H20.md.')
    return paths


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def validate_avs_settings(dataset='instancenav'):
    """Check the effective switches, not the preset name. No model or GPU imports."""
    from configs.navigation_config import (
        env_bool, instance_collect_only_enabled, instance_confirmation_enabled, instance_confirmation_mode,
        instance_confirmation_threshold, post_confirmation_contradiction_check_enabled,
        preserve_positive_evidence_on_recovery_enabled, relative_evidence_enabled,
        validate_instance_ablation, verify_before_candidate_enabled)

    summary = validate_instance_ablation()
    radius = float(os.environ.get('VLFM_VERIFICATION_RADIUS_M', '4'))
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError('VLFM_VERIFICATION_RADIUS_M must be a finite positive distance in metres')
    enabled = instance_confirmation_enabled()
    requirements = {'RAG_MODE=0': os.environ.get('RAG_MODE', '0') == '0',
                    'ENABLE_RELATIVE_EVIDENCE=false': not relative_evidence_enabled(),
                    'INSTANCE_COLLECT_ONLY=false': not instance_collect_only_enabled()}
    threshold, admission = instance_confirmation_threshold(), verify_before_candidate_enabled()
    gate_only = env_bool('VLFM_GATE_ONLY', False)
    stop_only = os.environ.get('VLFM_EVIDENCE_RECALL', '').strip().lower() == 'stop'
    recall = stop_only or env_bool('VLFM_EVIDENCE_RECALL', False)
    check = os.environ.get('VLFM_DEFER_DISPUTED', '').strip().lower()
    named_check = check in ('context', 'ground', 'uniform')
    defer = named_check or env_bool('VLFM_DEFER_DISPUTED', False)
    if recall or defer:
        from utils.model_client import supports_multi_image

        requirements['evidence recall and deferral require passive single-positive instance verification'] = (
            enabled and not gate_only and not summary['candidate_approach'] and threshold == 1
            and summary['scope'] == 'instance' and summary['rejection_policy'] == 'none')
        requirements['evidence recall requires a multi-image model client'] = supports_multi_image(
            os.environ.get('PSGNAV_MODEL_BACKEND', 'openai').lower(), os.environ.get('QWEN_MODEL_NAME'))
        summary.update(evidence_recall=recall, defer_disputed=defer)
        if defer:
            iou = float(os.environ.get('VLFM_DEFER_IOU', '0.10'))
            if not 0 < iou <= 1:
                raise ValueError('VLFM_DEFER_IOU must be in (0, 1]')
            summary['defer_iou'] = iou
        if stop_only:
            summary['recall_stop_only'] = True
        if named_check:
            summary[check + '_check'] = True
    if env_bool('VLFM_VIEW_GATED_VOTE', False):
        requirements['VLFM_VIEW_GATED_VOTE requires passive two-vote verification'] = (
            enabled and not summary['candidate_approach'] and threshold == 2)
        summary['view_gated_vote'] = True
    if gate_only:
        requirements['VLFM_GATE_ONLY with one confirmation, no rejection, no approach, instance scope'] = (
            enabled and not summary['candidate_approach'] and summary['scope'] == 'instance'
            and threshold == 1 and summary['rejection_policy'] == 'none')
    if enabled:
        approach = summary['candidate_approach']
        requirements.update({
            'INSTANCE_CONFIRMATION_MODE=positive_match': instance_confirmation_mode() == 'positive_match',
            'ENABLE_POST_CONFIRMATION_CONTRADICTION_CHECK=false': not post_confirmation_contradiction_check_enabled(),
            'PRESERVE_POSITIVE_EVIDENCE_ON_RECOVERY=false': not preserve_positive_evidence_on_recovery_enabled(),
        })
        if approach:
            requirements.update({
                'candidate approach on InstanceNav or single-vote approach on CoIN':
                    dataset == 'instancenav' or (dataset == 'coin' and threshold == 1 and not admission),
                'INSTANCE_REJECTION_POLICY=none with approach': summary['rejection_policy'] == 'none',
                'INSTANCE_VERIFICATION_SCOPE=instance': summary['scope'] == 'instance',
                'INSTANCE_CONFIRMATION_THRESHOLD=1 or 2': threshold in (1, 2),
                'one confirmation for RA': not admission or threshold == 1,
                'INSTANCE_CONFIRMATION_COUNT_UNIT=frame for E5': threshold == 1 or summary['count_unit'] == 'frame',
            })
        else:
            requirements.update({
                'VERIFY_BEFORE_CANDIDATE=false': not admission,
                'INSTANCE_CONFIRMATION_THRESHOLD=1 or 2': threshold in (1, 2),
                'two votes require frame counting, instance scope and optional explicit-no exclusion': threshold == 1 or (
                    summary['count_unit'] == 'frame' and summary['scope'] == 'instance'
                    and (summary['rejection_policy'] == 'none' or (
                        summary['rejection_policy'] == 'no' and not summary.get('view_gated_vote')))),
                'rejection requires episode and instance scope': summary['rejection_policy'] == 'none' or (
                    summary['rejection_scope'] == 'episode' and summary['scope'] == 'instance'),
            })
    problems = [rule for rule, ok in requirements.items() if not ok]
    if problems:
        raise ValueError('NAV_BASE=vlfm requires ' + '; '.join(problems))
    return dict(summary, avs=enabled, threshold=threshold, admission=admission, gate_only=gate_only,
                verification_radius_m=radius)


def activate():
    """Make only bundled packages visible. No conda activation, sibling paths or .pth files."""
    path = str(SOURCE)
    if path not in sys.path:
        sys.path.insert(0, path)
    import vlfm
    if Path(vlfm.__file__).resolve().parent != SOURCE / 'vlfm':
        raise ImportError(f'Expected the bundled VLFM at {SOURCE}, got {vlfm.__file__}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Check VLFM model files; never start a service or navigate.')
    parser.add_argument('command', choices=['check'])
    parser.add_argument('--group', choices=ASSETS, action='append', help='only check one component (repeatable)')
    args = parser.parse_args()
    try:
        for file in check_assets(args.group or ASSETS):
            print(f'OK {file}')
    except FileNotFoundError as error:
        parser.exit(1, str(error) + '\n')
