"""CoW-only entry point and preflight for the pinned, locally installed runtime."""
import os
import sys
from pathlib import Path

UPSTREAM_REVISION = '9f218e939de186cac9d7c28964a3e4ac56599216'
OWLVIT_REVISION = 'cbc355fb364588351c5d51c7f74465e8e7ec6f72'


def runtime_path():
    root = Path(os.environ.get('ASYMNAV_COW_RUNTIME', Path(sys.prefix) / 'share/asymnav-cow'))
    revision = root / 'upstream-revision'
    model = root / 'hub/models--google--owlvit-base-patch32'
    if not revision.is_file() or revision.read_text().strip() != UPSTREAM_REVISION:
        raise ValueError(f'Missing pinned CoW {UPSTREAM_REVISION} in {root}. Use the AsymNav environment.')
    if not (model / 'refs/main').is_file() or (model / 'refs/main').read_text().strip() != OWLVIT_REVISION:
        raise ValueError(f'Missing pinned OWL-ViT {OWLVIT_REVISION} in {model}.')
    for name in ('config.json', 'pytorch_model.bin', 'preprocessor_config.json', 'vocab.json', 'merges.txt'):
        if not (model / 'snapshots' / OWLVIT_REVISION / name).is_file():
            raise ValueError(f'Missing OWL-ViT file {name} in {model}.')
    if not (root / 'upstream/src/models/agent_fbe_owl.py').is_file():
        raise ValueError(f'Missing CoW sources in {root}.')
    return root


def validate_settings():
    from configs import navigation_config as cfg

    settings = cfg.validate_instance_ablation()
    enabled = cfg.instance_confirmation_enabled()
    if (os.environ.get('RAG_MODE', '0') != '0' or cfg.relative_evidence_enabled()
            or cfg.instance_collect_only_enabled() or cfg.env_bool('VLFM_GATE_ONLY', False)
            or cfg.env_bool('GOAL_REFRESH_AFTER_LOCK', False)
            or float(os.environ.get('DEPTH_VALID_FRACTION_GATE', '0')) != 0):
        raise ValueError('CoW supports original navigation and passive instance verification only.')
    if enabled and (settings['candidate_approach'] or settings['scope'] != 'instance'
                    or settings['rejection_policy'] != 'none' or cfg.instance_confirmation_threshold() != 1
                    or cfg.verify_before_candidate_enabled() or cfg.instance_confirmation_mode() != 'positive_match'
                    or cfg.post_confirmation_contradiction_check_enabled()
                    or cfg.preserve_positive_evidence_on_recovery_enabled()):
        raise ValueError('CoW verification requires passive approach, instance scope, one yes, '
                         'positive_match, no exclusion, admission or post-confirmation checks.')
    return dict(settings, avs=enabled, threshold=1)


def environmental_problems(check_api=False):
    from utils.model_client import ModelRequestError, get_model_client

    try:
        runtime_path()
        if validate_settings()['avs']:
            client = get_model_client()
            print(f'CoW instance verifier: {client.backend} / {client.model}')
            if check_api:
                from PIL import Image
                answer = client.complete('What solid color is this image? Return one English word.',
                                         Image.new('RGB', (32, 32), 'red'))
                if answer.lower().strip(' .') != 'red':
                    return ['Unexpected API vision probe answer']
    except (ValueError, ModelRequestError) as exc:
        return [str(exc)]
    return []


def main():
    root = runtime_path()
    # Set the detector cache before PSG_Nav imports Transformers, only in this worker.
    os.environ.update(NAV_BASE='cow', TRANSFORMERS_CACHE=str(root / 'hub'),
                      TRANSFORMERS_OFFLINE='1', HF_HUB_OFFLINE='1')
    sys.path.insert(0, str(root / 'upstream'))
    import PSG_Nav
    from nav_bases.cow_agent import CoWNavAgent
    PSG_Nav.PSG_Nav_Agent = CoWNavAgent
    PSG_Nav.main()


if __name__ == '__main__':
    main()
