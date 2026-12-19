"""Publish a verified posthoc measurement without rewriting search outcomes."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import re
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from cannbench_adapter.source_archive import archive_files, tree_digest
from cannbench_adapter.node_query import formal_result
from cannbench_adapter.feedback_summary import compact_cases
from control_plane.memory.skillbook import ExperiencePublisher, SkillbookConfig
from control_plane.persistence.lifecycle import exclusive_run_lock, owner_alive


def _read(path):
    return json.loads(Path(path).read_text())


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare_record(run, node_id, posthoc_result, hardware):
    run, posthoc_result = Path(run).resolve(strict=True), Path(posthoc_result).resolve(strict=True)
    bundle = _read(posthoc_result)
    origin = _read(posthoc_result.parent / 'manifest.json')
    if (bundle.get('kind') != 'posthoc_formal_evaluation'
            or origin.get('kind') != 'posthoc_formal_evaluation'
            or Path(origin['origin_run']).resolve() != run or origin.get('node_id') != node_id):
        raise ValueError('posthoc provenance does not identify the requested run/node')
    node = next(n for n in _read(run / 'checkpoints/latest.json')['nodes'] if n['node_id'] == node_id)
    digest = node['source_sha256']
    source = archive_files((run / 'sources' / digest).read_bytes(), digest)
    raw = bundle['adapter_result']
    def evidence(path):
        path = Path(path).resolve(strict=True)
        if not path.is_relative_to(posthoc_result.parent):
            raise ValueError('measurement evidence must stay inside its posthoc directory')
        return path
    manifest_path = evidence(raw['evaluation_manifest'])
    manifest = _read(manifest_path)
    final_path = evidence(raw['reports']['final'])
    final = _read(final_path)
    measured_npu = str((final.get('setup_info') or {}).get('environment', {}).get('npu', ''))
    if re.sub(r'[^a-z0-9]', '', hardware.lower()) not in re.sub(r'[^a-z0-9]', '', measured_npu.lower()):
        raise ValueError('posthoc measured hardware identity mismatch')
    old = _read(run / 'evaluations/reports' / digest[:16] / 'adapter_result.json')
    old_manifest = _read(old['evaluation_manifest'])
    journal = run / 'experience_publication.json'
    if not journal.is_file():
        journal = run / 'reme_publication.json'
    original = _read(journal)['published'][node_id]
    if (origin.get('source_archive_sha256') != digest
            or origin.get('source_tree_sha256') != tree_digest(source)
            or manifest.get('source_tree_sha256') != tree_digest(source)
            or manifest.get('task_sha256') != old_manifest.get('task_sha256')
            or raw.get('operator') != old.get('operator')
            or original.get('hardware') != hardware
            or original.get('source_ref') != digest):
        raise ValueError('source/task/operator/hardware identity mismatch')
    wheel = evidence(manifest_path.parent / manifest['wheel'])
    if _sha(wheel) != manifest.get('wheel_sha256'):
        raise ValueError('wheel digest mismatch')
    if not all(raw.get(k) is True for k in ('correctness_passed', 'performance_completed', 'final_passed', 'score_eligible')):
        raise ValueError('posthoc result is not complete eligible formal evidence')
    cases = [c for op in final['operators'] for c in op['cases']]
    total = old['total_cases']
    if (not total or len(cases) != total or len({c['case_id'] for c in cases}) != total
            or final.get('passed_cases') != total or raw.get('passed_cases') != total):
        raise ValueError('incomplete case coverage')
    ratios = []
    for case in cases:
        elapsed, baseline = case.get('elapsed_us'), case.get('baseline_perf_us')
        if (case.get('accuracy', {}).get('passed') is not True or case.get('performance_error_msg')
                or not all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in (elapsed, baseline))):
            raise ValueError('invalid correctness/performance case')
        ratios.append(baseline / elapsed)
    speedup = math.exp(sum(map(math.log, ratios)) / len(ratios))
    elapsed = bundle.get('elapsed_seconds')
    if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError('posthoc cost missing')
    facts = formal_result(raw, 'SUCCESS')
    measurement_id = hashlib.sha256((digest + raw['evaluation_run_id'] + _sha(final_path)).encode()).hexdigest()[:16]
    key = f'{node_id}-posthoc-{measurement_id}'
    record = {**original, 'candidate_id': key, 'status': 'SUCCESS',
              'authority': 'formal_evaluator', 'source_ref': digest,
              'speedup_vs_official': speedup, 'performance_completed': True,
              'performance_status': 'complete', 'coverage': facts['coverage'],
              'correctness_passed_cases': total, 'correctness_total_cases': total,
              'evaluation_run_id': raw['evaluation_run_id'], 'wheel_sha256': manifest['wheel_sha256'],
              'runtime': manifest.get('runtime'), 'cases': compact_cases(facts.get('cases') or []),
              'failure_kind': None, 'observed_cases': [], 'diagnostic_excerpt': '',
              'measurement_kind': 'posthoc', 'original_candidate_id': node_id,
              'extra_elapsed_seconds': elapsed, 'observed_step_ratio': None,
              'regressed_vs_parent': None, 'kope_effect': 'Success' if speedup > 1 else 'Exploration',
              'kope_discounted_reward': speedup,
              'posthoc_evidence': {'result': str(posthoc_result), 'result_sha256': _sha(posthoc_result),
                  'final_report': str(final_path), 'final_report_sha256': _sha(final_path),
                  'source_tree_sha256': tree_digest(source), 'framework_commit': origin.get('framework_commit'),
                  'original_search_status': node['status'], 'original_search_speedup': node.get('speedup')}}
    record.pop('source_excerpt_error', None)
    return key, record


def publish(config, run, node_id, posthoc_result, *, apply=False):
    run = Path(run).resolve(strict=True)
    settings = _read(config)
    with exclusive_run_lock(run):
        claim = run / '.running.json'
        if claim.exists() and owner_alive(_read(claim)) is not False:
            raise ValueError('active or remote run owner')
        key, record = prepare_record(run, node_id, posthoc_result, settings['cannbench']['hardware'])
        if apply:
            publisher = ExperiencePublisher(
                SkillbookConfig.parse(settings['memory']['skillbook']), run,
                record['operator'], record['hardware'],
                source_loader=lambda sha: (run / 'sources' / sha).read_bytes())
            if publisher.run_id != record['run_id']:
                raise ValueError('publication run identity mismatch')
            publisher._publish(key, record)
            if key in publisher.state['errors']:
                raise RuntimeError(publisher.state['errors'][key])
        return {'apply': apply, 'key': key, 'record': record}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--node', required=True)
    parser.add_argument('--posthoc-result', type=Path, required=True)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    print(json.dumps(publish(args.config, args.run_dir, args.node, args.posthoc_result, apply=args.apply),
                     ensure_ascii=False, indent=2))
