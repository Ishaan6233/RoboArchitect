"""Freeze and chain matched methods on Pro, then on a declared Plus sample."""
from __future__ import annotations

import csv
import fcntl
import hashlib
import json
import math
import os
import re
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from uuid import uuid4

from roboarchitect.evaluation import EvaluationResult, Evaluator, _check_episode_folder, write_json
from roboarchitect.inputs import CODE_ROOT, Experiment, load_paths, load_setups
from roboarchitect.model_servers import ModelServers, capabilities_for_source
from roboarchitect.protocol import StrictSchemaError
from roboarchitect.records import EpisodeKey, load_json
from benchmarks.metrics import compute_metric
from policies.fastwam import COMPONENT_FILES


SUITES = ("spatial", "object", "goal", "10")
PERTURBATIONS = {"object": "Object", "lan": "Semantic", "swap": "Position", "task": "Task"}
TASKS = json.loads((CODE_ROOT / "benchmarks/libero_pro_tasks.json").read_text())["tasks"]


def load_protocol(path: Path) -> dict:
    value = load_json(path)
    fields = {"suites", "perturbations", "initial_states", "environment_seed", "policy_seed"}
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError(f"protocol must contain exactly {sorted(fields)}")
    suites = value["suites"]
    if (not isinstance(suites, dict) or not suites or set(suites) - set(SUITES)
            or any(type(h) is not int or h < 1 for h in suites.values())):
        raise ValueError("protocol.suites must map supported suite names to positive step budgets")
    for field, allowed in (("perturbations", set(PERTURBATIONS)), ("initial_states", set(range(50)))):
        items = value[field]
        expected_type = str if field == "perturbations" else int
        if (not isinstance(items, list) or not items or any(type(i) is not expected_type for i in items)
                or len(set(items)) != len(items) or set(items) - allowed):
            raise ValueError(f"protocol.{field} must contain distinct supported values")
    for field in ("environment_seed", "policy_seed"):
        if type(value[field]) is not int or value[field] < 0:
            raise ValueError(f"protocol.{field} must be a nonnegative integer")
    return value


def cell_inputs(template: dict, suite: str, perturbation: str, protocol: dict) -> tuple[dict, dict]:
    cell = f"libero_pro_{suite}_{perturbation}"
    setup = deepcopy(template)
    entry = next(iter(setup["suites"].values()))
    entry["environment"]["suite"] = cell
    setup["suites"] = {cell: entry}
    setup["metric"] = "equal_cell_task_macro_success"
    episodes = [
        {"task_id": f"{cell}::{task}", "scenario_id": f"init_state_{state:02d}",
         "environment_seed": protocol["environment_seed"], "policy_seed": protocol["policy_seed"],
         "horizon": protocol["suites"][suite]}
        for task in TASKS[suite] for state in protocol["initial_states"]
    ]
    # The split schema requires training metadata; only held_out is ever executed.
    return setup, {"training": [dict(episodes[0], environment_seed=protocol["environment_seed"] + 1)], "held_out": episodes}


def keep_input(path: Path, value: dict) -> None:
    if path.exists():
        if load_json(path) != value:
            raise ValueError(f"{path} differs from this protocol; choose another --out")
    else:
        write_json(path, value)


def validate_result(result: EvaluationResult, experiment: Experiment) -> None:
    expected = set(experiment.split["held_out"].episodes)
    keys = [outcome.key for outcome in result.outcomes]
    if result.episodes != "held_out" or len(keys) != len(expected) or len(set(keys)) != len(expected) or set(keys) != expected:
        raise ValueError(f"Native result must contain exactly the {len(expected)} declared episodes for this block")
    if result.errored_episodes:
        raise ValueError(f"{result.errored_episodes} episodes stopped with errors; rerun to retry them")
    score = compute_metric(experiment.metric, result.outcomes)
    if result.score.metric != score.metric or abs(result.score.value - score.value) > 1e-12:
        raise ValueError("Cached score differs from its episode outcomes")


def local(value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (CODE_ROOT / path).resolve()


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plus_selection(path: Path) -> list[dict]:
    cases = load_json(path)
    if not isinstance(cases, list) or not cases:
        raise ValueError("Plus manifest must be a nonempty list")
    identities, strata = set(), defaultdict(list)
    for case in cases:
        if not isinstance(case, dict) or any(not isinstance(case.get(k), str) or not case[k].strip()
                                            for k in ('suite', 'base_task', 'variant_name', 'category')):
            raise ValueError('Plus cases need suite, base_task, variant_name, and category strings')
        if case['suite'] not in {'libero_spatial', 'libero_object', 'libero_goal', 'libero_10'}:
            raise ValueError('Unsupported Plus suite')
        identity = case['suite'], case['variant_name']
        if identity in identities:
            raise ValueError('Duplicate Plus variant')
        identities.add(identity)
        suffix = case['variant_name'].removeprefix(case['base_task'] + '_')
        if suffix == case['variant_name'] or not re.fullmatch('[a-z]+[a-z0-9_]*', suffix):
            raise ValueError('Plus variant must extend its base task with a valid scenario')
        for field in ('horizon', 'environment_seed', 'policy_seed', 'initial_state_index',
                      'population_in_stratum', 'sample_in_stratum'):
            if type(case[field]) is not int or case[field] < (1 if field in {'horizon', 'population_in_stratum', 'sample_in_stratum'} else 0):
                raise ValueError('Invalid Plus integer field: ' + field)
        if case['initial_state_index'] != 0:
            raise ValueError('Native Plus episodes use saved initial state 0')
        weight = case['population_weight']
        expected = case['population_in_stratum'] / case['sample_in_stratum']
        if (type(weight) not in (int, float) or not math.isfinite(weight)
                or expected < 1 or not math.isclose(weight, expected, rel_tol=1e-12)):
            raise ValueError('Invalid Plus population weight')
        strata[case['suite'], case['base_task'], case['category']].append(case)
    for group in strata.values():
        if any(c['sample_in_stratum'] != len(group) or c['population_in_stratum'] != group[0]['population_in_stratum'] for c in group):
            raise ValueError('Plus stratum sample count or population is inconsistent')
    return cases


def prepare(config_file: Path, out: Path, paths_file: Path) -> dict:
    config = load_json(config_file)
    if (not isinstance(config, dict) or set(config) != {'pro_protocol', 'plus_cases', 'methods'}
            or not isinstance(config['methods'], dict) or not config['methods']):
        raise ValueError('Config requires pro_protocol, plus_cases, and nonempty methods')
    protocol = load_protocol(local(config['pro_protocol']))
    plus = plus_selection(local(config['plus_cases']))
    source_files = [Path(__file__), CODE_ROOT/'benchmarks/libero_pro.py', CODE_ROOT/'benchmarks/libero_plus.py',
                    CODE_ROOT/'policies/common.py', CODE_ROOT/'policies/pi05.py', CODE_ROOT/'policies/fastwam.py',
                    CODE_ROOT/'policies/sana_robot_ar.py', CODE_ROOT/'roboarchitect/evaluation.py',
                    CODE_ROOT/'roboarchitect/model_servers.py', CODE_ROOT/'roboarchitect/__main__.py',
                    CODE_ROOT/'roboarchitect/inputs.py', CODE_ROOT/'roboarchitect/records.py',
                    CODE_ROOT/'roboarchitect/episode.py', CODE_ROOT/'policies/server.py']
    inputs = {'pro_protocol': protocol, 'plus_cases': plus, 'methods': {},
              'paths': load_json(paths_file),
              'code_sha256': {str(p.relative_to(CODE_ROOT)): digest(p) for p in source_files}}
    blocks = {'pro': {}, 'plus': {}}
    for method, spec in config['methods'].items():
        if (not re.fullmatch('[a-z][a-z0-9_]*', method) or not isinstance(spec, dict)
                or set(spec) != {'pro_setup', 'plus_setup', 'harness'}):
            raise ValueError('Each method needs a safe identifier, pro_setup, plus_setup, and harness')
        harness = local(spec['harness'])
        capabilities = capabilities_for_source(harness.read_text())
        record = {'harness_sha256': digest(harness), 'templates': {}, 'checkpoints': {}}
        for benchmark in blocks:
            template_path = local(spec[benchmark + '_setup'])
            setups, _ = load_setups(template_path)
            if len(setups) != 1 or next(iter(setups.values())).environment.benchmark != 'libero_' + benchmark:
                raise ValueError('Each template must contain one matching native benchmark suite')
            template = load_json(template_path)
            template['tools'] = {name: model for name, model in template.get('tools', {}).items() if name in capabilities}
            checkpoint = local(next(iter(setups.values())).policy.checkpoint)
            if not checkpoint.exists():
                raise FileNotFoundError('Use a pinned local checkpoint: ' + str(checkpoint))
            roots = [checkpoint]
            if next(iter(setups.values())).policy.server == 'fastwam':
                components = local(os.environ.get('DIFFSYNTH_MODEL_BASE_PATH', 'checkpoints'))
                roots += [components / name for name in COMPONENT_FILES]
            if checkpoint.is_file():
                deployment = load_json(checkpoint)
                roots += [local(deployment[k]) for k in ('checkpoint', 'vae', 'text_encoder', 'dataset', 'normalization')]
            if any(not root.exists() for root in roots):
                raise FileNotFoundError('A required checkpoint component is missing')
            files = {p.resolve() for root in roots for p in ([root] if root.is_file() else root.rglob('*'))
                     if p.is_file() and '.cache' not in p.parts
                     and p.name not in {'verification.json', 'SHA256SUMS', 'LICENSE', '.gitattributes'}
                     and p.suffix.lower() not in {'.md', '.png', '.jpg', '.jpeg'}}
            if not files:
                raise ValueError('Checkpoint directory is empty: ' + str(checkpoint))
            record['checkpoints'][benchmark] = {
                str(p): {'bytes': p.stat().st_size, 'mtime_ns': p.stat().st_mtime_ns,
                         **({'sha256': digest(p)} if p.stat().st_size < 1024*1024 else {})}
                for p in sorted(files)}
            record['templates'][benchmark] = template
        inputs['methods'][method] = record
    # Freeze all methods before allowing any stage to start.
    keep_input(out/'inputs.json', inputs)
    for method, spec in config['methods'].items():
        harness_file = out/'harnesses'/method/'harness.py'
        payload = local(spec['harness']).read_bytes()
        if harness_file.exists() and harness_file.read_bytes() != payload:
            raise ValueError('Frozen harness changed; choose another output folder')
        harness_file.parent.mkdir(parents=True, exist_ok=True)
        harness_file.write_bytes(payload)
        for perturbation in protocol['perturbations']:
            for suite in protocol['suites']:
                setup, split = cell_inputs(inputs['methods'][method]['templates']['pro'], suite, perturbation, protocol)
                metadata = [{'suite': suite, 'category': perturbation, 'base_task': row['task_id'].partition('::')[2],
                             'population_weight': 1.0} for row in split['held_out']]
                block = f'{suite}_{perturbation}'
                blocks['pro'].setdefault(method, []).append(save_block(out, 'pro', method, block, setup, split, metadata))
        categories = list(dict.fromkeys((c['suite'], c['category']) for c in plus))
        for suite, category in categories:
            selected = [c for c in plus if (c['suite'], c['category']) == (suite, category)]
            short = suite.removeprefix('libero_')
            native = 'libero_plus_' + short
            setup = deepcopy(inputs['methods'][method]['templates']['plus'])
            entry = next(iter(setup['suites'].values()))
            entry['environment']['suite'] = native
            setup['suites'] = {native: entry}
            setup['metric'] = 'equal_cell_task_macro_success'
            episodes = [{'task_id': native + '::' + c['base_task'],
                         'scenario_id': c['variant_name'][len(c['base_task'])+1:],
                         'environment_seed': c['environment_seed'], 'policy_seed': c['policy_seed'], 'horizon': c['horizon']}
                        for c in selected]
            split = {'training': [dict(episodes[0], environment_seed=episodes[0]['environment_seed']+1)], 'held_out': episodes}
            block = short + '_' + re.sub('[^a-z0-9]+', '_', category.lower()).strip('_')
            blocks['plus'].setdefault(method, []).append(save_block(out, 'plus', method, block, setup, split, selected))
    stages = ['preflight'] + [f'{b}:{m}' for b in blocks for m in config['methods']] + ['report']
    plan = {'methods': list(config['methods']), 'blocks': blocks, 'stages': stages,
            'input_sha256': digest(out/'inputs.json'), 'paths': str(paths_file),
            'ordering': 'All declared Pro reports must validate before any Plus stage.',
            'resume': 'Complete blocks are reused. Incomplete/error blocks are archived and restarted with fresh memory.'}
    keep_input(out/'plan.json', plan)
    return plan


def save_block(out, benchmark, method, name, setup, split, metadata):
    folder = out/'inputs'/benchmark/method/name
    keep_input(folder/'setup.json', setup)
    keep_input(folder/'split.json', split)
    experiment = Experiment.load(folder/'setup.json', folder/'split.json')
    if len(experiment.split['held_out'].episodes) != len(metadata):
        raise ValueError('Case metadata does not match episode count')
    # EpisodeList sorts its keys; preserve each case's weight and labels through that sort.
    by_key = {EpisodeKey.from_mapping(row): meta for row, meta in zip(split['held_out'], metadata)}
    metadata = [by_key[key] for key in experiment.split['held_out'].episodes]
    keep_input(folder/'metadata.json', metadata)
    return {'name': name, 'setup': str(folder/'setup.json'), 'split': str(folder/'split.json'),
            'metadata': str(folder/'metadata.json'), 'episodes': len(metadata)}


def experiment_of(block):
    return Experiment.load(block['setup'], block['split'])


def result_file(out, benchmark, method, block):
    return out/'runs'/benchmark/method/block['name']/'result.json'


def provenance(plan, benchmark, method, block):
    return {'input_sha256': plan['input_sha256'], 'benchmark': benchmark, 'method': method, 'block': block['name']}


def checked_result(plan, out, benchmark, method, block):
    folder = result_file(out, benchmark, method, block).parent
    result = EvaluationResult.load(folder/'result.json')
    validate_result(result, experiment_of(block))
    if load_json(folder/'provenance.json') != provenance(plan, benchmark, method, block):
        raise ValueError('Cached result belongs to a different policy or frozen input set')
    if digest(folder/'harness.py') != digest(out/'harnesses'/method/'harness.py'):
        raise ValueError('Cached result used a different harness')
    expected = {o.key.folder_name() for o in result.outcomes}
    if {p.name for p in (folder/'episodes').iterdir()} != expected:
        raise ValueError('Cached result is missing native episode records')
    for outcome in result.outcomes:
        manifest = _check_episode_folder(folder/'episodes'/outcome.key.folder_name(), outcome.key)
        if manifest.state != 'complete' or manifest.success != outcome.metrics['success']:
            raise ValueError('Cached success differs from its native episode record')
    return result


def run_blocks(plan, out, benchmark, method, gpu, smoke=False):
    from roboarchitect.__main__ import check_paths

    blocks = plan['blocks'][benchmark][method]
    if smoke:
        blocks = [blocks[0], blocks[-1]] if len(blocks) > 1 else blocks
    paths = load_paths(Path(plan['paths']))
    experiments = [experiment_of(block) for block in blocks]
    for experiment in experiments:
        check_paths(experiment, paths)
    setups = {name: setup for experiment in experiments for name, setup in experiment.setups.items()}
    log_root = out/('preflight_logs' if smoke else 'server_logs')/benchmark/method
    with ModelServers(setups, paths=paths, gpu_ids=(gpu,), log_root=log_root) as servers:
        for block, experiment in zip(blocks, experiments):
            if smoke:
                folder = out/'preflight_runs'/benchmark/method/block['name']
                key = experiment.split['held_out'].episodes[0].to_mapping()
                key['horizon'] = min(key['horizon'], 32)
                split = {'training': [dict(key, environment_seed=key['environment_seed']+1)], 'held_out': [key]}
                keep_input(folder/'split.json', split)
                experiment = Experiment.load(block['setup'], folder/'split.json')
            else:
                folder = result_file(out, benchmark, method, block).parent
            target = folder/'result.json'
            if target.exists():
                try:
                    result = EvaluationResult.load(target)
                except StrictSchemaError as exc:
                    if not isinstance(exc.__cause__, json.JSONDecodeError):
                        raise
                    result = None
                if result is not None and not result.errored_episodes:
                    validate_result(result, experiment)
                    continue
            # shortcut: restart incomplete memory blocks; use per-episode memory commits if rerun cost grows.
            if folder.exists():
                folder.rename(folder.with_name(folder.name + '.interrupted-' + uuid4().hex))
                if smoke:
                    keep_input(folder/'split.json', split)
            keep_input(folder/'provenance.json', provenance(plan, benchmark, method, block))
            result = Evaluator(experiment, 'held_out', servers=servers, paths=paths,
                               episodes_per_gpu=1, replayable=False, summary_only=True).evaluate(
                                   out/'harnesses'/method, folder)
            validate_result(result, experiment)
            write_json(out/'status.json', {'state': 'running', 'stage': f'{benchmark}:{method}',
                                          'last_complete_block': block['name'], 'preflight': smoke})


def summaries(plan, out, benchmark):
    summaries_by_method = {}
    all_rows = {}
    for method, blocks in plan['blocks'][benchmark].items():
        rows = []
        for block in blocks:
            result = checked_result(plan, out, benchmark, method, block)
            by_key = {o.key: o for o in result.outcomes}
            metadata = json.loads(Path(block['metadata']).read_text())
            for key, meta in zip(experiment_of(block).split['held_out'].episodes, metadata):
                success = by_key[key].metrics['success']
                if type(success) is not bool:
                    raise ValueError('Native task success must be boolean')
                rows.append({**key.to_mapping(), **meta, 'success': success})
        weights = [row['population_weight'] for row in rows]
        score = sum(w * row['success'] for w, row in zip(weights, rows)) / sum(weights)
        tasks = defaultdict(list)
        groups = defaultdict(list)
        for row in rows:
            tasks[row['suite'], row['base_task']].append(row['success'])
            groups['suite:' + row['suite']].append(row)
            groups['perturbation:' + row['category']].append(row)
        value = {'model': method, 'benchmark': benchmark, 'episodes': len(rows),
                 'successes': sum(row['success'] for row in rows), 'success_rate_percent': 100 * score,
                 'primary_metric': 'balanced_task_condition_success' if benchmark == 'pro' else 'population_weighted_success',
                 'population_weight_sum': sum(weights),
                 'sample_success_rate_percent': 100 * sum(row['success'] for row in rows) / len(rows),
                 'task_macro_success_rate_percent': 100 * sum(sum(v)/len(v) for v in tasks.values()) / len(tasks),
                 'execution_errors': 0, 'input_sha256': plan['input_sha256'],
                 'breakdowns': {name: {'episodes': len(group), 'success_rate_percent': 100 * sum(
                     row['population_weight'] * row['success'] for row in group) / sum(row['population_weight'] for row in group)}
                     for name, group in groups.items()}}
        summaries_by_method[method] = value
        all_rows[method] = rows
        write_json(out/'reports'/benchmark/(method+'.json'), value)
    return summaries_by_method, all_rows


def require_preflight(plan, out):
    for method in plan['methods']:
        path = out/'preflight'/(method+'.json')
        if not path.exists() or json.loads(path.read_text()) != {'input_sha256': plan['input_sha256'], 'complete': True}:
            raise ValueError('Run the complete preflight stage before scoring: ' + method)


def run_stage(plan, out, stage, gpu):
    if stage == 'prepare':
        return
    if stage == 'preflight':
        for method in plan['methods']:
            for benchmark in ('pro', 'plus'):
                run_blocks(plan, out, benchmark, method, gpu, smoke=True)
            write_json(out/'preflight'/(method+'.json'), {'input_sha256': plan['input_sha256'], 'complete': True})
        return
    if stage == 'report':
        final = {}
        table = []
        for benchmark in ('pro', 'plus'):
            values, rows = summaries(plan, out, benchmark)
            baseline = plan['methods'][0]
            baseline_keys = [{k: r[k] for k in ('task_id', 'scenario_id', 'environment_seed', 'policy_seed', 'horizon')}
                             for r in rows[baseline]]
            for method in plan['methods']:
                keys = [{k: r[k] for k in ('task_id', 'scenario_id', 'environment_seed', 'policy_seed', 'horizon')}
                        for r in rows[method]]
                if keys != baseline_keys:
                    raise ValueError('Methods have different ordered episode keys')
            for method in plan['methods']:
                table.append({k: values[method][k] for k in ('benchmark', 'model', 'episodes', 'success_rate_percent', 'sample_success_rate_percent', 'task_macro_success_rate_percent')})
            final[benchmark] = values
        write_json(out/'comparison.json', final)
        with (out/'comparison.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
        return
    if ':' not in stage:
        raise ValueError('Unknown stage: ' + stage)
    benchmark, method = stage.split(':', 1)
    if benchmark not in plan['blocks'] or method not in plan['methods']:
        raise ValueError('Unknown benchmark/method stage: ' + stage)
    require_preflight(plan, out)
    if benchmark == 'plus':
        # Revalidate native outcomes, rather than trusting a scheduler's exit status or a stale report.
        summaries(plan, out, 'pro')
    run_blocks(plan, out, benchmark, method, gpu)
    # Only this model is required to complete here; the phase barrier checks all models later.
    for block in plan['blocks'][benchmark][method]:
        checked_result(plan, out, benchmark, method, block)


def run(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = prepare(args.config.resolve(), out, args.paths.resolve())
        stages = plan['stages'] if args.stage == 'all' else [args.stage]
        try:
            for stage in stages:
                write_json(out/'status.json', {'state': 'running', 'stage': stage})
                run_stage(plan, out, stage, args.gpu)
            write_json(out/'status.json', {'state': 'prepared' if args.stage == 'prepare' else 'complete', 'stage': args.stage})
        except BaseException as exc:
            write_json(out/'status.json', {'state': 'failed', 'stage': stage, 'error': f'{type(exc).__name__}: {exc}'})
            raise
    print(json.dumps({'out': str(out), 'stages': stages, 'models': plan['methods']}))
