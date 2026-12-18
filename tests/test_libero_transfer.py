import json
import tempfile
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from benchmarks.metrics import compute_metric
from roboarchitect import libero_transfer as transfer
from roboarchitect.evaluation import EvaluationResult, write_json
from roboarchitect.records import BenchmarkOutcome, EpisodeManifest, EpisodeFile


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.out = self.root/'out'
        self.checkpoint = self.root/'checkpoint'
        self.checkpoint.mkdir()
        (self.checkpoint/'weights.bin').write_bytes(b'weights')
        self.harness = self.root/'harness.py'
        self.harness.write_text('def create_harness(): pass\n')
        self.paths = self.root/'paths.json'
        write_json(self.paths, {'python': {}, 'repositories': {}})
        self.protocol = self.root/'pro.json'
        self.profile = {'suites': {'spatial': 220}, 'perturbations': ['swap'],
                        'initial_states': [0, 1], 'environment_seed': 7, 'policy_seed': 7}
        write_json(self.protocol, self.profile)
        self.plus = self.root/'plus.json'
        self.cases = []
        for task, count, population in [('task_a', 2, 4), ('task_b', 1, 5)]:
            for index in range(count):
                self.cases.append({'suite': 'libero_spatial', 'base_task': task,
                    'variant_name': f'{task}_light_{index}', 'category': 'Light Conditions',
                    'initial_state_index': 0, 'environment_seed': 7, 'policy_seed': 7, 'horizon': 220,
                    'population_in_stratum': population, 'sample_in_stratum': count,
                    'population_weight': population/count})
        write_json(self.plus, self.cases)
        templates = {}
        for benchmark, source in [('pro', 'setups/libero_pro_10_swap/pi05.json'), ('plus', 'setups/libero_plus_10/pi05.json')]:
            template = json.loads((transfer.CODE_ROOT/source).read_text())
            next(iter(template['suites'].values()))['policy']['checkpoint'] = str(self.checkpoint)
            templates[benchmark] = self.root/(benchmark+'_setup.json')
            write_json(templates[benchmark], template)
        spec = {'pro_setup': str(templates['pro']), 'plus_setup': str(templates['plus']), 'harness': str(self.harness)}
        self.config = self.root/'config.json'
        self.config_value = {'pro_protocol': str(self.protocol), 'plus_cases': str(self.plus),
                             'methods': {'baseline': spec, 'harness': dict(spec)}}
        write_json(self.config, self.config_value)

    def prepare(self):
        return transfer.prepare(self.config, self.out, self.paths)

    def native_result(self, block):
        experiment = transfer.experiment_of(block)
        outcomes = tuple(BenchmarkOutcome(key, {'success': i == 0})
                         for i, key in enumerate(experiment.split['held_out'].episodes))
        return EvaluationResult('held_out', compute_metric(experiment.metric, outcomes), outcomes, 0)

    def finish(self, plan, benchmark, method):
        for block in plan['blocks'][benchmark][method]:
            self.persist(plan, benchmark, method, block)

    def persist(self, plan, benchmark, method, block):
        result = self.native_result(block)
        folder = transfer.result_file(self.out, benchmark, method, block).parent
        write_json(folder/'result.json', result.to_mapping())
        write_json(folder/'provenance.json', transfer.provenance(plan, benchmark, method, block))
        (folder/'harness.py').write_bytes(self.harness.read_bytes())
        for outcome in result.outcomes:
            episode = folder/'episodes'/outcome.key.folder_name()
            manifest = EpisodeManifest(outcome.key, 'complete', outcome.metrics['success'], 1, 0, 1,
                                       (EpisodeFile('trace.jsonl', 3),), None)
            write_json(episode/'episode.json', manifest.to_mapping())
            (episode/'trace.jsonl').write_text('{}\n')
        return result

    def allow_preflight(self, plan):
        for method in plan['methods']:
            write_json(self.out/'preflight'/(method+'.json'), {'input_sha256': plan['input_sha256'], 'complete': True})

    def test_preparation_is_identical_across_methods_and_freezes_inputs(self):
        plan = self.prepare()
        for benchmark, count in [('pro', 20), ('plus', 3)]:
            groups = plan['blocks'][benchmark]
            self.assertEqual(sum(b['episodes'] for b in groups['baseline']), count)
            a = transfer.experiment_of(groups['baseline'][0]).split['held_out'].episodes
            b = transfer.experiment_of(groups['harness'][0]).split['held_out'].episodes
            self.assertEqual(a, b)
            self.assertEqual({(k.environment_seed, k.policy_seed, k.horizon) for k in a}, {(7, 7, 220)})
        self.assertEqual(self.prepare(), plan)
        self.harness.write_text('changed')
        with self.assertRaisesRegex(ValueError, 'differs'):
            self.prepare()

    def test_mutated_checkpoint_at_same_path_rejects_resume(self):
        self.prepare()
        (self.checkpoint/'weights.bin').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'differs'):
            self.prepare()

    def test_corrupted_json_and_duplicate_fields_are_rejected(self):
        for text in ['{', '{"pro_protocol":"a","pro_protocol":"b","plus_cases":"c","methods":{}}']:
            self.config.write_text(text)
            with self.assertRaises(ValueError):
                self.prepare()

    def test_invalid_protocols_cannot_start(self):
        for field, bad in [('initial_states', [True]), ('initial_states', [50]), ('initial_states', [1, 1]),
                           ('suites', {'spatial': 0}), ('suites', {'fake': 100}),
                           ('perturbations', ['env']), ('policy_seed', -1)]:
            with self.subTest(field=field, bad=bad):
                write_json(self.protocol, {**self.profile, field: bad})
                with self.assertRaises(ValueError):
                    transfer.load_protocol(self.protocol)

    def test_invalid_plus_manifests_are_rejected(self):
        for field, value in [('population_weight', float('inf')), ('population_weight', -1),
                             ('population_weight', 1), ('sample_in_stratum', 3),
                             ('initial_state_index', 1), ('policy_seed', True),
                             ('variant_name', '../bad'), ('suite', 'wrong'), ('base_task', '')]:
            with self.subTest(field=field):
                cases = deepcopy(self.cases)
                cases[0][field] = value
                self.plus.write_text(json.dumps(cases))
                with self.assertRaises(ValueError):
                    transfer.plus_selection(self.plus)
        write_json(self.plus, self.cases + [self.cases[0]])
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            transfer.plus_selection(self.plus)

    def test_plus_cannot_run_before_every_pro_method_completes(self):
        plan = self.prepare()
        with mock.patch.object(transfer, 'run_blocks') as runner:
            with self.assertRaisesRegex(ValueError, 'preflight'):
                transfer.run_stage(plan, self.out, 'pro:baseline', 0)
            self.allow_preflight(plan)
            self.finish(plan, 'pro', 'baseline')
            with self.assertRaises(ValueError):
                transfer.run_stage(plan, self.out, 'plus:baseline', 0)
            runner.assert_not_called()
            self.finish(plan, 'pro', 'harness')
            # Validation still refuses a native report with the wrong seed.
            block = plan['blocks']['pro']['harness'][0]
            result = self.native_result(block)
            bad = replace(result.outcomes[0], key=replace(result.outcomes[0].key, policy_seed=8))
            write_json(transfer.result_file(self.out, 'pro', 'harness', block),
                       replace(result, outcomes=(bad,)+result.outcomes[1:]).to_mapping())
            with self.assertRaises(ValueError):
                transfer.run_stage(plan, self.out, 'plus:baseline', 0)
            runner.assert_not_called()

    def test_weighted_plus_score_and_final_report_require_exact_complete_results(self):
        plan = self.prepare()
        for benchmark in ('pro', 'plus'):
            for method in plan['methods']:
                self.finish(plan, benchmark, method)
        values, _ = transfer.summaries(plan, self.out, 'plus')
        self.assertAlmostEqual(values['baseline']['success_rate_percent'], 100*2/9)
        self.assertAlmostEqual(values['baseline']['sample_success_rate_percent'], 100/3)
        transfer.run_stage(plan, self.out, 'report', 0)
        self.assertTrue((self.out/'comparison.csv').is_file())
        block = plan['blocks']['plus']['harness'][0]
        result = self.native_result(block)
        bad_results = [replace(result, outcomes=result.outcomes[:-1]),
                       replace(result, outcomes=result.outcomes[:-1]+result.outcomes[:1]),
                       replace(result, errored_episodes=1),
                       replace(result, score=replace(result.score, value=.999))]
        for bad in bad_results:
            with self.subTest(result=bad):
                write_json(transfer.result_file(self.out, 'plus', 'harness', block), bad.to_mapping())
                with self.assertRaises(ValueError):
                    transfer.run_stage(plan, self.out, 'report', 0)

    def test_weights_stay_with_their_variant_when_native_loader_sorts_cases(self):
        write_json(self.plus, list(reversed(self.cases)))
        plan = self.prepare()
        for method in plan['methods']:
            self.finish(plan, 'plus', method)
        values, rows = transfer.summaries(plan, self.out, 'plus')
        self.assertAlmostEqual(values['baseline']['success_rate_percent'], 100*2/9)
        for row in rows['baseline']:
            self.assertEqual(row['task_id'].partition('::')[2], row['base_task'])
            self.assertEqual(row['population_weight'], 2 if row['base_task']=='task_a' else 5)

    def test_interrupted_memory_block_restarts_but_complete_block_is_reused(self):
        plan = self.prepare()
        block = plan['blocks']['pro']['baseline'][0]
        folder = transfer.result_file(self.out, 'pro', 'baseline', block).parent
        folder.mkdir(parents=True)
        (folder/'memory.json').write_text('memory from an interrupted episode')
        (folder/'result.json').write_text('{')
        def evaluate(harness, output):
            self.assertFalse((output/'memory.json').exists())
            return self.persist(plan, 'pro', 'baseline', block)
        fake = mock.MagicMock()
        with mock.patch('roboarchitect.__main__.check_paths'), \
             mock.patch.object(transfer, 'ModelServers', return_value=fake), \
             mock.patch.object(transfer, 'Evaluator') as evaluator:
            evaluator.return_value.evaluate.side_effect = evaluate
            transfer.run_blocks(plan, self.out, 'pro', 'baseline', 0)
            self.assertEqual(evaluator.call_args.kwargs['episodes_per_gpu'], 1)
            self.assertEqual(len(list(folder.parent.glob(folder.name+'.interrupted-*'))), 1)
            transfer.run_blocks(plan, self.out, 'pro', 'baseline', 0)
            evaluator.return_value.evaluate.assert_called_once()

    def test_copied_results_and_forged_success_cannot_be_reported(self):
        plan = self.prepare()
        block = plan['blocks']['pro']['baseline'][0]
        self.finish(plan, 'pro', 'baseline')
        folder = transfer.result_file(self.out, 'pro', 'baseline', block).parent
        write_json(folder/'provenance.json', {**transfer.provenance(plan, 'pro', 'baseline', block), 'method': 'other'})
        with self.assertRaisesRegex(ValueError, 'different policy'):
            transfer.checked_result(plan, self.out, 'pro', 'baseline', block)
        self.persist(plan, 'pro', 'baseline', block)
        (folder/'harness.py').write_text('other harness')
        with self.assertRaisesRegex(ValueError, 'different harness'):
            transfer.checked_result(plan, self.out, 'pro', 'baseline', block)
        result = self.persist(plan, 'pro', 'baseline', block)
        episode = folder/'episodes'/result.outcomes[0].key.folder_name()/'episode.json'
        value = json.loads(episode.read_text()); value['success'] = not value['success']; write_json(episode, value)
        with self.assertRaisesRegex(ValueError, 'native episode'):
            transfer.checked_result(plan, self.out, 'pro', 'baseline', block)

    def test_passthrough_policies_do_not_require_unused_auxiliary_servers(self):
        self.harness.write_text((transfer.CODE_ROOT/'roboarchitect/starting_harness.py').read_text())
        plan = self.prepare()
        for benchmark in ('pro', 'plus'):
            for block in plan['blocks'][benchmark]['baseline']:
                setup = next(iter(transfer.experiment_of(block).setups.values()))
                self.assertEqual(setup.available_tools, {})

    def test_preflight_failure_does_not_mark_the_method_ready(self):
        plan = self.prepare()
        with mock.patch.object(transfer, 'run_blocks', side_effect=RuntimeError('model failed')):
            with self.assertRaises(RuntimeError):
                transfer.run_stage(plan, self.out, 'preflight', 0)
        with self.assertRaises(ValueError):
            transfer.require_preflight(plan, self.out)
