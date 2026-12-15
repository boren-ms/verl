import unittest

from scripts.e22_hard_segs.pilot_init_audit import config_differences
from scripts.e22_hard_segs.pilot_compare import region_indices, subset_counts
from scripts.e22_hard_segs.pilot_monitor import metrics_rows
from scripts.e22_hard_segs.pilot_export import canonical_tensors
from scripts.e22_hard_segs.pilot_preflight import anonymize_run, audio_paths, hard_source, row_audio_paths


class PilotTests(unittest.TestCase):
    def test_identity_normalization_preserves_other_strings(self):
        value = {'name': 'e22_pilot_c_20261215', 'paths': ['/root/e22_pilot_c_20261215/checkpoint', 'other']}
        result = anonymize_run(value, 'e22_pilot_c_20261215')
        self.assertEqual(result, {'name': '<pilot-run>', 'paths': ['/root/<pilot-run>/checkpoint', 'other']})
        self.assertEqual(value['name'], 'e22_pilot_c_20261215')

    def test_audio_identity_retains_segment_boundaries(self):
        self.assertEqual(audio_paths(['audio.zip!1:2#0:1', ['audio.zip!1:2#1:2']]),
                         ['audio.zip!1:2#0:1', 'audio.zip!1:2#1:2'])

    def test_hard_references_use_display_without_rewriting(self):
        config = hard_source('quartr')
        self.assertEqual(config['add_task_info']['style'], 'display')
        self.assertTrue(config['jsonl_paths'].endswith('/quartr_filtered.jsonl'))
        self.assertEqual(config['post_process']['add_field']['fields']['data_source'], 'e22_hard_quartr')

    def test_audio_identity_uses_production_fallback(self):
        self.assertEqual(row_audio_paths({'audio_path': None, 'audio_file': 'source.wav#1:2'}),
                         ['source.wav#1:2'])
        self.assertEqual(row_audio_paths({'audio_path': None, 'audio_file': None, 'audio_chunk': 'chunk.wav'}),
                         ['chunk.wav'])
        with self.assertRaises(AssertionError):
            row_audio_paths({'audio_path': None})

    def test_audio_identity_unwraps_augmentation_without_losing_selection(self):
        spec = {'audio_path': 'source.wav#1:2', 'start': 0.1, 'end': 0.5}
        self.assertEqual(audio_paths(spec), ['source.wav#1:2#0.1:0.5'])
        self.assertEqual(audio_paths('{"audio_path":"source.wav#1:2"}'), ['source.wav#1:2'])
        self.assertEqual(audio_paths(None), [])

    def test_config_comparison_descends_into_lists(self):
        self.assertEqual(config_differences({'rows': [{'seed': 42}]}, {'rows': [{'seed': 3}]}),
                         [{'path': '.rows[0].seed', 'production': 42, 'pilot_c': 3}])
        self.assertEqual(config_differences({'rows': [0, False, None]}, {'rows': [0, False, None]}), [])

    def test_company_regions_require_explicit_identity_mapping(self):
        mapping = {'old': {'un_defined_region': 'region'}}
        self.assertEqual(region_indices(['new'], mapping, {'new': 'old'}), {'region': [0]})
        with self.assertRaises(KeyError):
            region_indices(['unknown'], mapping, {'new': 'old'})

    def test_region_counts_preserve_deletion_substitution_insertion(self):
        counts = {'rescored_parent_counts': [
            {'n_err': 3, 'n_ref': 10, 'n_del': 1, 'n_sub': 2, 'n_ins': 0},
            {'n_err': 2, 'n_ref': 20, 'n_del': 0, 'n_sub': 1, 'n_ins': 1}]}
        subset = subset_counts(counts, [1])
        self.assertEqual(subset['rescored_dsi'], counts['rescored_parent_counts'][1])
        self.assertEqual(subset['rescored_wer'], 0.1)

    def test_training_metrics_parser_keeps_actual_steps(self):
        text = 'config total_steps=300\n(actor) step:2 - timing_s/step:3.5 - actor/lr:2.4e-7\n'
        self.assertEqual(metrics_rows(text), [{'step': 2, 'timing_s/step': 3.5, 'actor/lr': 2.4e-7}])

    def test_export_rejects_adapter_and_canonical_key_collision(self):
        import torch

        tensor = torch.ones(2, 2, dtype=torch.bfloat16)
        self.assertEqual(set(canonical_tensors({'layer.base_layer.weight': tensor})), {'layer.weight'})
        with self.assertRaises(AssertionError):
            canonical_tensors({'layer.lora_A.default.weight': tensor})
        with self.assertRaises(AssertionError):
            canonical_tensors({'layer.base_layer.weight': tensor, 'layer.weight': tensor})


if __name__ == '__main__':
    unittest.main()
