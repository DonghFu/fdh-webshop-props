"""Failure evidence includes launcher exceptions and archived logs, no assets."""
import gzip
from pathlib import Path
import tempfile
import unittest

from benchmark.feedback_pilot_return import collect


class FeedbackEvidenceTests(unittest.TestCase):
    def test_belief_full_and_smoke_diagnostics_are_returned_without_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve()
            run=root/'checkpoints/esopd_belief_alfworld_1p7b_stamp/full'
            run.mkdir(parents=True)
            (run/'belief_route_metrics.jsonl').write_text('{"step":1}\n')
            (run/'belief_route_features.jsonl.gz').write_bytes(gzip.compress(b'{"f":0.1}\n'))
            actor=run/'global_step_150/actor';actor.mkdir(parents=True)
            (actor/'model.pt').write_bytes(b'not returned')
            result=collect(root,root/'returned')
            self.assertEqual(len(result['files']),2)
            self.assertFalse(any('model.pt' in f.get('source','') for f in result['files']))

    def test_four_and_eight_belief_runs_are_discovered(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve()
            for size in ('4b','8b'):
                run=root/f'checkpoints/esopd_belief_alfworld_{size}_stamp/full'
                run.mkdir(parents=True)
                (run/'belief_route_metrics.jsonl').write_text('{"step":1}\n')
            result=collect(root,root/'returned')
            self.assertEqual(len(result['roots']),2)
            self.assertEqual(len(result['files']),2)

    def test_archive_and_launcher_tracebacks_are_returned_without_weights_or_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve()
            batch=root/'checkpoints/feedback_signal_audit_4b_s0_v1'
            failed=batch/'scienceworld/audit'
            failed.mkdir(parents=True)
            (failed/'train.log').write_text('Traceback: original ScienceWorld error')
            archived=batch/'scienceworld/failed_attempts/audit_stamp'
            archived.mkdir(parents=True)
            (archived/'failed.json').write_text('{"error":"old error"}')
            hidden=failed/'official/source'
            hidden.mkdir(parents=True)
            (hidden/'train.log').write_text('DO NOT COPY')
            weights=failed/'global_step_1/actor'
            weights.mkdir(parents=True)
            (weights/'model.pt').write_bytes(b'WEIGHTS')
            (failed/'linked').symlink_to(hidden,target_is_directory=True)
            (root/'analysis').mkdir()
            outer=root/'analysis/feedback_audit_alfworld_stamp_launch.txt'
            outer.write_text('FileExistsError: existing output directory')
            output=root/'return'
            manifest=collect(root,output)
            returned={r['source']:r for r in manifest['files']}
            self.assertIn(str(failed/'train.log'),returned)
            self.assertIn(str(archived/'failed.json'),returned)
            self.assertIn(str(outer),returned)
            self.assertNotIn(str(hidden/'train.log'),returned)
            self.assertFalse(any('model.pt' in x or '/linked/' in x for x in returned))
            saved=output/returned[str(outer)]['saved']
            self.assertIn('FileExistsError',gzip.decompress(saved.read_bytes()).decode())
            self.assertEqual((failed/'train.log').read_text(),'Traceback: original ScienceWorld error')
            self.assertFalse(manifest['modified_training'])

    def test_launcher_only_failure_is_returned_even_before_run_directory_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve()
            (root/'analysis').mkdir()
            path=root/'analysis/feedback_audit_search_stamp_launch.txt'
            path.write_text('startup failed before model loading')
            result=collect(root,root/'returned')
            self.assertEqual(len(result['files']),1)
            self.assertEqual(result['roots'],[])


if __name__=='__main__':unittest.main()
