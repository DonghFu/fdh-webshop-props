"""Read-only validation output diagnostics; does not project actions or score rewards."""
import json
from pathlib import Path
import re


def record_validation_outputs(outputs, directory, step):
    if not directory:
        return
    texts = list(outputs)
    def action(text):
        return bool(re.search(r'<action>\s*(?:search|click)\[[^\]]*\]\s*</action>', text, re.I))
    missing = [s for s in texts if not action(s)]
    repeated = [s for s in texts if s.count('</think>') > 1]
    row = {'step': int(step), 'response_count': len(texts),
           'missing_action_count': len(missing), 'repeated_close_think_count': len(repeated),
           'max_close_think_count': max((s.count('</think>') for s in texts), default=0),
           'mean_response_characters': sum(map(len, texts))/max(len(texts), 1),
           'sample_note': 'First 16 missing-action and first 8 action-containing responses; not a random sample',
           'missing_action_examples': missing[:16],
           'action_examples': [s for s in texts if action(s)][:8]}
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/'format_diagnostics.jsonl').open('a') as f:
        f.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')
