"""Run the development-only regression suite in the existing benchmark environment."""
import os
from pathlib import Path
import sys
import unittest

root = Path.cwd()
sys.path.insert(0, str(root))
sys.path.append(str(Path.home() / 'miniconda3/envs/comp0046/lib/python3.11/site-packages'))
for flag in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'HF_HUB_DISABLE_TELEMETRY'):
    os.environ[flag] = '1'

def guard(event, args):
    if event == 'open' and isinstance(args[0], (str, bytes)):
        p = Path(os.fsdecode(args[0]))
        if p.name == 'all.jsonl' or ('results' in p.parts and 'test' in p.parts):
            raise RuntimeError(f"Forbidden partition access {p}")
    if event == 'socket.connect':
        raise RuntimeError('Offline verification only')

def cases(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from cases(item)
        else:
            yield item

if __name__ == '__main__':
    sys.addaudithook(guard)
    blocked = ('FullDatasetTests.', '.test_all_schemas', 'test_gliner2.AdapterTests.test_persistence',
               'test_gliner2.RunnerTests.test_frozen_ids', 'test_saudi.SaudiTests.test_save_and_partition')
    suite = unittest.TestSuite()
    for test in cases(unittest.defaultTestLoader.discover('tests')):
        name = test.id()
        if any(label in name for label in blocked):
            print('Mixed partition loader', name)
        elif name.endswith('.test_training_only_transforms'):
            print('Fits a reranker', name)
        elif name.endswith('.test_live_worker'):
            print('Worker launcher uses an external symlink', name)
        else:
            suite.addTest(test)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(not result.wasSuccessful())
