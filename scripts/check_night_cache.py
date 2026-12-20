"""Say in one line what is wrong with a night cache directory, or print nothing.

Called by scripts/train_seed_batch.sh before it starts training, so that a mistyped path fails in a
second instead of fifteen minutes in, with a message about the path rather than a traceback.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(cache):
    cache = os.path.expanduser(cache)
    if not os.path.isdir(cache):
        print(f'not a directory: {cache}')
        return
    subjects = [r['subject'] for r in
                json.load(open(os.path.join(ROOT, 'protocol.json')))['records']]
    have = [s for s in subjects if os.path.exists(os.path.join(cache, f'{s}.npz'))]
    if not have:
        print(f'no protocol subject found in {cache}')
    elif len(have) < 100:
        print(f'only {len(have)} of {len(subjects)} protocol subjects found in {cache}')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else '.')
