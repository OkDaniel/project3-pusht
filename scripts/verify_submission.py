"""Read-only verification of the repository or submission ZIP. Never train or run an environment.

The GitHub repository has the Pages report in docs/; the submission ZIP has SUBMISSION_MANIFEST.json
instead. Each optional part is checked when it is present.
"""
import argparse
import base64
import csv
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import stat
from urllib.parse import unquote, urlsplit

import nbformat
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
REPORT_SHA256 = 'a12b1bcf00aad166decfa54b03280f291fd3912c43647442cc810349d3e54cea'
REPO = 'https://github.com/OkDaniel/project3-pusht'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads((ROOT / path).read_text())


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths = []

    def handle_starttag(self, tag, attrs):
        for key in ('href', 'src', 'data'):
            value = dict(attrs).get(key)
            if value:
                self.paths.append(value)


def local_target(base, link):
    parsed = urlsplit(link)
    if parsed.scheme or parsed.netloc or not parsed.path:
        return None
    assert not parsed.path.startswith('/'), link
    return (base / unquote(parsed.path)).resolve()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--restore-readonly', action='store_true',
                        help='After hash verification, restore frozen file mode bits only.')
    args = parser.parse_args()
    frozen = read('frozen_models/manifest.json')
    frozen_paths = [(frozen['normalizer_path'], frozen['normalizer_sha256'])]
    frozen_paths += [(entry['checkpoint_path'], entry['checkpoint_sha256'])
                     for entry in frozen['models'].values()]
    for path, expected in frozen_paths:
        assert digest(ROOT / path) == expected, f'Frozen file changed: {path}'
    if args.restore_readonly:
        for file in (ROOT / 'frozen_models').rglob('*'):
            if file.is_file():
                file.chmod(stat.S_IMODE(file.stat().st_mode) & ~0o222)
    done = read('artifacts/final_evaluation/completion.json')
    assert done['final_test_completed'] and done['numerical_episode_count'] == 60
    assert len(list((ROOT / 'artifacts/final_evaluation/test').glob('attempt_*.json'))) == 1
    scores = {}
    for policy in ('mse', 'flow'):
        result = read(f'artifacts/final_evaluation/test/{policy}_results.json')
        records = [read(f'artifacts/final_evaluation/test/episodes/{policy}_seed_{seed}.json')
                   for seed in range(1000, 1030)]
        assert result['episodes'] == [r['episode'] for r in records]
        rewards = np.array([r['episode']['max_reward'] for r in records])
        assert float(rewards.mean()) == result['score_mean']
        assert float(rewards.std(ddof=0)) == result['score_std']
        assert result['success_count'] == 0 and result['success_rate'] == 0
        assert result['mean_episode_length'] == 300
        assert [r['episode']['policy_seed'] for r in records] == list(range(1042, 1072))
        assert all(r['checkpoint_sha256'] == frozen['models'][policy]['checkpoint_sha256']
                   for r in records)
        scores[policy] = f"{result['score_mean']:.6f} ± {result['score_std']:.6f}"
    assert scores == {'mse': '0.379454 ± 0.319211', 'flow': '0.277301 ± 0.175553'}, scores
    with (ROOT / 'artifacts/final_evaluation/test/per_episode_results.csv').open() as file:
        assert len(list(csv.DictReader(file))) == 60
    for path, expected in read('evidence/numerical_evidence_manifest.json').items():
        assert digest(ROOT / path) == expected, f'Evidence changed: {path}'

    notebook_path = ROOT / 'notebooks/project3.ipynb'
    notebook = nbformat.read(notebook_path, as_version=4)
    nbformat.validate(notebook)
    integrity = read('evidence/notebook_integrity.json')
    assert digest(notebook_path) == integrity['notebook_sha256']
    raw_codes = [c for c in json.loads(notebook_path.read_text())['cells']
                 if c['cell_type'] == 'code']
    encoded = json.dumps(raw_codes, sort_keys=True, separators=(',', ':'),
                         ensure_ascii=False).encode()
    assert hashlib.sha256(encoded).hexdigest() == integrity['code_cells_sha256']
    for target in re.findall(r'\[[^\]]+\]\(([^)]+)\)', notebook.cells[-1].source):
        if not urlsplit(target).scheme:
            assert (notebook_path.parent / target).resolve().is_file(), target
    codes = [c for c in notebook.cells if c.cell_type == 'code']
    assert len(codes) == 11 and sum(len(c.outputs) for c in codes) == 33
    assert not any(o.output_type == 'error' for c in codes for o in c.outputs)
    embedded = {hashlib.sha256(base64.b64decode(o.data['image/png'])).hexdigest()
                for c in codes for o in c.outputs if 'image/png' in o.get('data', {})}
    for path, expected in read('evidence/figure_provenance.json')['figures'].items():
        assert digest(ROOT / path) == expected and expected in embedded
        with Image.open(ROOT / path) as image:
            image.verify()

    assert digest(ROOT / 'output/pdf/action_chunking_report.pdf') == REPORT_SHA256
    page_links = None
    if (ROOT / 'docs').is_dir():
        assert digest(ROOT / 'docs/action_chunking_report.pdf') == REPORT_SHA256
        assert (ROOT / 'docs/.nojekyll').is_file()
        for figure in (ROOT / 'docs/figures').glob('*.png'):
            assert digest(figure) == digest(ROOT / 'artifacts/final_evaluation/figures' / figure.name)
        for video in (ROOT / 'docs/rollouts').glob('*.mp4'):
            policy, name = video.name.split('_', 1)
            original = ROOT / 'artifacts/final_evaluation/recordings' / policy / name
            assert digest(video) == digest(original), video.name
        page = (ROOT / 'docs/index.html').read_text()
        links = Links()
        links.feed(page)
        page_links = 0
        for link in links.paths:
            target = local_target(ROOT / 'docs', link)
            if target:
                assert target.is_file(), f'Missing page target: {link}'
                page_links += 1
        assert REPO in page and f'{REPO}/blob/main/notebooks/project3.ipynb' in page
        for value in ('0.379454', '0.319211', '0.277301', '0.175553'):
            assert value in page
    manifest_files = None
    if (ROOT / 'SUBMISSION_MANIFEST.json').is_file():
        manifest = read('SUBMISSION_MANIFEST.json')
        for path, expected in manifest.items():
            assert digest(ROOT / path) == expected, f'Packaged file changed: {path}'
        local = {'.venv', '__pycache__', '.pytest_cache', '.ruff_cache', 'data'}
        packaged = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.is_file()
                    and not set(p.relative_to(ROOT).parts) & local
                    and not any(x.endswith('.egg-info') for x in p.parts)}
        assert packaged - set(manifest) == {'SUBMISSION_MANIFEST.json'}, packaged - set(manifest)
        disallowed = {'.venv', '.git', '__pycache__', '.uv-cache', 'Assignment_Materials', 'data'}
        assert all(not set(Path(p).parts) & disallowed for p in manifest)
        manifest_files = len(manifest)
    readme = (ROOT / 'README.md').read_text()
    readme_links = 0
    for link in re.findall(r'\]\(([^)\s]+)\)', readme):
        target = local_target(ROOT, link)
        if target:
            assert target.exists(), f'Missing README target: {link}'
            readme_links += 1
    for value in ('0.379454', '0.319211', '0.277301', '0.175553'):
        assert value in readme and value in (ROOT / 'report/academic_report.md').read_text()
    print(json.dumps({'frozen_checkpoint_and_normalizer_hashes_verified': True,
                      'final_episode_records_verified': 60, 'final_scores': scores,
                      'numerical_evidence_files_verified': True,
                      'notebook_retained_code_cells': 11, 'notebook_retained_outputs': 33,
                      'eight_embedded_figures_match_saved_files': True,
                      'report_pdf_matches_submission': True,
                      'pages_local_links_verified': page_links,
                      'manifest_files_verified': manifest_files,
                      'readme_local_links_verified': readme_links,
                      'training_updates_run': 0, 'simulator_episodes_run': 0}, indent=2))


if __name__ == '__main__':
    main()
