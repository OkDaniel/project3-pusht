"""Execute the retained notebook in memory, blocking training and simulator creation."""
import base64
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import sys

import gymnasium
import IPython.display as ipy_display
import nbformat

import hw1_imitation.train as train


def main():
    root = Path(__file__).resolve().parents[1]
    notebook_path = root / 'notebooks/project3.ipynb'
    before = hashlib.sha256(notebook_path.read_bytes()).hexdigest()
    notebook = nbformat.read(notebook_path, as_version=4)
    displayed = []

    def forbidden(*args, **kwargs):
        raise RuntimeError('Read-only notebook replay blocks training and simulator creation.')

    def capture(*objects, **kwargs):
        for obj in objects:
            if hasattr(obj, '_repr_html_'):
                obj._repr_html_()  # Force video file reads and HTML construction.
            displayed.append(obj)

    old_make, old_train, old_display = gymnasium.make, train.run_training, ipy_display.display
    cwd = Path.cwd()
    gymnasium.make, train.run_training, ipy_display.display = forbidden, forbidden, capture
    sys.dont_write_bytecode = True
    os.environ['MPLBACKEND'] = 'Agg'
    namespace = {'__name__': '__notebook__'}
    codes = [cell for cell in notebook.cells if cell.cell_type == 'code']
    try:
        os.chdir(root / 'notebooks')
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            for index, cell in enumerate(codes, 1):
                exec(compile(cell.source, f'notebook_cell_{index}', 'exec'), namespace)
    finally:
        os.chdir(cwd)
        gymnasium.make, train.run_training, ipy_display.display = old_make, old_train, old_display
    image_hashes = {hashlib.sha256(obj.data).hexdigest() for obj in displayed
                    if isinstance(obj, ipy_display.Image) and isinstance(obj.data, bytes)}
    saved_images = {hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in (root / 'artifacts/final_evaluation/figures').glob('*.png')}
    assert len(codes) == 11 and len(displayed) == 33
    assert image_hashes == saved_images and len(saved_images) == 8
    retained = {hashlib.sha256(base64.b64decode(output.data['image/png'])).hexdigest()
                for cell in codes for output in cell.outputs
                if output.output_type in ('display_data', 'execute_result')
                and 'image/png' in output.data}
    assert retained == image_hashes
    assert hashlib.sha256(notebook_path.read_bytes()).hexdigest() == before
    print(json.dumps({'code_cells_executed_in_memory': len(codes),
                      'display_calls_verified': len(displayed), 'saved_figures_verified': 8,
                      'notebook_bytes_unchanged': True, 'training_and_env_creation_blocked': True,
                      'simulator_episodes_run': 0}, indent=2))


if __name__ == '__main__':
    main()
