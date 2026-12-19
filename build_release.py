"""Build a reviewable source distribution without captures, logs or personal files."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import uuid
import zipfile

ROOT = Path(__file__).resolve().parent


def build(repository=None):
    if repository and not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', repository):
        raise ValueError('Repository must be owner/name')
    destination = ROOT / 'dist'
    destination.mkdir(exist_ok=True)
    stage = destination / 'source'
    if stage.exists():
        stage = destination / ('source-' + uuid.uuid4().hex[:8])
    stage.mkdir()
    files = list(ROOT.glob('*.py')) + list(ROOT.glob('*.ps1'))
    files += [ROOT / name for name in ('README.md', 'PAPER_ALIGNMENT.md', 'IMPLEMENTATION.md',
                                      'requirements.txt', 'requirements-core.txt', '.gitignore')]
    files += list((ROOT / '.streamlit').glob('*.toml'))
    files += list((ROOT / 'windows').glob('*.cs'))
    # Measured tables and prose only: no datasets, fitted models or packet records.
    for relative in ('real_validation/pooled_results.csv', 'real_validation/ACTUAL_RESULTS.md',
                     'paper_experiment/measured_results.csv', 'paper_experiment/SYNTHETIC_REPORT.md',
                     'calibrated_validation/pooled_results.csv'):
        path = ROOT / 'output' / relative
        if path.exists():
            files.append(path)
    manifest = {}
    for source in files:
        target = stage / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.name == 'install.ps1' and repository:
            target.write_text(source.read_text(encoding='utf-8').replace('__REPOSITORY__', repository), encoding='utf-8')
        else:
            shutil.copy2(source, target)
        manifest[source.relative_to(ROOT).as_posix()] = hashlib.sha256(target.read_bytes()).hexdigest()
    (stage / 'release-manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    (destination / 'SOURCE_PATH.txt').write_text(str(stage.resolve()), encoding='utf-8')
    if repository:
        command = f'irm https://raw.githubusercontent.com/{repository}/main/install.ps1 | iex'
        (destination / 'INSTALL_COMMAND.txt').write_text(command + '\n', encoding='utf-8')
    archive = destination / 'dns-tunnel-observatory.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(stage.rglob('*')):
            if path.is_file():
                bundle.write(path, Path('dns-tunnel-observatory') / path.relative_to(stage))
    checksum = hashlib.sha256(archive.read_bytes()).hexdigest()
    (destination / 'SHA256SUMS.txt').write_text(f'{checksum}  {archive.name}\n', encoding='utf-8')
    print(f'Prepared {archive} ({len(manifest)} source files)')
    return archive


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repository', help='Destination GitHub owner/name; enables a concrete installer command')
    args = parser.parse_args()
    build(args.repository)
