#!/usr/bin/env python3
"""Fast CPU-only checks of Python syntax, manifest coverage, and local Markdown links."""
import ast
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]


def main():
    tracked = subprocess.check_output(['git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z'], cwd=ROOT)
    files = sorted({ROOT / p for p in tracked.decode().split('\0') if p and (ROOT / p).is_file()})
    errors, n_python, n_links = [], 0, 0
    for path in files:
        if path.suffix == '.py':
            n_python += 1
            try:
                ast.parse(path.read_text(), filename=str(path.relative_to(ROOT)))
            except SyntaxError as exc:
                errors.append(str(exc))
        if path.suffix == '.md':
            prose = re.sub(r'```.*?```', '', path.read_text(), flags=re.S)
            prose = re.sub(r'\$\$.*?\$\$', '', prose, flags=re.S)
            prose = re.sub(r'(?<!\\)\$[^\n$]*?\$', '', prose)
            for match in re.finditer(r'\]\(([^\n)]+)\)', prose):
                target = match.group(1).strip().strip('<>')
                if target.startswith(('https:', 'http:', 'mailto:', '#')):
                    continue
                target = unquote(target.split('#', 1)[0])
                # Markdown titles after a destination are optional.
                target = target.split(' "', 1)[0]
                if not target:
                    continue
                n_links += 1
                if not (path.parent / target).exists():
                    errors.append(f'{path.relative_to(ROOT)}: missing local link {target}')
    manifest = json.loads((ROOT / 'checkpoints.json').read_text())
    if len(manifest['checkpoints']) != 28:
        errors.append('Expected 28 fine-tuned checkpoint entries')
    if errors:
        raise SystemExit('\n'.join(errors))
    print(f'PASS: {n_python} Python files parse; {n_links} local Markdown links exist; 28 checkpoints indexed.')


if __name__ == '__main__':
    main()
