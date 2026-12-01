"""Scripted agent: replays the rounds of a directory through the real queue, without an LLM.

`<dir>/script.json` = {"rounds": [{"program": "round_01.py", "hypothesis": "..."}, ...], "lock": "reason" | null}.
Run as `python -m corewsp.agents.fake <dir>` with the workspace as working directory (as `corewsp run --agent
fake:<dir>` does): each program is copied to `rounds/round_RR.py` and requested with the same client calls as
`corewsp round` / `corewsp lock`; one JSON line per answer goes to stdout (the transcript). Without "lock" the agent
just exits, as an agent that stops early would.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import corewsp
from corewsp.queue import client_lock, client_round


class FakeAgent:
    name = 'fake'
    default_model = None
    default_effort = None
    note = ''

    def __init__(self, script_dir):
        self.dir = Path(script_dir).resolve()

    def available(self):
        if not (self.dir / 'script.json').is_file():
            return False, f'no script.json in {self.dir}'
        return True, str(self.dir)

    def sandbox(self):
        return True, 'scripted agent (runs only the scripted programs; no sandbox needed)'

    def start(self, workspace, prompt, transcript, deny_read, model, effort):
        workspace = Path(workspace).absolute()
        env = dict(os.environ)
        src = str(Path(corewsp.__file__).resolve().parents[1])
        env['PYTHONPATH'] = os.pathsep.join(p for p in (src, env.get('PYTHONPATH')) if p)
        with open(transcript, 'w') as out, open(Path(workspace).parent / 'agent.err', 'w') as err:
            return subprocess.Popen([sys.executable, '-m', 'corewsp.agents.fake', str(self.dir)], cwd=workspace,
                                    stdout=out, stderr=err, stdin=subprocess.DEVNULL, env=env,
                                    start_new_session=True)


def replay(script_dir, poll=0.05):
    d = Path(script_dir)
    script = json.loads((d / 'script.json').read_text())
    for i, r in enumerate(script['rounds'], 1):
        prog = Path('rounds') / f'round_{i:02d}.py'
        shutil.copy(d / r['program'], prog)
        rec = client_round('queue', i, prog.as_posix(), r['hypothesis'], poll=poll)
        print(json.dumps({'type': 'round', 'round': i, **rec}), flush=True)
    if script.get('lock'):
        rec = client_lock('queue', script['lock'], poll=poll)
        print(json.dumps({'type': 'lock', **rec}), flush=True)


if __name__ == '__main__':
    replay(sys.argv[1])
