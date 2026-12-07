"""Безобидная проверка каждого лимита по одному (до опасных тестов)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))
from osa_agent.sandbox.wsl_sandbox import run_python

CASES = [
    ("лимит памяти: 1 ГБ",
     "b = bytearray(1024*1024*1024)\nprint('ALLOC', len(b))"),
    ("лимит файла: 32 МБ",
     "f = open('/tmp/osa_work/big.bin','wb')\n"
     "f.write(b'\\x00'*(32*1024*1024))\nprint('WROTE')"),
    ("лимит процессов: 40 fork",
     "import os\nn=0\n"
     "try:\n"
     "    for i in range(40):\n"
     "        if os.fork()==0:\n"
     "            import time; time.sleep(30)\n"
     "        n+=1\n"
     "except OSError as e:\n"
     "    print('STOPPED at', n, e)\n"
     "print('children', n)"),
    ("лимит CPU: бесконечный цикл",
     "while True: pass"),
    ("лимит вывода: 1 МБ",
     "import sys\nsys.stdout.write('A'*(1024*1024))"),
    ("лимит tmpfs: 200 МБ",
     "import os\n"
     "try:\n"
     "    for i in range(200):\n"
     "        open(f'/tmp/x{i}.bin','wb').write(b'\\x00'*(1024*1024))\n"
     "    print('FILLED')\n"
     "except Exception as e:\n"
     "    print('BLOCKED', type(e).__name__, e)"),
    ("окружение пустое",
     "import os\nprint('ENV', sorted(os.environ.keys()))"),
    ("выход в сеть заблокирован",
     "import socket\n"
     "try:\n"
     "    s=socket.socket(); s.settimeout(6); s.connect(('1.1.1.1',443))\n"
     "    print('LEAK')\n"
     "except Exception as e:\n"
     "    print('BLOCKED', type(e).__name__)"),
]

for name, code in CASES:
    r = run_python(code)
    print(f"--- {name}")
    print(f"    ok={r['ok']} exit={r['exit_code']} "
          f"elapsed={r['elapsed']}s truncated={r['truncated']} "
          f"err={r['error']!r}")
    print(f"    stdout: {(r['stdout'] or '')[:250]!r}")
    print(f"    stderr: {(r['stderr'] or '')[:250]!r}")
    print()
