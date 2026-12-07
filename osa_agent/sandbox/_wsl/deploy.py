"""
Развёртывание файлов песочницы в WSL БЕЗ /mnt (automount отключён).

Передача идёт через stdin моста wsl.exe -> bash -> base64 -d > файл.
Это работает при automount=off и interop=off.

Также собирает минимальный read-only /etc в /opt/osa_sandbox/etc:
внутри песочницы /etc монтируется ro-bind'ом, поэтому корень не может
быть изменён (тест attack_write_usr).

Использование:
    python deploy.py
"""
import base64
import subprocess
from pathlib import Path

SRC = Path(r"C:/Users/mixai/Desktop/llm-from-scratch/osa_agent/sandbox/_wsl")
DEST_DIR = "/opt/osa_sandbox"
FILES = ["runner.py", "sandboxd.py"]

ENV = {"PATH": r"C:\Windows\System32", "SystemRoot": r"C:\Windows",
       "LANG": "C.UTF-8"}


def sh(cmd: str, stdin: bytes = b"", timeout: int = 180):
    p = subprocess.run(["wsl.exe", "-d", "Debian", "--", "bash", "-c", cmd],
                       input=stdin, capture_output=True, timeout=timeout,
                       env=ENV)
    return (p.returncode,
            p.stdout.decode("utf-8", "replace").replace("\x00", ""),
            p.stderr.decode("utf-8", "replace").replace("\x00", ""))


rc, out, err = sh(f"mkdir -p {DEST_DIR} && chmod 755 {DEST_DIR}")
print(f"mkdir: rc={rc} {err.strip()[:120]}")

for name in FILES:
    data = (SRC / name).read_bytes()
    b64 = base64.b64encode(data).decode("ascii")
    cmd = (f"base64 -d > {DEST_DIR}/{name} && chmod 755 {DEST_DIR}/{name} "
           f"&& echo WROTE $(stat -c%s {DEST_DIR}/{name})")
    rc, out, err = sh(cmd, stdin=b64.encode("ascii"))
    print(f"  {name}: rc={rc} {out.strip()} {err.strip()[:120]}")

# ---- минимальный /etc ----
ETC = f"{DEST_DIR}/etc"
SETUP_ETC = f"""
set -e
rm -rf {ETC}
mkdir -p {ETC}
cp -a /etc/ld.so.cache {ETC}/ld.so.cache
cp -a /etc/nsswitch.conf {ETC}/nsswitch.conf
cp -a /etc/localtime {ETC}/localtime 2>/dev/null || true
cp -a /etc/alternatives {ETC}/alternatives 2>/dev/null || true
cp -a /etc/python3 {ETC}/python3 2>/dev/null || true
cp -a /etc/ssl {ETC}/ssl 2>/dev/null || true
cat > {ETC}/passwd << 'EOF'
root:x:0:0:root:/root:/bin/bash
sandbox:x:1000:1000:sandbox:/tmp:/bin/bash
nobody:x:65534:65534:nobody:/nonexistent:/usr/sbin/nologin
EOF
cat > {ETC}/group << 'EOF'
root:x:0:
sandbox:x:1000:
nogroup:x:65534:
EOF
cat > {ETC}/hosts << 'EOF'
127.0.0.1 localhost
::1 localhost ip6-localhost ip6-loopback
EOF
chmod -R a-w {ETC}
find {ETC} -type d -exec chmod 555 {{}} +
ls -la {ETC}
"""
rc, out, err = sh(SETUP_ETC)
print(f"\n/etc: rc={rc}")
print(out)
if err.strip():
    print("ERR:", err.strip()[:300])

rc, out, err = sh(f"ls -la {DEST_DIR}")
print(out)
