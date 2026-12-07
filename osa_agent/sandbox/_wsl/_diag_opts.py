#!/usr/bin/env python3
"""Инкрементальный поиск опции, ломающей bwrap."""
import subprocess

BASE = ["--unshare-all", "--die-with-parent", "--new-session",
        "--clearenv", "--setenv", "PATH", "/usr/bin:/bin",
        "--setenv", "LANG", "C.UTF-8",
        "--hostname", "osa-sandbox",
        "--uid", "1000", "--gid", "1000",
        "--ro-bind", "/usr", "/usr",
        "--dir", "/etc",
        "--ro-bind-try", "/etc/ld.so.cache", "/etc/ld.so.cache",
        "--ro-bind-try", "/etc/alternatives", "/etc/alternatives",
        "--ro-bind-try", "/etc/localtime", "/etc/localtime",
        "--ro-bind-try", "/etc/ssl/certs", "/etc/ssl/certs",
        "--ro-bind-try", "/etc/python3", "/etc/python3",
        "--ro-bind-try", "/etc/nsswitch.conf", "/etc/nsswitch.conf",
        "--symlink", "usr/lib", "/lib",
        "--symlink", "usr/lib64", "/lib64",
        "--symlink", "usr/bin", "/bin",
        "--symlink", "usr/sbin", "/sbin",
        "--proc", "/proc",
        "--dev", "/dev",
        "--size", str(64 * 1024 * 1024),
        "--tmpfs", "/tmp",
        "--chmod", "1777", "/tmp",
        "--ro-bind", "/opt/osa_sandbox/runner.py", "/runner.py",
        "--", "/bin/echo", "OK"]

print("=== ПОЛНЫЙ набор ===")
p = subprocess.run(["bwrap"] + BASE, capture_output=True, timeout=30)
print(f"  rc={p.returncode} {p.stderr.decode()[:160]}")

# удаляем опции по одной, пока не станет OK
OPTS = {
    "die-with-parent": ["--die-with-parent"],
    "new-session": ["--new-session"],
    "clearenv+setenv": ["--clearenv", "--setenv", "PATH", "/usr/bin:/bin",
                        "--setenv", "LANG", "C.UTF-8"],
    "hostname": ["--hostname", "osa-sandbox"],
    "uid/gid": ["--uid", "1000", "--gid", "1000"],
    "dir /etc": ["--dir", "/etc"],
    "ro-bind-try x6": ["--ro-bind-try", "/etc/ld.so.cache", "/etc/ld.so.cache",
                        "--ro-bind-try", "/etc/alternatives", "/etc/alternatives",
                        "--ro-bind-try", "/etc/localtime", "/etc/localtime",
                        "--ro-bind-try", "/etc/ssl/certs", "/etc/ssl/certs",
                        "--ro-bind-try", "/etc/python3", "/etc/python3",
                        "--ro-bind-try", "/etc/nsswitch.conf", "/etc/nsswitch.conf"],
    "symlinks": ["--symlink", "usr/lib", "/lib",
                 "--symlink", "usr/lib64", "/lib64",
                 "--symlink", "usr/bin", "/bin",
                 "--symlink", "usr/sbin", "/sbin"],
    "size+tmpfs+chmod": ["--size", str(64 * 1024 * 1024),
                          "--tmpfs", "/tmp", "--chmod", "1777", "/tmp"],
    "ro-bind runner.py": ["--ro-bind", "/opt/osa_sandbox/runner.py",
                          "/runner.py"],
    "proc": ["--proc", "/proc"],
    "dev": ["--dev", "/dev"],
}

for name, drop in OPTS.items():
    argv = ["bwrap"]
    skip = False
    for i, a in enumerate(BASE):
        if not skip and a == drop[0]:
            skip = True
            # пропустить всю группу
            continue
        if skip:
            continue
        argv.append(a)
    # проще: собрать заново без группы
    argv = ["bwrap"]
    i = 0
    grp = drop[0]
    while i < len(BASE):
        if BASE[i] == grp:
            n = len(drop)
            # пропустить drop-элементы и их аргументы
            i += 1
            consumed = 0
            while consumed < n - 1 and i < len(BASE) and \
                    not BASE[i].startswith("--"):
                consumed += 1
                i += 1
            i += 1
            continue
        argv.append(BASE[i])
        i += 1
    p = subprocess.run(argv, capture_output=True, timeout=30)
    status = "OK  " if p.returncode == 0 else "FAIL"
    print(f"  {status} без [{name}]  {p.stderr.decode()[:90].strip()}")
