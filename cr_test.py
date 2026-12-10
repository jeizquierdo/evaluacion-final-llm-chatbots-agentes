"""Envoltorio de pytest para Cosmic Ray.
Cosmic Ray lanza `python` con el interprete GLOBAL de Windows; este script localiza el Python del
entorno virtual (VIRTUAL_ENV, ./venv o ./.venv) y ejecuta pytest con el, desde la raiz del repo."""
import datetime, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__))


def venv_python():
    bases = [b for b in (os.environ.get("VIRTUAL_ENV"), os.path.join(ROOT, "venv"), os.path.join(ROOT, ".venv")) if b]
    for base in bases:
        for rel in (("Scripts", "python.exe"), ("bin", "python")):
            p = os.path.join(base, *rel)
            if os.path.exists(p):
                return p
    return sys.executable


exe = venv_python()
args = sys.argv[1:] or ["tests/test_validator_smoke.py"]
cmd = [exe, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", *args]
env = dict(os.environ, PYTHONIOENCODING="utf-8")
t0 = time.time()
r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, cwd=ROOT)

# rc 0 = pasan, rc 1 = alguna prueba falla (mutante muerto): normal. Otros codigos = problema de entorno: se registra todo.
os.makedirs(os.path.join(ROOT, "evidence"), exist_ok=True)
with open(os.path.join(ROOT, "evidence", "cr_debug.log"), "a", encoding="utf-8") as f:
    f.write(f"{datetime.datetime.now():%H:%M:%S} | exe={exe} | rc={r.returncode} | {time.time()-t0:.1f}s\n")
    if r.returncode not in (0, 1):
        f.write(r.stdout[-3000:] + r.stderr[-1500:] + "\n-----\n")
if r.returncode != 0:
    sys.stdout.write(r.stdout[-2000:])
    sys.stderr.write(r.stderr[-1000:])
sys.exit(r.returncode)
