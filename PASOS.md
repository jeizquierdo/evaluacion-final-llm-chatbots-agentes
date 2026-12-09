# Medicion real con Hypothesis + Cosmic Ray (paso a paso)

0. Rama y entorno
   git checkout -b feat/verificacion-validator 3e7eca4
   python -m venv .venv && source .venv/Scripts/activate      # Git Bash en Windows
   pip install -r requirements.txt && pip install -r requirements-dev.txt
   Copiar a la raiz del repo: pytest.ini, requirements-dev.txt, cr_smoke.toml, cr_full.toml, tests/*, scripts/medir.sh, evidence/.gitkeep
   Anadir a .gitignore:  .hypothesis/   evidence/**/*.sqlite
   git add -A && git commit -m "test: arnes de verificacion del validador"

1. Humo (debe pasar 8/8 con el validador ORIGINAL)
   python -m pytest -q tests/test_validator_smoke.py

2. Propiedades (con el ORIGINAL deben fallar 7 de 10: p1 p2 p3 p4 p5 p6 p10; pasan p7 p8 p9)
   python -m pytest -q tests/test_validator_properties.py

3. Medicion ANTES (Cosmic Ray sobre el original con la suite de humo)
   bash scripts/medir.sh antes

4. Aplicar el refactor
   cp validator_refactorizado.py agents/validator.py
   python -m pytest -q          # deben pasar 18
   git add -A && git commit -m "refactor(validator): parser total, decide_status en codigo, router sin lista vacia"

5. Medicion DESPUES
   bash scripts/medir.sh despues

6. Supervivientes (para decidir que propiedades faltan o que mutantes son equivalentes)
   cr-report evidence/despues/20_cr_full.sqlite --surviving-only --show-diff

7. Enviar a Claude: evidence/antes/* y evidence/despues/* (al menos 00, 01, 02, 03, *_rate.txt y *_report.txt)
