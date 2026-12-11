#!/usr/bin/env bash
# Uso (desde la raiz del repo, en Git Bash):
#   bash scripts/medir.sh antes
#   bash scripts/medir.sh despues
#   bash scripts/medir.sh despues_v2 solo_full     # solo repite la corrida completa (humo + propiedades)
# Guarda toda la salida en evidence/<etapa>/ para citarla en el PDF.
ETAPA="${1:?uso: bash scripts/medir.sh antes|despues}"
OUT="evidence/$ETAPA"; mkdir -p "$OUT"

if ! git diff --quiet -- agents/validator.py; then
  echo "ERROR: agents/validator.py tiene cambios sin commit. Haz commit o stash primero:"
  echo "       Cosmic Ray modifica ese archivo mientras corre y lo restaura al terminar."
  exit 1
fi

echo "== 0. Versiones"
{ python --version; pip list 2>/dev/null | grep -iE "^(hypothesis|pytest|cosmic-ray|langgraph|langchain-core) "; echo "commit: $(git rev-parse HEAD)"; } | tee "$OUT/00_versiones.txt"

echo "== 1. Suite de humo (linea base)"
python -m pytest -q tests/test_validator_smoke.py 2>&1 | tee "$OUT/01_smoke.txt"

echo "== 2. Propiedades, perfil 'det' (200 casos por propiedad)  [ANTES: se espera que fallen]"
python -m pytest -q tests/test_validator_properties.py --hypothesis-show-statistics 2>&1 | tee "$OUT/02_propiedades_det.txt"

echo "== 3. Propiedades, perfil 'explore' (1000 casos por propiedad)"
python -m pytest -q tests/test_validator_properties.py --hypothesis-profile=explore --hypothesis-show-statistics 2>&1 | tee "$OUT/03_propiedades_explore.txt"

run_cr () {   # $1=config  $2=etiqueta
  local CFG="$1" TAG="$2" DB="$OUT/$2.sqlite"
  rm -f "$DB"
  echo "== Cosmic Ray [$TAG]: init"
  cosmic-ray init "$CFG" "$DB" 2>&1 | tee "$OUT/${TAG}_init.txt"
  echo "== Cosmic Ray [$TAG]: baseline (las pruebas deben pasar sin mutar)"
  cosmic-ray baseline "$CFG" > "$OUT/${TAG}_baseline.txt" 2>&1
  local RC=$?
  cat "$OUT/${TAG}_baseline.txt"
  if [ $RC -ne 0 ]; then
    echo "ERROR: el baseline falla (codigo $RC); Cosmic Ray no puede medir. Revisa $OUT/${TAG}_baseline.txt"
    git checkout -- agents/validator.py; return 1
  fi
  echo "== Cosmic Ray [$TAG]: exec (puede tardar varios minutos; NO lo interrumpas)"
  cosmic-ray exec "$CFG" "$DB" 2>&1 | tee "$OUT/${TAG}_exec.txt"
  cr-report "$DB" > "$OUT/${TAG}_report.txt" 2>&1
  cr-rate "$DB" > "$OUT/${TAG}_rate.txt" 2>&1 || true
  cr-html "$DB" > "$OUT/${TAG}_report.html" 2>/dev/null || true
  git checkout -- agents/validator.py      # restaura el archivo (estaba limpio al empezar)
  echo "--- resumen [$TAG]"; tail -n 6 "$OUT/${TAG}_report.txt"; cat "$OUT/${TAG}_rate.txt"
}

if [ "$ETAPA" = "antes" ]; then
  START=$(date +%s); run_cr cr_smoke.toml "10_cr_smoke"
  echo "Tiempo cr_smoke: $(( $(date +%s) - START )) s" | tee "$OUT/10_tiempo.txt"
else
  if [ "${2:-}" != "solo_full" ]; then
    START=$(date +%s); run_cr cr_smoke.toml "10_cr_smoke"
    echo "Tiempo cr_smoke: $(( $(date +%s) - START )) s" | tee "$OUT/10_tiempo.txt"
  fi
  START=$(date +%s); run_cr cr_full.toml "20_cr_full"
  echo "Tiempo cr_full: $(( $(date +%s) - START )) s" | tee "$OUT/20_tiempo.txt"
fi
echo "Listo. Evidencia en $OUT/"
