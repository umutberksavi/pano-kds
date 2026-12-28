#!/usr/bin/env bash
# Pano-KDS: Mac / Linux başlatıcı (Python 3.10-3.13 gerekir, 3.12 önerilir)
cd "$(dirname "$0")"
ok() { "$1" -c 'import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,13) else 1)' 2>/dev/null; }
if [ -x .venv/bin/python ] && ! ok .venv/bin/python; then
  echo "Eski ortam uygun olmayan bir Python sürümüyle kurulmuş, yeniden oluşturuluyor..."
  rm -rf .venv
fi
if [ ! -x .venv/bin/python ]; then
  for p in python3.12 python3.11 python3.13 python3; do
    if command -v "$p" >/dev/null 2>&1 && ok "$p"; then echo "$p ile ortam oluşturuluyor..."; "$p" -m venv .venv; break; fi
  done
fi
if [ ! -x .venv/bin/python ]; then echo "HATA: Python 3.10-3.13 bulunamadı. Python 3.12 kurun."; exit 1; fi
source .venv/bin/activate
python --version
python -m pip install --disable-pip-version-check -q --upgrade pip
python -m pip install --disable-pip-version-check -r requirements.txt || { echo "HATA: Paketler kurulamadı."; exit 1; }
python app.py "$@"
