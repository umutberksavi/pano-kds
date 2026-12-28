@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Pano-KDS hazirlaniyor...

rem Uygun olmayan bir Python surumuyle kurulmus eski ortami sil
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,13) else 1)"
  if errorlevel 1 (
    echo Eski ortam uygun olmayan bir Python surumuyle kurulmus, yeniden olusturuluyor...
    rmdir /s /q ".venv"
  )
)

if not exist ".venv\Scripts\python.exe" call :venv_olustur
if not exist ".venv\Scripts\python.exe" goto python_yok

call ".venv\Scripts\activate.bat"
python --version
python -m pip install --disable-pip-version-check -q --upgrade pip
echo Paketler kuruluyor, ilk seferde birkac dakika surebilir...
python -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto paket_hatasi
python app.py %*
pause
exit /b 0

:venv_olustur
rem Once Python 3.12, yoksa 3.11 veya 3.13 kullanilir
for %%V in (3.12 3.11 3.13) do (
  if not exist ".venv\Scripts\python.exe" (
    py -%%V -c "import sys" >nul 2>&1 && (
      echo Python %%V ile ortam olusturuluyor...
      py -%%V -m venv .venv
    )
  )
)
if exist ".venv\Scripts\python.exe" exit /b 0
python -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,13) else 1)" >nul 2>&1 && python -m venv .venv
exit /b 0

:python_yok
echo.
echo HATA: Uygun Python bulunamadi. Bu uygulama Python 3.12 ister.
echo Su sayfadan "Windows installer 64-bit" dosyasini indirip kurun:
echo https://www.python.org/downloads/release/python-31210/
echo Sonra bu dosyayi tekrar calistirin.
echo.
echo Bilgisayarinizdaki Python surumleri:
py -0
pause
exit /b 1

:paket_hatasi
echo.
echo HATA: Paketler kurulamadi. Yukaridaki mesajin tamamini kopyalayip gonderin.
pause
exit /b 1
