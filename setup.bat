@echo off
cd /d "%~dp0"

set "PY="
for %%v in (3.12 3.11 3.13) do (
  if not defined PY py -%%v -c "pass" >nul 2>&1 && set "PY=py -%%v"
)
if not defined PY python -c "import sys; sys.exit(0 if (3,11) <= sys.version_info[:2] <= (3,13) else 1)" >nul 2>&1 && set "PY=python"
if not defined PY (
  echo [LOI] Khong tim thay Python 3.11 - 3.13. Cai Python 3.12 tu python.org roi chay lai.
  goto :end
)

echo === Tao moi truong ao .venv ===
if exist .venv (
  .venv\Scripts\python.exe -m pip --version >nul 2>&1
  if errorlevel 1 (
    echo .venv bi hong, dang xoa de tao lai...
    rmdir /s /q .venv
  )
)
if not exist .venv\Scripts\python.exe %PY% -m venv .venv
if errorlevel 1 goto :fail

echo === Cai thu vien, co the mat vai phut ===
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto :fail

echo === Khoi tao Git ===
where git >nul 2>&1
if errorlevel 1 (
  echo [LOI] Chua cai Git. Cai tu git-scm.com roi chay lai.
  goto :end
)
if not exist .git git init -b main
git rev-parse --verify HEAD >nul 2>&1
if errorlevel 1 (
  git add .
  git commit -m "Khoi tao cau truc du an"
  if errorlevel 1 (
    echo [LOI] Commit chua duoc. Neu Git hoi danh tinh, chay 2 lenh sau roi chay lai setup.bat:
    echo   git config --global user.name "Ten cua ban"
    echo   git config --global user.email "email@cua-ban"
    goto :end
  )
)
echo.
echo === XONG ===
goto :end

:fail
echo.
echo [LOI] Cai dat that bai. Xem thong bao phia tren (thuong do het dung luong o dia).

:end
pause
