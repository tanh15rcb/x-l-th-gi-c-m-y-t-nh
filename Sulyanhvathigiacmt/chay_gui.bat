@echo off
chcp 65001 >nul
title Chuong Trinh So Sanh Dinh Dang Anh - Computer Vision (BMP, PNG, JPEG)
echo ======================================================================
echo   HE THONG DANH GIA THUC NGHIEM DINH DANG ANH (BMP, PNG, JPEG)
echo   Ho tro phan tich hang loat (Batch Dataset ^>= 20 anh)
echo ======================================================================
echo.

set "PY=C:\Users\HeHe\AppData\Local\Python\bin\python.exe"
if not exist "%PY%" (
    set "PY=python"
)

"%PY%" main.py --gui

if %errorlevel% neq 0 (
    echo.
    echo Co loi xay ra khi chay chuong trinh.
    pause
)
