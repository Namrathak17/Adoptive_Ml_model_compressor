@echo off
setlocal
title EdgePlantAI - Extract Latest Compressed Model

py -3.13 extract_latest.py %*
if %ERRORLEVEL% NEQ 0 (
    python extract_latest.py %*
)

