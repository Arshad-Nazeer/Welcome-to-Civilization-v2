@echo off
title Welcome to Civilization - Stop Services
powershell -NoProfile -ExecutionPolicy Bypass -Command "& '%~dp0stop_app.ps1'; Start-Sleep -Seconds 2"
