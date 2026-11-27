@echo off
cd /d "D:\Download\robot3t_phun-main\robot3t_phun-main"
".venv_garment\Scripts\python.exe" -u "landmarks_3d\landmark_gui.py" --ply-dir "D:\INTERN\Robot3T\dataset\_3D" --output "output_landmarks\gui_labels"
if errorlevel 1 pause
