Set shell = CreateObject("WScript.Shell")
cmd = Chr(34) & "D:\c users\Downloads\Sinhala Sign Language App\Codes\.venv\Scripts\pythonw.exe" & Chr(34) & " " & Chr(34) & "D:\c users\Downloads\Sinhala Sign Language App\Codes\dataset_gathering\dynamic_sign_video_collector.py" & Chr(34)
shell.CurrentDirectory = "D:\c users\Downloads\Sinhala Sign Language App\Codes\dataset_gathering"
shell.Run cmd, 0, False
