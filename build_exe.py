
import os
import subprocess
import sys

HEAVY = ["torch", "transformers", "peft"]


def main():
    cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--onefile", "--noconsole", "--name", "DataForge",
           "--add-data", "dataforge.py" + os.pathsep + "."]
    if "--with-torch" not in sys.argv:
        for name in HEAVY:
            cmd += ["--exclude-module", name]
    cmd.append("dataforge.py")
    subprocess.check_call(cmd, cwd=os.path.dirname(os.path.abspath(__file__)))


if __name__ == "__main__":
    main()
