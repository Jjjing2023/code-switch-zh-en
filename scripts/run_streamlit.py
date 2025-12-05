"""Launch the Streamlit UI for the code-switch RAG app."""

import shutil
import subprocess
import sys
from pathlib import Path


def main() -> None:
    app_path = Path(__file__).resolve().parents[1] / "src" / "ui" / "streamlit_app.py"
    streamlit_cmd = shutil.which("streamlit")

    if streamlit_cmd:
        cmd = [streamlit_cmd, "run", str(app_path)]
    else:
        cmd = [sys.executable, "-m", "streamlit", "run", str(app_path)]

    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
