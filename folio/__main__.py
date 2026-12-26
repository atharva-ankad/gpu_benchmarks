import argparse
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Folio · local semantic retrieval")
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument(
        "--library", type=Path, default=Path(__file__).resolve().parents[1] / "private" / "folio"
    )
    args = parser.parse_args()
    os.environ.update(
        FOLIO_HOME=str(args.library.resolve()),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
        STREAMLIT_BROWSER_GATHER_USAGE_STATS="false",
    )
    from streamlit.web import cli

    sys.argv = [
        "streamlit",
        "run",
        str(Path(__file__).with_name("app.py")),
        "--server.address=127.0.0.1",
        f"--server.port={args.port}",
        "--server.headless=true",
        "--server.fileWatcherType=none",
        "--browser.gatherUsageStats=false",
        "--client.toolbarMode=minimal",
        "--client.showErrorDetails=none",
        "--server.maxMessageSize=48",
        "--theme.base=light",
    ]
    cli.main()


if __name__ == "__main__":
    main()
