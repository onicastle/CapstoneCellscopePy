"""Start the CellScope server: python run.py [--port 8000]"""
import argparse
import os

import uvicorn

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--log-level", default=os.environ.get("CELLSCOPE_LOG_LEVEL", "info"),
                    choices=["debug", "info", "warning", "error"])
    args = ap.parse_args()
    os.environ["CELLSCOPE_LOG_LEVEL"] = args.log_level  # read by server.app at import
    uvicorn.run("server.app:app", host=args.host, port=args.port, log_level=args.log_level)
