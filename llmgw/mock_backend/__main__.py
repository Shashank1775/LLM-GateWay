"""python -m llmgw.mock_backend --config config.yaml --id primary"""
from __future__ import annotations

import argparse
import os

import uvicorn

from .. import config as C
from .app import create_app


def main() -> None:
    ap = argparse.ArgumentParser(description="Mock OpenAI-compatible backend")
    ap.add_argument("--config", default=os.environ.get("LLMGW_CONFIG", "config.yaml"))
    ap.add_argument("--id", default=os.environ.get("LLMGW_ID", "primary"))
    args = ap.parse_args()
    cfg = C.load(args.config)
    me = C.find(cfg, "backends", args.id)
    uvicorn.run(create_app(cfg, args.id), host=cfg["bind_host"], port=C.port_of(me["url"]),
                log_level="warning", access_log=False)


if __name__ == "__main__":
    main()
