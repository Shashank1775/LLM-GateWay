"""python -m llmgw.gateway --config config.yaml --id gw-1"""
from __future__ import annotations

import argparse
import logging
import os

import uvicorn

from .. import config as C
from .app import create_app


def main() -> None:
    ap = argparse.ArgumentParser(description="LLM gateway node")
    ap.add_argument("--config", default=os.environ.get("LLMGW_CONFIG", "config.yaml"))
    ap.add_argument("--id", default=os.environ.get("LLMGW_ID", "gw-1"))
    args = ap.parse_args()
    cfg = C.load(args.config)
    me = C.find(cfg, "gateways", args.id)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    uvicorn.run(
        create_app(cfg, args.id),
        host=cfg["bind_host"],
        port=C.port_of(me["url"]),
        log_level="warning",
        access_log=False,
    )


if __name__ == "__main__":
    main()
