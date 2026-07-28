"""Entrypoint: ``python -m lumen_qa`` (also the ``lumen-qa`` console script)."""

import logging

from .app import create_app
from .config import Config


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    cfg = Config.from_env()
    create_app(cfg).run(host=cfg.host, port=cfg.port)


if __name__ == "__main__":
    main()
