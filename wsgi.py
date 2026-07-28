"""WSGI entrypoint for production servers, e.g. ``gunicorn wsgi:app``.

The app (and its index) is built once at import, per worker process.
"""

import logging

from lumen_qa import Config, create_app

logging.basicConfig(level=logging.INFO)
app = create_app(Config.from_env())
