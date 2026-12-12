"""Standard-library logging, so the project has no extra dependency for it."""

import logging
import sys

logging.basicConfig(
    stream=sys.stdout,
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s - %(message)s",
)
logger = logging.getLogger("supportdesk")
