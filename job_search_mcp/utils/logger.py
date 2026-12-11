"""Structured logging to stderr; stdout carries the MCP stdio transport and must stay clean."""

import json
import logging
import sys
from typing import Any, Dict, Optional


class StructuredLogger:
    def __init__(self, name: str, level: int = logging.INFO):
        self.logger = logging.getLogger(name)
        self.logger.setLevel(level)
        self.logger.handlers.clear()
        self.logger.propagate = False
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
        self.logger.addHandler(handler)

    @staticmethod
    def _format(message: str, data: Dict[str, Any]) -> str:
        return json.dumps({"message": message, **data}, default=str) if data else message

    def info(self, message: str, **kwargs):
        self.logger.info(self._format(message, kwargs))

    def warning(self, message: str, **kwargs):
        self.logger.warning(self._format(message, kwargs))

    def debug(self, message: str, **kwargs):
        self.logger.debug(self._format(message, kwargs))

    def error(self, message: str, error: Optional[Exception] = None, **kwargs):
        if error:
            kwargs.update(error_type=type(error).__name__, error_message=str(error))
        self.logger.error(self._format(message, kwargs))


logger = StructuredLogger("job_search_mcp")
