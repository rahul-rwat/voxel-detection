"""
Utility functions and classes.
"""
import logging
import sys
from functools import wraps

class ErrorHandler:
    """A simple error handling class."""
    def __init__(self, logger):
        self.logger = logger

    def handle_exceptions(self, func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                self.logger.error(f"Exception in {func.__name__}: {e}", exc_info=True)
        return wrapper
        
    def log_error(self, message):
        self.logger.error(message)

def setup_logging(name: str, level: str = "INFO") -> logging.Logger:
    """Sets up a structured logger."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger

class ConfigManager:
    """Manages application configuration."""
    pass

