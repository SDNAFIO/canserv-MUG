"""
Console Logger Module

Simple logging system for the feature extraction pipeline.
"""

import logging
import io

# ANSI escape codes for colors
COLORS = {
    "bold_cyan": "\033[1m\033[36m",
    "bold_blue": "\033[1m\033[34m",
    "bold_magenta": "\033[1m\033[35m",
    "bold_white": "\033[1m\033[37m",
    "bold_black": "\033[1m\033[30m",
    "bold_green": "\033[1m\033[32m",
    "bold_yellow": "\033[1m\033[33m",
    "reset": "\033[0m"
}

# Configure basic logging
logging.basicConfig(
    format="%(asctime)s [%(name)-8s] %(levelname)s: %(message)s",
    level=logging.INFO,
    datefmt="%Y-%m-%d %H:%M:%S"
)

# Create specialized loggers
data_logger = logging.getLogger('data')
masking_logger = logging.getLogger('mask')


class TqdmToLogger(io.StringIO):
    """
    Output stream for tqdm which will output to logger module instead of stdout.
    """
    def __init__(self, logger, level=None):
        super(TqdmToLogger, self).__init__()
        self.logger = logger
        self.level = level or logging.INFO
        self.buf = ''

    def write(self, buf):
        self.buf = buf.strip('\r\n\t ')

    def flush(self):
        if self.buf:
            self.logger.log(self.level, self.buf)
