import sys
import os
import logging
from enum import Enum
from typing import Optional, Any
from colored import Style, Fore
from tqdm import tqdm


class LogLevel(Enum):
    """
    Log levels in order of increasing verbosity.

    Note: In Python logging, lower numbers are MORE verbose.
    When you set a level, you see that level and all LESS verbose levels.
    """

    SILENT = 0  # No output
    ERROR = 1  # Only errors
    WARN = 2  # Warnings and errors
    INFO = 3  # General information (default)
    DEBUG = 4  # Debug information
    VERBOSE = 5  # Very detailed output (including task arguments)
    TRACE = 6  # Everything including internal details


class LogCategory(Enum):
    """Categories for different types of log messages"""

    GENERAL = "general"
    DATASET = "dataset"
    EVALUATION = "evaluation"
    TRAINING = "training"
    PERFORMANCE = "performance"
    COMPILATION = "compilation"
    STATS = "stats"
    SYSTEM = "system"


class ColoredFormatter(logging.Formatter):
    """Custom formatter that adds colors and category-based formatting"""

    def __init__(self, use_colors: bool = True):
        super().__init__()
        self.use_colors = use_colors and self._supports_color()

        # Category-specific colors
        self.category_colors = {
            LogCategory.GENERAL: Fore.WHITE,
            LogCategory.DATASET: Fore.MAGENTA,
            LogCategory.EVALUATION: Fore.BLUE,
            LogCategory.TRAINING: Fore.CYAN,
            LogCategory.PERFORMANCE: Fore.GREEN,
            LogCategory.COMPILATION: Fore.RED,
            LogCategory.STATS: Fore.LIGHT_GREEN,
            LogCategory.SYSTEM: Fore.LIGHT_GRAY,
        }

        # Level-specific colors and prefixes
        self.level_config = {
            logging.CRITICAL: {"color": Fore.RED, "prefix": "CRITICAL", "bold": True},
            logging.ERROR: {"color": Fore.RED, "prefix": "ERROR", "bold": True},
            logging.WARNING: {"color": Fore.YELLOW, "prefix": "WARN", "bold": True},
            logging.INFO: {"color": Fore.WHITE, "prefix": "INFO", "bold": False},
            logging.DEBUG: {"color": Fore.CYAN, "prefix": "DEBUG", "bold": False},
            # Custom levels for VERBOSE and TRACE
            25: {
                "color": Fore.LIGHT_GRAY,
                "prefix": "VERBOSE",
                "bold": False,
            },  # VERBOSE
            15: {"color": Fore.DARK_GRAY, "prefix": "TRACE", "bold": False},  # TRACE
        }

    def _supports_color(self) -> bool:
        """Check if the terminal supports color output"""
        return (
            hasattr(sys.stdout, "isatty")
            and sys.stdout.isatty()
            and os.environ.get("TERM") != "dumb"
            and os.environ.get("NO_COLOR") is None
        )

    def format(self, record):
        """Format the log record with colors and categories"""
        timestamp = self.formatTime(record, datefmt="%Y-%m-%d %H:%M:%S")
        level_config = self.level_config.get(
            record.levelno, self.level_config.get(logging.INFO, {"prefix": "LOG"})
        )
        level_prefix = level_config.get("prefix", "LOG")

        if not self.use_colors:
            return f"[{timestamp}] [{level_prefix}] {record.getMessage()}"

        # Build color string
        color_str = ""
        if hasattr(record, "category") and record.category in self.category_colors:
            color_str += self.category_colors[record.category]
        else:
            color_str += level_config["color"]

        # Add bold if needed
        bold = getattr(record, "bold", False) or level_config["bold"]
        if bold:
            color_str += Style.BOLD

        # Build prefix
        prefix_str = f"[{timestamp}] [{level_prefix}]"
        if hasattr(record, "prefix") and record.prefix:
            prefix_str += f" [{record.prefix}]"

        return f"{color_str}{prefix_str} {record.getMessage()}{Style.RESET}"


class TqdmLoggingHandler(logging.Handler):
    """Logging handler that works well with tqdm progress bars"""

    def __init__(self, stream=None):
        super().__init__()
        self.stream = stream or sys.stdout

    def emit(self, record):
        try:
            msg = self.format(record)
            tqdm.write(msg, file=self.stream)
            self.flush()
        except (KeyboardInterrupt, SystemExit):
            raise
        except:
            self.handleError(record)

    def flush(self):
        if self.stream and hasattr(self.stream, "flush"):
            self.stream.flush()


class Logger:
    """
    A comprehensive logging system with verbosity levels and automatic color management.
    Built on top of Python's logging module for better performance and thread safety.

    Usage:
        logger = Logger(LogLevel.INFO)
        logger.info("This is an info message")
        logger.debug("This won't show at INFO level")
        logger.error("This is an error", category=LogCategory.COMPILATION)
    """

    # Define custom log levels (lower number = more verbose in Python logging)
    VERBOSE_LEVEL = 8  # More verbose than DEBUG (10)
    TRACE_LEVEL = 5  # Most verbose

    def __init__(
        self,
        level: LogLevel = LogLevel.INFO,
        use_colors: bool = True,
        name: str = "lsfss",
    ):
        self.level = level
        self.use_colors = use_colors and self._supports_color()

        # Create the underlying Python logger
        self.logger = logging.getLogger(name)
        self.logger.setLevel(
            logging.DEBUG
        )  # Set to lowest level, we'll filter in handler

        # Clear any existing handlers
        self.logger.handlers.clear()

        # Add custom log levels
        logging.addLevelName(self.VERBOSE_LEVEL, "VERBOSE")
        logging.addLevelName(self.TRACE_LEVEL, "TRACE")

        # Create and configure handler
        # self.handler = logging.StreamHandler(sys.stdout)
        self.handler = TqdmLoggingHandler(sys.stdout)
        self.handler.setFormatter(ColoredFormatter(use_colors))

        # Set handler level based on our custom levels
        self.handler.setLevel(self._get_python_log_level(level))

        self.logger.addHandler(self.handler)

        # Prevent propagation to root logger
        self.logger.propagate = False

    def _supports_color(self) -> bool:
        """Check if the terminal supports color output"""
        return (
            hasattr(sys.stdout, "isatty")
            and sys.stdout.isatty()
            and os.environ.get("TERM") != "dumb"
            and os.environ.get("NO_COLOR") is None
        )

    def _get_python_log_level(self, level: LogLevel) -> int:
        """Convert our LogLevel to Python logging level"""
        level_map = {
            LogLevel.SILENT: logging.CRITICAL
            + 1,  # Higher than CRITICAL to silence everything
            LogLevel.ERROR: logging.ERROR,
            LogLevel.WARN: logging.WARNING,
            LogLevel.INFO: logging.INFO,
            LogLevel.DEBUG: logging.DEBUG,
            LogLevel.VERBOSE: self.VERBOSE_LEVEL,
            LogLevel.TRACE: self.TRACE_LEVEL,
        }
        return level_map.get(level, logging.INFO)

    def set_level(self, level: LogLevel):
        """Change the logging level"""
        self.level = level
        self.handler.setLevel(self._get_python_log_level(level))

    def _log(
        self,
        level: int,
        message: str,
        category: Optional[LogCategory] = None,
        bold: bool = False,
        prefix: Optional[str] = None,
        **kwargs,
    ):
        """Internal logging method"""
        # Create extra dict for custom attributes
        extra = {}
        if category:
            extra["category"] = category
        if bold:
            extra["bold"] = bold
        if prefix:
            extra["prefix"] = prefix

        if level == logging.WARNING:
            self.logger.warning(message, extra=extra, **kwargs)
        else:
            self.logger.log(level, message, extra=extra, **kwargs)

    # Public logging methods
    def error(self, message: str, category: Optional[LogCategory] = None, **kwargs):
        """Log an error message"""
        self._log(logging.ERROR, message, category, **kwargs)

    def warn(self, message: str, category: Optional[LogCategory] = None, **kwargs):
        """Log a warning message"""
        self._log(logging.WARNING, message, category, **kwargs)

    def info(self, message: str, category: Optional[LogCategory] = None, **kwargs):
        """Log an info message"""
        self._log(logging.INFO, message, category, **kwargs)

    def debug(self, message: str, category: Optional[LogCategory] = None, **kwargs):
        """Log a debug message"""
        self._log(logging.DEBUG, message, category, **kwargs)

    def verbose(self, message: str, category: Optional[LogCategory] = None, **kwargs):
        """Log a verbose message"""
        self._log(self.VERBOSE_LEVEL, message, category, **kwargs)

    def trace(self, message: str, category: Optional[LogCategory] = None, **kwargs):
        """Log a trace message"""
        self._log(self.TRACE_LEVEL, message, category, **kwargs)

    def add_file_handler(self, filename: str, level: Optional[LogLevel] = None):
        """Add a file handler for logging to file"""
        file_handler = logging.FileHandler(filename, encoding="utf-8")
        file_handler.setFormatter(
            ColoredFormatter(use_colors=False)
        )  # No colors in files

        if level:
            file_handler.setLevel(self._get_python_log_level(level))
        else:
            file_handler.setLevel(self.handler.level)

        self.logger.addHandler(file_handler)
        return file_handler

    def get_underlying_logger(self) -> logging.Logger:
        """Get the underlying Python logger for advanced usage"""
        return self.logger


# Global logger instance
_global_logger: Optional[Logger] = None


def get_logger() -> Logger:
    """Get the global logger instance"""
    global _global_logger
    if _global_logger is None:
        # Check for log level in environment variable (set by main.py before imports)
        log_level_str = os.environ.get("LSFSS_LOG_LEVEL", "info")
        log_level_map = {
            "silent": LogLevel.SILENT,
            "error": LogLevel.ERROR,
            "warn": LogLevel.WARN,
            "info": LogLevel.INFO,
            "debug": LogLevel.DEBUG,
            "verbose": LogLevel.VERBOSE,
            "trace": LogLevel.TRACE,
        }
        log_level = log_level_map.get(log_level_str.lower(), LogLevel.INFO)
        _global_logger = Logger(log_level)
    else:
        # Logger exists - verify it matches environment variable (in case it was reset)
        log_level_str = os.environ.get("LSFSS_LOG_LEVEL", "info")
        log_level_map = {
            "silent": LogLevel.SILENT,
            "error": LogLevel.ERROR,
            "warn": LogLevel.WARN,
            "info": LogLevel.INFO,
            "debug": LogLevel.DEBUG,
            "verbose": LogLevel.VERBOSE,
            "trace": LogLevel.TRACE,
        }
        expected_level = log_level_map.get(log_level_str.lower(), LogLevel.INFO)
        if _global_logger.level != expected_level:
            # Silently fix the mismatch - this can happen if something resets the logger level
            _global_logger.set_level(expected_level)
    return _global_logger


def set_log_level(level: LogLevel):
    """Set the global log level"""
    global _global_logger
    if _global_logger is None:
        _global_logger = Logger(level)
    else:
        _global_logger.set_level(level)


def init_logger(
    level: LogLevel = LogLevel.INFO,
    use_colors: bool = True,
    name: str = "shader_evaluator",
) -> Logger:
    """Initialize or reconfigure the global logger.

    If a logger already exists (created via get_logger() during module imports),
    this will update its configuration rather than replacing it.
    This ensures all module references remain valid.
    """
    global _global_logger
    if _global_logger is not None:
        old_level = _global_logger.level
        # Logger already exists (created during imports) - just update its config
        _global_logger.set_level(level)
        _global_logger.use_colors = use_colors
        # Recreate handler with new formatter if colors changed
        if _global_logger.handler:
            _global_logger.handler.setFormatter(ColoredFormatter(use_colors))
    else:
        # First initialization
        _global_logger = Logger(level, use_colors, name)
    return _global_logger


def add_file_logging(filename: str, level: Optional[LogLevel] = None):
    """Add file logging to the global logger"""
    logger = get_logger()
    return logger.add_file_handler(filename, level)


# Convenience functions for direct use
def error(message: str, **kwargs):
    get_logger().error(message, **kwargs)


def warn(message: str, **kwargs):
    get_logger().warn(message, **kwargs)


def info(message: str, **kwargs):
    get_logger().info(message, **kwargs)


def debug(message: str, **kwargs):
    get_logger().debug(message, **kwargs)


def verbose(message: str, **kwargs):
    get_logger().verbose(message, **kwargs)


def trace(message: str, **kwargs):
    get_logger().trace(message, **kwargs)
