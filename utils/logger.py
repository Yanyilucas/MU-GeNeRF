import sys
from datetime import datetime
import inspect
from colorama import init, Fore, Style # type: ignore

# Initialize colorama.
init(autoreset=True)

class Logger:
    """
    A static logger that prints colored logs by level in terminal.
    """
    
    # Define log levels and their colors.
    LEVELS = {
        'DEBUG': Fore.CYAN,
        'INFO': Fore.GREEN,
        'WARNING': Fore.YELLOW,
        'ERROR': Fore.RED,
        'CRITICAL': Fore.MAGENTA
    }
    
    # Define severity ordering.
    LEVEL_ORDER = ['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL']
    
    # Default log level.
    CURRENT_LEVEL = 'INFO'
    
    @classmethod
    def set_level(cls, level):
        """
        Set the current log level. Logs below this level are suppressed.
        
        :param level: Log level string (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        """
        level = level.upper()
        if level in cls.LEVEL_ORDER:
            cls.CURRENT_LEVEL = level
        else:
            cls.error(f"Invalid log level: {level}. Using default level DEBUG.")
    
    @classmethod
    def _should_log(cls, message_level):
        """
        Check whether a message at this level should be logged.
        
        :param message_level: Message level
        :return: Boolean indicating whether logging is allowed
        """
        return cls.LEVEL_ORDER.index(message_level) >= cls.LEVEL_ORDER.index(cls.CURRENT_LEVEL)
    
    @classmethod
    def _log(cls, level, message):
        """
        Internal method that emits the formatted log line.
        
        :param level: Log level
        :param message: Log message
        """
        if cls._should_log(level):
            color = cls.LEVELS.get(level, Fore.WHITE)
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            
            # Get caller filename and line number.
            frame = inspect.currentframe()
            outer_frames = inspect.getouterframes(frame)
            if len(outer_frames) > 2:
                caller = outer_frames[2]
                filename = caller.filename.split("/")[-1]
                lineno = caller.lineno
                location = f"{filename}:{lineno}"
            else:
                location = "unknown"
            
            formatted_message = f"{color}[{level}] [{timestamp}] [{location}] {message}{Style.RESET_ALL}"
            print(formatted_message)
    
    @classmethod
    def debug(cls, message):
        """Log debug information."""
        cls._log('DEBUG', message)
    
    @classmethod
    def info(cls, message):
        """Log general information."""
        cls._log('INFO', message)
    
    @classmethod
    def warning(cls, message):
        """Log warning information."""
        cls._log('WARNING', message)
    
    @classmethod
    def error(cls, message):
        """Log error information."""
        cls._log('ERROR', message)
    
    @classmethod
    def critical(cls, message):
        """Log critical error information."""
        cls._log('CRITICAL', message)

# Example usage.
if __name__ == "__main__":
    # Set log level (optional, default is DEBUG).
    Logger.set_level('DEBUG')  # Can be DEBUG, INFO, WARNING, ERROR, or CRITICAL.
    
    Logger.debug("This is a debug message.")
    Logger.info("This is an info message.")
    Logger.warning("This is a warning message.")
    Logger.error("This is an error message.")
    Logger.critical("This is a critical error message.")