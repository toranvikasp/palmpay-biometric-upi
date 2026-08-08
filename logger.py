import logging
import os
from logging.handlers import RotatingFileHandler
import threading

class PalmLogger:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(PalmLogger, cls).__new__(cls)
                cls._instance._setup()
            return cls._instance

    def _setup(self):
        self.logger = logging.getLogger("PalmPayUPI")
        self.logger.setLevel(logging.INFO)
        
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')

        # Console Handler
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        self.logger.addHandler(ch)

        # File Handler (Rotate at 5MB, keep 3 backups)
        log_file = "palm_pay.log"
        fh = RotatingFileHandler(log_file, maxBytes=5*1024*1024, backupCount=3)
        fh.setFormatter(formatter)
        self.logger.addHandler(fh)

    def info(self, msg): self.logger.info(msg)
    def warn(self, msg): self.logger.warning(msg)
    def error(self, msg): self.logger.error(msg)

logger = PalmLogger()
