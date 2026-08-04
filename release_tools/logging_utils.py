import os


class Logger:
    """Mirror stdout/stderr to a file while preserving console output."""

    def __init__(self, terminal, log_file_path):
        self.terminal = terminal
        os.makedirs(os.path.dirname(log_file_path), exist_ok=True)
        self.log = open(log_file_path, "a+", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.terminal.flush()
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()
