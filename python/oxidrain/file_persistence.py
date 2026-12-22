# SPDX-License-Identifier: MIT
# Vendored from Drain3 0.9.11 (https://github.com/logpai/Drain3, MIT). Changes for oxidrain are marked "oxidrain:".

import os
import pathlib
import tempfile
import time

from oxidrain.persistence_handler import PersistenceHandler


class FilePersistence(PersistenceHandler):
    def __init__(self, file_path):
        self.file_path = file_path

    def save_state(self, state):
        # oxidrain: temp file + fsync + os.replace, so a crash never leaves a
        # truncated snapshot. Bounded retry: Windows raises PermissionError while AV holds the file.
        path = os.fspath(self.file_path)
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or ".", prefix=".oxidrain-", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(state)
                f.flush()
                os.fsync(f.fileno())
            for attempt in range(5):
                try:
                    os.replace(tmp, path)
                    return
                except PermissionError:
                    if attempt == 4:
                        raise
                    time.sleep(0.05 * 2 ** attempt)
        except BaseException:
            try:
                os.unlink(tmp)
            except FileNotFoundError:
                pass
            raise

    def load_state(self):
        if not os.path.exists(self.file_path):
            return None

        return pathlib.Path(self.file_path).read_bytes()
