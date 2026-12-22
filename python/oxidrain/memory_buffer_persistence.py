# SPDX-License-Identifier: MIT
# Vendored from Drain3 0.9.11 (https://github.com/logpai/Drain3, MIT). Changes for oxidrain are marked "oxidrain:".

from oxidrain.persistence_handler import PersistenceHandler


class MemoryBufferPersistence(PersistenceHandler):
    def __init__(self):
        self.state = None

    def save_state(self, state):
        self.state = state

    def load_state(self):
        return self.state