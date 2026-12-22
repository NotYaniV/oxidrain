# SPDX-License-Identifier: MIT
# Vendored from Drain3 0.9.11 (https://github.com/logpai/Drain3, MIT). Changes for oxidrain are marked "oxidrain:".

from abc import ABC, abstractmethod


class PersistenceHandler(ABC):

    @abstractmethod
    def save_state(self, state):
        pass

    @abstractmethod
    def load_state(self):
        pass
