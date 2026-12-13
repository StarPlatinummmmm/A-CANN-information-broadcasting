from pathlib import Path
import json,numpy as np
class DefaultConfig:
    def __init__(self):
        self.__dict__.update(json.loads((Path(__file__).resolve().parents[1]/"circuit.json").read_text()))
        self.loc_land=np.asarray(self.loc_land)
