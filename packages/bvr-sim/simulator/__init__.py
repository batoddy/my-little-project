"""bvr-sim: BVR simülatörü. Python'dan kullanım: from simulator import Sim (bkz. sim.py, examples/sablon.py)."""
from simulator.data import define_aircraft, define_missile
from simulator.sim import Sim

__all__ = ["Sim", "define_aircraft", "define_missile"]
