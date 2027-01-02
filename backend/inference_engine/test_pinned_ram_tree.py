import unittest
from .pinned_ram_tree import PinnedRamMixin

class Dummy:
    def __init__(self):self.fallback=[]
    def _prefetch_next(self,key,using):self.fallback.append((key,using))
    def verify_tree(self,anchor,children):return self._ram_pin_rows
    def close(self):pass

class MockRoute(PinnedRamMixin,Dummy):pass

class PinnedRamTests(unittest.TestCase):
    def test_cpu_owns_single_position(self):
        x=MockRoute();x._next={'first':'cpu'};x.cpu_enabled=True;x.cpu_keys={'cpu'};x.ram_pin_async=True;x.enable_async=True;x.ram_pins={'cpu':(1,2)};x.device={}
        x._prefetch_next('first',5)
        self.assertEqual(x.fallback,[('first',5)]);self.assertEqual(x.ram_async_completed,0)
    def test_tree_width_reset(self):
        x=MockRoute();self.assertEqual(x.verify_tree(1,[(0,2),(1,3)]),3);self.assertEqual(x._ram_pin_rows,1)
