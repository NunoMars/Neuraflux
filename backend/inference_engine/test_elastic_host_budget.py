import unittest
from .elastic_host_budget import choose_host_budget

class HostBudgetTest(unittest.TestCase):
    def test_exact_34b_admission(self):
        p=choose_host_budget([13771.7,13768.9,13766.8,13765,13773,13762],minimum_mib=8256,maximum_mib=8832,sidecar_mib=3008)
        self.assertEqual((p.total_mib,p.model_mib),(8832,5824))
    def test_dip_reduces_allocation(self):
        p=choose_host_budget([13800]*5+[13641],minimum_mib=8256,maximum_mib=8832,sidecar_mib=3008)
        self.assertEqual(p.total_mib,8704)
        self.assertGreaterEqual(p.min_available_mib-p.total_mib,4900)
    def test_budget_scales(self):
        for lo,hi,sidecar in [(1024,2048,0),(2048,4096,256),(4096,6144,1024),(5248,8192,1600),(8256,8832,3008)]:
            p=choose_host_budget([hi+5000]*6,minimum_mib=lo,maximum_mib=hi,sidecar_mib=sidecar)
            self.assertEqual(p.total_mib,hi)
            self.assertEqual(p.model_mib+p.sidecar_mib,hi)
    def test_reject_insufficient_or_invalid(self):
        with self.assertRaises(MemoryError):choose_host_budget([13000]*6,minimum_mib=8256,maximum_mib=8832,sidecar_mib=3008)
        for s in ([14000]*5,[14000]*5+[float('nan')],[14000]*5+[True]):
            with self.assertRaises(ValueError):choose_host_budget(s,minimum_mib=8256,maximum_mib=8832)
        with self.assertRaises(ValueError):choose_host_budget([14000]*6,minimum_mib=8256,maximum_mib=8832,reserve_mib=4096)
