import unittest

import mi50_moe17m as m


class Moe17M(unittest.TestCase):
    def test_exact_host(self):
        m.host_test()

    def test_probe(self):
        probe = m.source(True)
        self.assertIn('PASS moe17m gfx906', probe)
        self.assertIn('moe17m::prepare<', probe)
        self.assertIn('f16_rows_kernel', probe)


if __name__ == '__main__':
    unittest.main()
