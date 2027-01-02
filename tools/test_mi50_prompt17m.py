"""Check the production inverse rotary path and emit the gfx906 parity probe."""
import unittest
import mi50_prompt17m as probe


class Prompt17M(unittest.TestCase):
    def test_production(self):
        probe.host_test()

    def test_probe(self):
        src = probe.gpu()
        self.assertIn("void rows_f16_kernel(", src)
        self.assertIn("finish_kernel(float*", src)
        self.assertIn("prompt17m_kernel(const float*", src)
        self.assertIn("PASS prompt17m gfx906", src)


if __name__ == "__main__":
    unittest.main()
