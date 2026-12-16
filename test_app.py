"""Verify split, example safety, and the real browser HTTP entry point."""
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import urlopen

from app import Benchmark, HOST, make_server


class AppTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Benchmark()
        cls.server = make_server(cls.model, 0)
        cls.worker = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.worker.start()
        cls.url = f"http://{HOST}:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.worker.join(timeout=5)

    def test_no_row_overlap_and_expected_total(self):
        self.assertFalse(set(self.model.train) & set(self.model.test))
        self.assertEqual(len(self.model.train) + len(self.model.test), 569)
        self.assertEqual(self.model.tn + self.model.fp + self.model.fn + self.model.tp, len(self.model.test))
        self.assertGreater(self.model.accuracy, self.model.baseline)

    def test_landing_page_and_selection(self):
        with urlopen(self.url, timeout=5) as response:
            self.assertEqual(response.status, 200)
            self.assertIn("Not for diagnosis", response.read().decode())
        with urlopen(self.url + "/?example=3", timeout=5) as response:
            self.assertIn('value="3" selected', response.read().decode())

    def test_false_negative_walkthrough(self):
        if not len(self.model.missed):
            self.skipTest("No false negative on this version's holdout")
        i = int(self.model.missed[0])
        with urlopen(self.url + f"/?example={i}", timeout=5) as response:
            document = response.read().decode()
        self.assertIn("Dataset label: <b>Malignant</b>", document)
        self.assertIn("Model label: <b>Benign</b>", document)

    def test_invalid_selection_is_not_reflected(self):
        with self.assertRaises(HTTPError) as error:
            urlopen(self.url + "/?example=%3Cscript%3E", timeout=5)
        self.assertEqual(error.exception.code, 400)
        self.assertNotIn("<script>", error.exception.read().decode())


if __name__ == "__main__":
    unittest.main()
