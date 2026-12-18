"""Lightweight API tests for the VQA FastAPI backend."""

import os
import unittest

os.environ.setdefault("VQA_PRELOAD_MODELS", "0")

from fastapi.testclient import TestClient  # noqa: E402

from backend.main import app  # noqa: E402


class BackendSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_health_endpoint(self) -> None:
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "ok")
        self.assertIn("models_ready", body)
        self.assertIn("device", body)

    def test_samples_endpoint(self) -> None:
        resp = self.client.get("/api/samples")
        self.assertEqual(resp.status_code, 200)
        samples = resp.json()
        self.assertGreaterEqual(len(samples), 1)
        first = samples[0]
        img_resp = self.client.get(first["image_url"])
        self.assertEqual(img_resp.status_code, 200)
        self.assertEqual(img_resp.headers["content-type"], "image/jpeg")

    def test_root_serves_frontend_index(self) -> None:
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("Visual Question Answering", resp.text)

    def test_analyze_requires_input(self) -> None:
        resp = self.client.post("/api/analyze")
        self.assertEqual(resp.status_code, 400)


if __name__ == "__main__":
    unittest.main()
