import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import patch

from fastapi import HTTPException

import server


class RealMarketSelectionTests(unittest.TestCase):
    def test_database_gate_releases_after_failed_download(self):
        entered, finish = Event(), Event()

        @server.database_operation("下载更新")
        def failed_download():
            entered.set()
            if not finish.wait(5):
                raise AssertionError("test did not release download")
            raise ValueError("download failed")

        with ThreadPoolExecutor(max_workers=1) as worker:
            running = worker.submit(failed_download)
            try:
                self.assertTrue(entered.wait(5))
                self.assertEqual(server.data_activity()["activity"], "下载更新")
                with self.assertRaises(HTTPException) as error:
                    server.data_status_api()
                self.assertEqual(error.exception.status_code, 409)
            finally:
                finish.set()
            with self.assertRaisesRegex(ValueError, "download failed"):
                running.result(timeout=5)
        self.assertEqual(server.data_activity()["activity"], "")
        with patch.object(server.data_provider, "data_status", return_value={}):
            self.assertIn("backtest_db_path", server.data_status_api())

    def test_run_endpoints_reject_missing_database_before_task_creation(self):
        req = server.BacktestRequest(strategy="example")
        with patch.dict(server.CONFIG, {"duckdb_path": ""}), patch.object(
            server.settings, "read_settings", return_value={}
        ), patch.object(server, "_create_task") as create_task:
            for run, payload in ((server.run_backtest, req),
                                 (server.run_backtest_async, req),
                                 (server.run_optimize, None)):
                with self.subTest(endpoint=run.__name__), self.assertRaises(HTTPException) as error:
                    run(payload)
                self.assertEqual(error.exception.status_code, 400)
                self.assertIn("真实行情 DuckDB", error.exception.detail)
        create_task.assert_not_called()

    def test_empty_configuration_requires_real_database(self):
        with patch.dict(server.CONFIG, {"duckdb_path": ""}), patch.object(
            server.settings, "read_settings", return_value={}
        ):
            with self.assertRaises(HTTPException) as error:
                server.run_demo_backtest()
        self.assertEqual(error.exception.status_code, 400)
        self.assertIn("真实日线", error.exception.detail)

    def test_demo_rejects_cloud_source_without_downloading(self):
        with patch.object(server.data_provider, "download_daily") as download:
            with self.assertRaises(HTTPException) as error:
                server.run_demo_backtest("iwa")
        download.assert_not_called()
        self.assertEqual(error.exception.status_code, 400)
