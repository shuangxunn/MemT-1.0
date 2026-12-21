import contextlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

import watch_idle_gpus as watcher


GPU_CSV = (
    "0, GPU-a, NVIDIA H20, 1024, 97871, 5\n"
    "1, GPU-b, NVIDIA H20, 1, 97871, 0\n"
    "2, GPU-c, NVIDIA H20, 1025, 97871, 0\n"
    "3, GPU-d, NVIDIA H20, 1, 97871, 6\n"
)
SESSION = "11111111-1111-4111-8111-111111111111"


def snapshot(processes="GPU-b, 123\n"):
    return {"version": 1, "checked_at": watcher.now(),
            "gpus": watcher.parse_gpu_csv(GPU_CSV, processes)}


class GpuWatchTests(unittest.TestCase):
    def test_idle_requires_memory_utilization_and_no_process(self):
        self.assertEqual([gpu["index"] for gpu in watcher.idle_gpus(snapshot(), 1024, 5)], [0])
        self.assertEqual([gpu["index"] for gpu in watcher.idle_gpus(snapshot(""), 1024, 5)], [0, 1])

    def test_invalid_metrics_fail_closed(self):
        for invalid in ("N/A", "nan", "inf", "-1"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                watcher.parse_gpu_csv(GPU_CSV.replace("1024", invalid, 1), "")
        for records in ("", GPU_CSV + GPU_CSV, "0, GPU-a, H20, 1, 10, 101\n"):
            with self.subTest(records=records), self.assertRaises(ValueError):
                watcher.parse_gpu_csv(records, "")
        with self.assertRaises(ValueError):
            watcher.parse_gpu_csv(GPU_CSV, "GPU-unknown, 12\n")

    def test_remote_commands_are_scoped_to_memt_dev(self):
        command = watcher.ssh_command("zh@154.8.195.211", ["python3", "-c", "print('x')"])
        self.assertTrue(command[-1].startswith("docker exec -i memt-dev python3 "))
        self.assertIn("BatchMode=yes", command)
        with self.assertRaises(ValueError):
            watcher.ssh_command("-oProxyCommand=bad", ["python3"])

    def test_compute_query_failure_is_not_treated_as_idle(self):
        with mock.patch.object(watcher.subprocess, "run") as run:
            run.side_effect = [subprocess.CompletedProcess([], 0, GPU_CSV, ""),
                               subprocess.CalledProcessError(1, ["nvidia-smi"])]
            with self.assertRaises(subprocess.CalledProcessError):
                watcher.probe()

    def test_sync_checks_sha256(self):
        with mock.patch.object(watcher, "remote_run", return_value="wrong hash"):
            with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                watcher.sync_probe(watcher.DEFAULT_HOST)

    def test_defaults_match_request(self):
        args = watcher.parser().parse_args(["watch"])
        self.assertEqual((args.k, args.interval), (2, 180))
        self.assertEqual((args.max_memory_mib, args.max_utilization), (1024, 5))

    def test_session_lock_rejects_concurrent_watchers(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lock"
            with watcher.SessionLock(path):
                with self.assertRaises(RuntimeError):
                    with watcher.SessionLock(path):
                        self.fail("duplicate lock acquired")
            with watcher.SessionLock(path):
                pass

    def test_query_failures_and_shortages_retry_then_wake_once(self):
        with tempfile.TemporaryDirectory() as directory:
            args = watcher.parser().parse_args(["watch", "--session-id", SESSION,
                                                "--workspace", directory])
            with mock.patch.object(watcher, "sync_probe", return_value="hash"), \
                 mock.patch.object(watcher, "codex_binary", return_value="codex.exe"), \
                 mock.patch.object(watcher, "remote_probe", side_effect=[RuntimeError("SSH down"), snapshot(), snapshot("")]), \
                 mock.patch.object(watcher.time, "sleep") as sleep, \
                 mock.patch.object(watcher, "wake", return_value=0) as wake, \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(watcher.watch(args), 0)
                self.assertEqual(sleep.call_args_list, [mock.call(180), mock.call(180)])
                wake.assert_called_once()
                state = json.loads((Path(directory) / "MemT-1.0" / ".gpu-watch" / SESSION / "status.json").read_text())
                self.assertEqual(state["status"], "completed")

    def test_failed_wake_is_not_resubmitted(self):
        with tempfile.TemporaryDirectory() as directory:
            args = watcher.parser().parse_args(["watch", "-k", "1", "--session-id", SESSION,
                                                "--workspace", directory])
            with mock.patch.object(watcher, "sync_probe"), \
                 mock.patch.object(watcher, "codex_binary", return_value="codex.exe"), \
                 mock.patch.object(watcher, "remote_probe", return_value=snapshot()), \
                 mock.patch.object(watcher, "wake", return_value=1) as wake, \
                 mock.patch.object(watcher.time, "sleep") as sleep, \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(watcher.watch(args), 1)
                wake.assert_called_once()
                sleep.assert_not_called()

    def test_dry_run_never_submits_a_turn(self):
        with tempfile.TemporaryDirectory() as directory:
            args = watcher.parser().parse_args(["watch", "-k", "1", "--dry-run", "--session-id", SESSION,
                                                "--workspace", directory])
            with mock.patch.object(watcher, "sync_probe"), \
                 mock.patch.object(watcher, "remote_probe", return_value=snapshot()), \
                 mock.patch.object(watcher, "wake") as wake, \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(watcher.watch(args), 0)
                wake.assert_not_called()

    def test_wake_targets_explicit_session_and_passes_prompt_through_stdin(self):
        with tempfile.TemporaryDirectory() as directory:
            args = watcher.parser().parse_args(["watch", "-k", "1", "--session-id", SESSION,
                                                "--workspace", directory])
            args.codex_bin = "codex.exe"
            args.message = "中文 & $(literal)"
            with mock.patch.object(watcher.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)) as run:
                self.assertEqual(watcher.wake(args, snapshot(), snapshot()["gpus"][:1], Path(directory)), 0)
            command = run.call_args.args[0]
            self.assertIn(SESSION, command)
            self.assertNotIn("--last", command)
            self.assertNotIn("--dangerously-bypass-approvals-and-sandbox", command)
            self.assertEqual(command[-1], "-")
            self.assertIn(args.message, run.call_args.kwargs["input"].decode("utf-8"))


if __name__ == "__main__":
    unittest.main()
