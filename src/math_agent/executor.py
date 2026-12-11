"""Async persistent worker pool with concurrency admission, deadlines, and kill-on-timeout."""

import asyncio
import atexit
import json
import os
import sys
from contextlib import suppress

STREAM_LIMIT = 4 * 1024 * 1024


class Executor:
    def __init__(self, max_workers=2, timeout=30):
        self.semaphore = asyncio.Semaphore(max_workers)
        self.timeout = timeout
        self.active = set()
        self._idle = []
        atexit.register(self._kill_all_sync)

    async def _spawn(self):
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        return await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "math_agent.worker",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=STREAM_LIMIT,
            env=env,
        )

    async def _acquire_worker(self):
        while self._idle:
            process = self._idle.pop()
            if process.returncode is None and process.stdin and not process.stdin.is_closing():
                return process
        return await self._spawn()

    @staticmethod
    async def _terminate(process):
        if process.returncode is None:
            with suppress(ProcessLookupError):
                process.kill()
        with suppress(Exception):
            await process.wait()

    def _kill_all_sync(self):
        for process in list(self._idle) + list(self.active):
            if process.returncode is None:
                with suppress(Exception):
                    process.kill()
        self._idle.clear()

    async def close(self):
        workers = list(self._idle) + list(self.active)
        self._idle.clear()
        for process in workers:
            await self._terminate(process)

    async def run(self, payload):
        encoded = (json.dumps(payload, ensure_ascii=True) + "\n").encode("ascii")
        async with self.semaphore:
            process = await self._acquire_worker()
            self.active.add(process)
            reusable = False
            try:

                async def exchange():
                    process.stdin.write(encoded)
                    await process.stdin.drain()
                    return await process.stdout.readline()

                line = await asyncio.wait_for(exchange(), timeout=self.timeout)
                if not line:
                    await self._terminate(process)
                    return {
                        "ok": False,
                        "code": "worker_terminated",
                        "message": "Worker exited before returning a result",
                    }
                result = json.loads(line)
                reusable = True
                return result
            except TimeoutError:
                await self._terminate(process)
                return {
                    "ok": False,
                    "code": "timeout",
                    "message": "Symbolic computation exceeded the time limit",
                }
            except asyncio.CancelledError:
                await self._terminate(process)
                raise
            except (ValueError, UnicodeError, OSError):
                await self._terminate(process)
                return {
                    "ok": False,
                    "code": "invalid_worker_result",
                    "message": "Worker communication failed or returned invalid JSON",
                }
            finally:
                self.active.discard(process)
                if reusable and process.returncode is None:
                    self._idle.append(process)
