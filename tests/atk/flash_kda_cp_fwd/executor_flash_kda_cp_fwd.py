"""ATK 3-role executor for multi-card flash_kda_cp_fwd (Wave 62, ABI v6, 23-Key, GVA).

Works cleanly inside Celery daemonic ForkPoolWorkers by delegating NPU execution to a
persistent torchrun worker pool over localhost TCP (reusing SHMEM sessions across cases).
Zero deprecated environment variables: all schedule options pass explicitly via case_spec.
"""

from __future__ import annotations

import atexit
import importlib.util
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch

_THIS_DIR = Path(__file__).resolve().parent
_REF_PY = _THIS_DIR / "scripts" / "flash_kda_cp_fwd_cpu.py"
_WORKER_PY = _THIS_DIR / "scripts" / "npu_pool_worker.py"


def _load_ref_module():
    spec = importlib.util.spec_from_file_location("flash_kda_cp_fwd_cpu_ref", str(_REF_PY))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_REF = _load_ref_module()
_REF.configure_cpu_threads(8)

try:
    from atk.configs.dataset_config import InputDataset
    from atk.configs.results_config import TaskResult
    from atk.tasks.api_execute import register
    from atk.tasks.api_execute.base_api import BaseApi
except ModuleNotFoundError as exc:
    if exc.name != "atk":
        raise
    InputDataset = TaskResult = BaseApi = object

    def register(_name):
        return lambda cls: cls

OP_NAME = "flash_kda_cp_fwd"


def _to_python(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().item() if value.numel() == 1 else value.detach().cpu().tolist()
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return value


def _extract_spec(input_data: InputDataset, task_result: TaskResult | None = None) -> dict[str, Any]:
    raw = _to_python(input_data.kwargs.get("case_spec"))
    if raw is None and task_result is not None:
        cc = getattr(task_result, "case_config", None)
        inputs = cc.get("inputs") if isinstance(cc, dict) else getattr(cc, "inputs", None)
        if inputs:
            for item in inputs:
                name = item.get("name") if isinstance(item, dict) else getattr(item, "name", None)
                if name == "case_spec":
                    raw = item.get("range_values") if isinstance(item, dict) else getattr(item, "range_values", None)
                    break
    if isinstance(raw, str):
        return json.loads(raw)
    if isinstance(raw, dict):
        return dict(raw)
    raise ValueError(f"Missing or invalid case_spec: {raw!r}; kwargs={list(input_data.kwargs.keys())}")


def _finite_tuple(outputs, *, golden: bool = False) -> tuple[torch.Tensor, ...]:
    if isinstance(outputs, torch.Tensor):
        outputs = (outputs,)
    visible = []
    for output in outputs:
        if output is None or not isinstance(output, torch.Tensor):
            continue
        check = output.detach()
        if check.is_floating_point() and not torch.isfinite(check.float()).all().item():
            raise RuntimeError("Output contains NaN or Inf")
        if golden and output.dtype == torch.float64:
            output = output.to(torch.float32)
        visible.append(output)
    return tuple(visible)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _SubprocessNpuPool:
    """Manages a persistent torchrun multi-card NPU pool via localhost TCP (Celery-safe)."""

    def __init__(self, *, trace_key: bool = False):
        self._pools: dict[int, tuple[subprocess.Popen, int, Path]] = {}
        self._trace_key = bool(trace_key) or os.environ.get("FLA_NPU_KCP_TRACE_KEY") == "1"
        atexit.register(self.close_all)

    def log_paths(self) -> dict[int, Path]:
        return {world: log_path for world, (_, _, log_path) in self._pools.items()}

    def _ensure_pool(self, world: int) -> tuple[int, Path]:
        if world in self._pools:
            proc, ctrl_port, log_path = self._pools[world]
            if proc.poll() is None:
                return ctrl_port, log_path
            del self._pools[world]

        # Close any other world-size pool first so cards never collide across CP4 <-> CP8.
        if self._pools:
            self.close_all()

        cards_env = os.environ.get("KCP_ATK_CARDS", "0,1,2,3")
        cards = [x.strip() for x in cards_env.split(",") if x.strip()]
        if len(cards) < world:
            raise RuntimeError(f"KCP_ATK_CARDS={cards_env!r} has fewer than world={world} cards")
        cards = cards[:world]

        ctrl_port = _find_free_port()
        rdzv_port = _find_free_port()
        owner_pid = os.environ.get("KCP_ATK_OWNER_PID") or str(os.getpid())
        cmd = [
            sys.executable, "-m", "torch.distributed.run",
            f"--nproc_per_node={world}",
            f"--master_port={rdzv_port}",
            str(_WORKER_PY),
            "--ctrl-port", str(ctrl_port),
            "--owner-pid", str(owner_pid),
            "--cards", *cards,
        ]
        tmp_dir = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
        tmp_dir.mkdir(parents=True, exist_ok=True)
        log_path = tmp_dir / f"kcp_atk_worker_{os.getpid()}_w{world}_{ctrl_port}.log"
        log_f = open(log_path, "wb")
        env = os.environ.copy()
        env["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(cards)
        env["OMP_NUM_THREADS"] = "8"
        env["MKL_NUM_THREADS"] = "8"
        env["OPENBLAS_NUM_THREADS"] = "8"
        if self._trace_key:
            env["FLA_NPU_KCP_TRACE_KEY"] = "1"
        proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True, env=env)
        log_f.close()
        self._pools[world] = (proc, ctrl_port, log_path)
        return ctrl_port, log_path

    def run_with_meta(
        self, spec: dict[str, Any], *, check_det: bool = False
    ) -> tuple[tuple[torch.Tensor, ...], dict[str, Any]]:
        world = int(spec.get("world", 4))
        ctrl_port, log_path = self._ensure_pool(world)
        tmp_dir = os.environ.get("TMPDIR") or tempfile.gettempdir()
        with tempfile.NamedTemporaryFile(dir=tmp_dir, prefix="kcp_atk_out_", suffix=".pt", delete=False) as tf:
            out_file = tf.name
        try:
            payload = (
                json.dumps({"cmd": "run", "spec": spec, "out_file": out_file, "check_det": check_det}) + "\n"
            ).encode("utf-8")
            deadline = time.time() + 120.0
            resp_line = ""
            while True:
                proc, _, _ = self._pools[world]
                if proc.poll() is not None:
                    tail = log_path.read_text(errors="replace")[-3000:] if log_path.exists() else ""
                    raise RuntimeError(f"NPU worker pool died (rc={proc.returncode}):\n{tail}")
                try:
                    with socket.create_connection(("127.0.0.1", ctrl_port), timeout=300.0) as s:
                        s.settimeout(300.0)
                        s.sendall(payload)
                        buf = bytearray()
                        while True:
                            ch = s.recv(4096)
                            if not ch:
                                break
                            buf.extend(ch)
                            if b"\n" in ch:
                                break
                        resp_line = buf.decode("utf-8").strip()
                        break
                except ConnectionRefusedError:
                    if time.time() >= deadline:
                        tail = log_path.read_text(errors="replace")[-3000:] if log_path.exists() else ""
                        raise TimeoutError(f"Timed out waiting for NPU worker pool on port {ctrl_port}:\n{tail}")
                    time.sleep(0.5)
            resp = json.loads(resp_line)
            if resp.get("status") != "ok":
                raise RuntimeError(f"NPU worker error on {spec.get('name')}: {resp}")
            outputs = torch.load(out_file, map_location="cpu", weights_only=False)
            meta = {
                "det": float(resp.get("det", 0.0)),
                "field_names": resp.get("field_names", []),
                "log_path": str(log_path),
            }
            return outputs, meta
        finally:
            try:
                os.remove(out_file)
            except OSError:
                pass

    def run_perf_sweep(self, spec: dict[str, Any], *, iters: int | None = None) -> dict[str, Any]:
        world = int(spec.get("world", 4))
        ctrl_port, log_path = self._ensure_pool(world)
        req_obj: dict[str, Any] = {"cmd": "perf_sweep", "spec": spec}
        if iters is not None:
            req_obj["iters"] = int(iters)
        payload = (json.dumps(req_obj) + "\n").encode("utf-8")
        deadline = time.time() + 120.0
        resp_line = ""
        while True:
            proc, _, _ = self._pools[world]
            if proc.poll() is not None:
                tail = log_path.read_text(errors="replace")[-3000:] if log_path.exists() else ""
                raise RuntimeError(f"NPU worker pool died (rc={proc.returncode}):\n{tail}")
            try:
                with socket.create_connection(("127.0.0.1", ctrl_port), timeout=600.0) as s:
                    s.settimeout(600.0)
                    s.sendall(payload)
                    buf = bytearray()
                    while True:
                        ch = s.recv(4096)
                        if not ch:
                            break
                        buf.extend(ch)
                        if b"\n" in ch:
                            break
                    resp_line = buf.decode("utf-8").strip()
                    break
            except ConnectionRefusedError:
                if time.time() >= deadline:
                    tail = log_path.read_text(errors="replace")[-3000:] if log_path.exists() else ""
                    raise TimeoutError(f"Timed out waiting for NPU worker pool on port {ctrl_port}:\n{tail}")
                time.sleep(0.5)
        resp = json.loads(resp_line)
        if resp.get("status") != "ok":
            raise RuntimeError(f"NPU worker perf_sweep error on {spec.get('name')}: {resp}")
        resp["log_path"] = str(log_path)
        return resp

    def run(self, spec: dict[str, Any]) -> tuple[torch.Tensor, ...]:
        outputs, _ = self.run_with_meta(spec, check_det=False)
        return outputs

    def close_all(self) -> None:
        for proc, ctrl_port, _ in list(self._pools.values()):
            try:
                with socket.create_connection(("127.0.0.1", ctrl_port), timeout=5.0) as s:
                    s.settimeout(5.0)
                    s.sendall(b'{"cmd":"stop"}\n')
                    try:
                        s.recv(1024)
                    except OSError:
                        pass
            except OSError:
                pass
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except OSError:
                    proc.terminate()
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except OSError:
                        proc.kill()
        self._pools.clear()


_NPU_POOL = _SubprocessNpuPool()


@register(f"executor_{OP_NAME}")
class FunctionApi(BaseApi):
    def __init__(self, task_result: TaskResult):
        super(FunctionApi, self).__init__(task_result)
        self._task_result = task_result
        self.is_benchmark_task = bool(getattr(task_result, "is_benchmark_task", True))
        self.high_precision = self.device == "cpu" and self.is_benchmark_task

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        spec = _extract_spec(input_data, self._task_result)
        if self.device in {"npu", "pyaclnn"}:
            outputs = _NPU_POOL.run(spec)
        elif self.device == "cpu":
            inp = _REF.make_kda_cp_inputs(spec)
            outputs = _REF.run_kda_cp_reference(inp, high_precision=self.high_precision, device="cpu")
        else:
            raise RuntimeError(f"Unsupported ATK device={self.device!r} for {OP_NAME}")
        return _finite_tuple(outputs, golden=(self.device != "npu"))
