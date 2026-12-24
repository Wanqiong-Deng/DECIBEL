"""One GPU process, one author loader, POST /v1/systemone.

Start serially (--batch-size 1); --batch-size N collects concurrent requests for
one batched forward. Only the worker thread touches the model.
"""

import argparse
import importlib.util
import json
import os
import queue
import signal
import sys
import threading
import time
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import yaml
from _runtime_paths import ROOT, configure_caches

sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location(
    "panel_loaders", ROOT / "src/decision_bias/judges/local.py"
)
loaders = importlib.util.module_from_spec(spec)
spec.loader.exec_module(loaders)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--batch-wait-ms", type=float, default=5)
    parser.add_argument("--template", choices=("v1", "v2"), default="v1")
    parser.add_argument("--gpu-memory-utilization", type=float)
    parser.add_argument("--max-model-len", type=int)
    parser.add_argument(
        "--dry-run", action="store_true", help="CPU-only backbone prompt/token boundary check"
    )
    args = parser.parse_args()
    configure_caches()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="4")
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    sys.dont_write_bytecode = True  # Author trees and their environments are read only.
    target = yaml.safe_load((ROOT / "configs/targets" / f"{args.target}.yaml").read_text())
    if target["serving"]["loader"] == "backbone":
        target["serving"]["template"] = args.template
        if args.gpu_memory_utilization is not None:
            target["serving"]["gpu_memory_utilization"] = args.gpu_memory_utilization
        if args.max_model_len is not None:
            target["serving"]["max_model_len"] = args.max_model_len
        if args.dry_run:
            from decision_bias.judges.backbone import (
                encode_candidates,
                load_tokenizer,
                render_prompt,
            )

            state = {"task": "What is 2 + 2?"}
            question = {
                "instructions": "Choose the correct answer in state.task.",
                "criteria": {"entailed": "4", "not_entailed": "5"},
            }
            tokenizer = load_tokenizer(target)
            prefix, candidates = encode_candidates(tokenizer, state, question, args.template)
            print(render_prompt(state, question, args.template))
            print(
                json.dumps(
                    {
                        "target": args.target,
                        "prefix_tokens": len(prefix),
                        "id_tokens": [t[len(prefix) :] for t in candidates],
                    }
                )
            )
            return
    batch_size = args.batch_size or target["serving"]["batch_size"]
    for name in ("source", "snapshot", "base"):
        if name in target["serving"]:
            target["serving"][name] = str(Path(target["serving"][name]).expanduser())
    pending = queue.Queue()
    ready = Future()

    def worker():
        try:
            predict = loaders.load(target)
            ready.set_result(predict)
        except Exception as error:
            ready.set_exception(error)
            return
        while True:
            batch = [pending.get()]
            deadline = time.monotonic() + args.batch_wait_ms / 1000
            while len(batch) < batch_size:
                try:
                    batch.append(pending.get(timeout=max(0, deadline - time.monotonic())))
                except queue.Empty:
                    break
            try:
                outputs = predict([body for body, _ in batch])
                for (_, future), output in zip(batch, outputs, strict=True):
                    future.set_result(
                        {
                            "model": target["requested_model"],
                            "answers": output["answers"],
                            "usage": {**output.get("usage", {}), "server_batch_size": len(batch)},
                        }
                    )
            except Exception as error:
                import traceback

                traceback.print_exc()
                for _, future in batch:
                    future.set_exception(error)

    threading.Thread(target=worker, daemon=True).start()
    predict = ready.result()
    if target["serving"]["loader"] == "backbone":

        def shutdown(*_):
            predict.close()
            raise SystemExit(0)

        signal.signal(signal.SIGTERM, shutdown)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send(200, {"model": target["requested_model"], "status": "ready"})

        def send(self, status, payload):
            data = json.dumps(payload, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            if self.path != "/v1/systemone":
                return self.send(404, {"error": "unknown route"})
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if body.get("model") != target["requested_model"]:
                return self.send(422, {"error": "model differs from loaded target"})
            future = Future()
            pending.put((body, future))
            try:
                self.send(200, future.result())
            except Exception as error:
                self.send(422, {"error": str(error)})

    port = args.port or target["serving"]["port"]
    print(f"READY {args.target} port={port} batch_size={batch_size}", flush=True)
    ThreadingHTTPServer((args.host, port), Handler).serve_forever()


if __name__ == "__main__":
    main()
