#!/usr/bin/env python
import asyncio
import importlib.util
import sys
import types
import unittest
from pathlib import Path

import uvloop


SCRIPT_PATH = Path(__file__).with_name("offline_smoke_generation.py")


def load_smoke_module():
    fake_sglang = types.ModuleType("sglang")
    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = object

    previous_sglang = sys.modules.get("sglang")
    previous_transformers = sys.modules.get("transformers")
    sys.modules["sglang"] = fake_sglang
    sys.modules["transformers"] = fake_transformers
    try:
        spec = importlib.util.spec_from_file_location(
            "dcd_offline_smoke_generation", SCRIPT_PATH
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        if previous_sglang is None:
            sys.modules.pop("sglang", None)
        else:
            sys.modules["sglang"] = previous_sglang
        if previous_transformers is None:
            sys.modules.pop("transformers", None)
        else:
            sys.modules["transformers"] = previous_transformers
    return module


class TestOfflineSmokeGeneration(unittest.TestCase):
    def test_sync_engine_gets_explicit_event_loop(self):
        module = load_smoke_module()
        observed = []

        class FakeEngine:
            def __init__(self, **engine_config):
                observed.append(("init", engine_config))
                # Match SGLang Engine startup, which can clear the main
                # thread's current loop before the synchronous generate call.
                asyncio.set_event_loop(None)

            def generate(self, *, prompt, sampling_params):
                observed.append(
                    ("generate", asyncio.get_event_loop(), prompt, sampling_params)
                )
                return {"text": "ok", "meta_info": {}}

            def shutdown(self):
                observed.append(("shutdown", asyncio.get_event_loop()))

        module.sgl.Engine = FakeEngine
        previous_policy = asyncio.get_event_loop_policy()
        asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
        asyncio.set_event_loop(None)
        try:
            with self.assertRaisesRegex(RuntimeError, "no current event loop"):
                asyncio.get_event_loop()

            response = module.run_engine_generation(
                engine_config={"model_path": "fixture"},
                prompt="hello",
                sampling_params={"temperature": 0},
            )

            self.assertEqual(response["text"], "ok")
            self.assertEqual(
                [entry[0] for entry in observed], ["init", "generate", "shutdown"]
            )
            event_loops = [observed[1][1], observed[2][1]]
            self.assertTrue(all(loop is event_loops[0] for loop in event_loops))
            self.assertTrue(event_loops[0].is_closed())
            with self.assertRaisesRegex(RuntimeError, "no current event loop"):
                asyncio.get_event_loop()
        finally:
            asyncio.set_event_loop(None)
            asyncio.set_event_loop_policy(previous_policy)

    def test_loop_closes_when_shutdown_raises(self):
        module = load_smoke_module()
        observed_loop = None

        class FakeEngine:
            def __init__(self, **_engine_config):
                asyncio.set_event_loop(None)

            def generate(self, **_request):
                nonlocal observed_loop
                observed_loop = asyncio.get_event_loop()
                return {"text": "ok"}

            def shutdown(self):
                raise RuntimeError("shutdown fixture")

        module.sgl.Engine = FakeEngine
        asyncio.set_event_loop(None)
        with self.assertRaisesRegex(RuntimeError, "shutdown fixture"):
            module.run_engine_generation(
                engine_config={}, prompt="hello", sampling_params={}
            )

        self.assertIsNotNone(observed_loop)
        self.assertTrue(observed_loop.is_closed())
        with self.assertRaisesRegex(RuntimeError, "no current event loop"):
            asyncio.get_event_loop()


if __name__ == "__main__":
    unittest.main()
