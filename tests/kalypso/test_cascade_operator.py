import math
import sys
import types
import unittest
from unittest.mock import patch

from vllm.kalypso.sem_ops.filters import CascadeOperator


class FakeLitellm:
    calls = []

    @classmethod
    def completion(cls, **kwargs):
        cls.calls.append(kwargs)
        top = [
            types.SimpleNamespace(token="true", logprob=math.log(0.95)),
            types.SimpleNamespace(token="false", logprob=math.log(0.05)),
        ]
        logprobs = types.SimpleNamespace(
            content=[
                types.SimpleNamespace(
                    token="true", logprob=math.log(0.95), top_logprobs=top
                )
            ]
        )
        choice = types.SimpleNamespace(
            message=types.SimpleNamespace(content="true"),
            logprobs=logprobs,
        )
        return types.SimpleNamespace(choices=[choice])


class CascadeOperatorTests(unittest.TestCase):
    def setUp(self):
        FakeLitellm.calls.clear()
        fake = types.ModuleType("litellm")
        fake.completion = FakeLitellm.completion
        self.fake = fake
        self.operator = CascadeOperator(
            "Is the claim supported?",
            model_name="Qwen/Qwen2.5-7B-Instruct",
            api_base="http://127.0.0.1:8004/v1",
            max_tokens=8,
            low_threshold=0.7,
            high_threshold=0.9,
        )

    def call(self):
        with patch.dict(sys.modules, {"litellm": self.fake}):
            return self.operator._call_vllm([{"role": "user", "content": "claim"}])

    def test_extracts_true_probability_and_passes_request(self):
        text, probs = self.call()
        self.assertEqual(text, "true")
        self.assertGreater(probs["true_prob"], 0.9)
        self.assertEqual(probs["top_token"], "true")
        call = FakeLitellm.calls[0]
        self.assertEqual(call["model"], "hosted_vllm/Qwen/Qwen2.5-7B-Instruct")
        self.assertEqual(call["api_base"], "http://127.0.0.1:8004/v1")
        self.assertEqual(call["api_key"], "EMPTY")
        self.assertTrue(call["logprobs"])
        self.assertEqual(call["top_logprobs"], 20)

    def test_thresholds_resolve_and_defer(self):
        _, probs = self.call()
        self.assertEqual(
            self.operator._resolve_with_thresholds(probs), (True, probs["true_prob"])
        )
        probs["true_prob"] = 0.8
        self.assertEqual(self.operator._resolve_with_thresholds(probs), (None, 0.8))
        probs["true_prob"] = 0.2
        self.assertEqual(self.operator._resolve_with_thresholds(probs), (False, 0.2))
