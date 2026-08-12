from types import SimpleNamespace
import argparse
import re

import torch

from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.contrastive_batch import ContrastiveBatch
from sglang.srt.speculative.contrastive_runtime import (
    BatchRoleState,
    BatchStateGuard,
    ContrastiveMethod,
    ContrastiveMethodConfig,
    ContrastiveScorer,
    ModelRole,
    RoleBatchStateGuard,
    SpeculativeSampler,
    sync_amateur_batch_state,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.sampling_utils import top_k_top_p_normalize_probs


class _Raises:
    def __init__(self, expected_exception, match=None):
        self.expected_exception = expected_exception
        self.match = match

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_type is None:
            raise AssertionError(f"{self.expected_exception.__name__} was not raised")
        if not issubclass(exc_type, self.expected_exception):
            return False
        if self.match is not None and not re.search(self.match, str(exc_value)):
            raise AssertionError(
                f"Exception message {exc_value!r} does not match {self.match!r}"
            )
        return True


class _PytestCompat:
    @staticmethod
    def raises(expected_exception, match=None):
        return _Raises(expected_exception, match=match)


pytest = _PytestCompat()


def _args(**overrides):
    values = dict(
        contrastive_method=None,
        speculative_algorithm=None,
        contrastive_amateur_model_path="amateur",
        contrastive_small_model_path="amateur",
        speculative_draft_model_path=None,
        contrastive_alpha=1.0,
        contrastive_temperature=1.0,
        contrastive_plausibility_threshold=0.1,
        contrastive_mode="contrastive",
        scd_enable_lazy_bonus_forward=False,
        scd_enable_speculative_lookahead=False,
        page_size=1,
        enable_dp_attention=False,
        dp_size=1,
        max_running_requests=None,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_explicit_method_normalizes_legacy_flags():
    args = _args(contrastive_method="lookahead_dcd")
    cfg = ContrastiveMethodConfig.from_server_args(args)

    assert cfg.method == ContrastiveMethod.LOOKAHEAD_DCD
    cfg.apply_explicit_method_to(args)

    assert args.speculative_algorithm == "SCD"
    assert args.scd_enable_lazy_bonus_forward is True
    assert args.scd_enable_speculative_lookahead is True
    ContrastiveMethodConfig.from_server_args(args).validate_server_args(args)


def test_legacy_method_aliases_map_to_canonical_methods():
    assert ContrastiveMethod.from_string("scd_opt") == ContrastiveMethod.LINEAR_DCD
    assert ContrastiveMethod.from_string("cos") == ContrastiveMethod.LOOKAHEAD_DCD
    assert (
        ContrastiveMethod.from_string("pure_contrastive") == ContrastiveMethod.PURE_CD
    )
    assert ContrastiveMethod.from_string("contrastive") == ContrastiveMethod.DCD


def test_legacy_methods_map_to_explicit_runtime_methods():
    assert (
        ContrastiveMethodConfig.from_server_args(
            _args(speculative_algorithm="PURE_CONTRASTIVE")
        ).method
        == ContrastiveMethod.PURE_CD
    )
    assert (
        ContrastiveMethodConfig.from_server_args(
            _args(
                speculative_algorithm="CONTRASTIVE",
                speculative_draft_model_path="draft",
            )
        ).method
        == ContrastiveMethod.DCD
    )
    assert (
        ContrastiveMethodConfig.from_server_args(
            _args(
                speculative_algorithm="SCD",
                scd_enable_lazy_bonus_forward=True,
            )
        ).method
        == ContrastiveMethod.LINEAR_DCD
    )
    assert (
        ContrastiveMethodConfig.from_server_args(
            _args(
                speculative_algorithm="SCD",
                scd_enable_lazy_bonus_forward=True,
                scd_enable_speculative_lookahead=True,
            )
        ).method
        == ContrastiveMethod.LOOKAHEAD_DCD
    )


def test_worker_import_paths_use_renamed_modules():
    assert (
        ContrastiveMethodConfig.from_server_args(
            _args(contrastive_method="dcd", speculative_draft_model_path="draft")
        ).method
        == ContrastiveMethod.DCD
    )
    assert (
        ContrastiveMethodConfig.from_server_args(
            _args(contrastive_method="linear_dcd")
        ).method
        == ContrastiveMethod.LINEAR_DCD
    )


def test_cli_accepts_canonical_and_alias_model_flags():
    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)

    canonical = parser.parse_args(
        [
            "--model-path",
            "target",
            "--contrastive-method",
            "pure_cd",
            "--contrastive-amateur-model-path",
            "amateur",
        ]
    )
    legacy = parser.parse_args(
        [
            "--model-path",
            "target",
            "--contrastive-method",
            "scd_opt",
            "--contrastive-small-model-path",
            "legacy-amateur",
        ]
    )

    assert canonical.contrastive_amateur_model_path == "amateur"
    assert legacy.contrastive_amateur_model_path == "legacy-amateur"


def test_removed_speculative_algorithms_are_not_available():
    for name in ("EAGLE_CD", "CD_EAGLE", "SD", "CASCADE", "SPEC_CASCADE"):
        assert not hasattr(SpeculativeAlgorithm, name)
        with pytest.raises(KeyError):
            SpeculativeAlgorithm.from_string(name)


def test_validation_rejects_known_unsupported_linear_modes():
    with pytest.raises(ValueError, match="page_size"):
        ContrastiveMethodConfig.from_server_args(
            _args(
                speculative_algorithm="SCD",
                scd_enable_lazy_bonus_forward=True,
                page_size=2,
            )
        ).validate_server_args(
            _args(
                speculative_algorithm="SCD",
                scd_enable_lazy_bonus_forward=True,
                page_size=2,
            )
        )

    with pytest.raises(ValueError, match="max_running_requests"):
        ContrastiveMethodConfig.from_server_args(
            _args(
                speculative_algorithm="SCD",
                scd_enable_lazy_bonus_forward=True,
                scd_enable_speculative_lookahead=True,
                max_running_requests=2,
            )
        ).validate_server_args(
            _args(
                speculative_algorithm="SCD",
                scd_enable_lazy_bonus_forward=True,
                scd_enable_speculative_lookahead=True,
                max_running_requests=2,
            )
        )


def test_scorer_preserves_legacy_small_only_alpha_behavior():
    small_logits = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    large_logits = torch.tensor([[9.0, 8.0]])
    scorer = ContrastiveScorer()

    out = scorer.compute(large_logits, small_logits, alpha=-5.0)

    assert torch.equal(out, small_logits)


def test_scorer_aligns_vocab_and_computes_contrastive_logits():
    large_logits = torch.tensor([[1.0, 2.0, 3.0]])
    small_logits = torch.tensor([[3.0, 2.0, 1.0, 0.0]])
    scorer = ContrastiveScorer()

    out = scorer.compute(large_logits, small_logits, alpha=0.5)
    expected = 1.5 * torch.log_softmax(large_logits, dim=-1) - 0.5 * torch.log_softmax(
        small_logits[:, :3], dim=-1
    )

    assert out.shape == (1, 3)
    assert torch.allclose(out, expected)


def test_sampler_greedy_accepts_all_and_requests_bonus():
    draft_tokens = torch.tensor([[99, 1, 2]])
    target_logits = torch.full((1, 2, 5), -10.0)
    target_logits[0, 0, 1] = 10.0
    target_logits[0, 1, 2] = 10.0

    accept_len, verified_id, needs_bonus = SpeculativeSampler.verify_greedy(
        draft_tokens, target_logits, bs=1, k=2
    )

    assert accept_len.tolist() == [2]
    assert verified_id.tolist() == [0]
    assert needs_bonus.tolist() == [True]


def test_sampler_greedy_returns_first_rejection_token():
    draft_tokens = torch.tensor([[99, 1, 2]])
    target_logits = torch.full((1, 2, 5), -10.0)
    target_logits[0, 0, 3] = 10.0

    accept_len, verified_id, needs_bonus = SpeculativeSampler.verify_greedy(
        draft_tokens, target_logits, bs=1, k=2
    )

    assert accept_len.tolist() == [0]
    assert verified_id.tolist() == [3]
    assert needs_bonus.tolist() == [False]


def test_filtered_probs_applies_top_p_to_every_position():
    logits = torch.log(
        torch.tensor(
            [
                [[0.55, 0.30, 0.15], [0.45, 0.35, 0.20]],
                [[0.60, 0.25, 0.15], [0.50, 0.30, 0.20]],
            ]
        )
    )

    probs = SpeculativeSampler._filtered_probs(
        logits, temperature=1.0, top_k=-1, top_p=0.7
    )

    assert probs.shape == logits.shape
    assert torch.allclose(probs.sum(dim=-1), torch.ones((2, 2)))
    assert torch.all(probs[..., 2] == 0)


def test_filtered_probs_supports_per_request_sampling_parameters():
    logits = torch.tensor(
        [
            [[0.0, 4.0, 1.0], [3.0, 0.0, 1.0]],
            [[2.0, 1.0, 0.0], [0.0, 1.0, 2.0]],
        ]
    )

    probs = SpeculativeSampler._filtered_probs(
        logits,
        temperature=torch.tensor([0.0, 1.0]),
        top_k=torch.tensor([-1, 2]),
        top_p=torch.tensor([1.0, 0.8]),
    )

    assert probs[0, 0].tolist() == [0.0, 1.0, 0.0]
    assert probs[0, 1].tolist() == [1.0, 0.0, 0.0]
    assert torch.allclose(probs[1].sum(dim=-1), torch.ones(2))
    assert torch.all((probs[1] > 0).sum(dim=-1) <= 2)


def test_filtered_probs_matches_joint_top_k_top_p_policy():
    logits = torch.log(torch.tensor([[0.40, 0.30, 0.20, 0.10]]))

    probs = SpeculativeSampler._filtered_probs(
        logits, temperature=1.0, top_k=2, top_p=0.5
    )

    # SGLang's joint filter computes the top-p prefix from the original
    # distribution and intersects it with top-k.  Applying top-k first and
    # renormalizing would incorrectly drop token 1 in this example.
    expected = torch.tensor([[4.0 / 7.0, 3.0 / 7.0, 0.0, 0.0]])
    assert torch.allclose(probs, expected)

    helper_probs = top_k_top_p_normalize_probs(
        torch.softmax(logits, dim=-1),
        torch.tensor([2]),
        torch.tensor([0.5]),
    )
    assert torch.allclose(helper_probs, expected)


def test_probabilistic_token_verification_preserves_filtered_target_distribution():
    # This is the one-step speculative-sampling identity: drawing x ~ q,
    # accepting with min(1, p(x)/q(x)), and otherwise drawing from (p-q)+
    # must produce p.  Use top-p here so the test also catches mismatched
    # proposal/verification filtering.
    torch.manual_seed(1234)
    num_samples = 100_000
    target_logits = torch.log(torch.tensor([[0.55, 0.30, 0.15]])).repeat(num_samples, 1)
    draft_logits = torch.log(torch.tensor([[0.10, 0.20, 0.70]])).repeat(num_samples, 1)
    draft_probs = SpeculativeSampler._filtered_probs(
        draft_logits, temperature=1.0, top_k=-1, top_p=0.7
    )
    proposal_tokens = torch.multinomial(draft_probs, num_samples=1).squeeze(-1)

    output_tokens, _ = SpeculativeSampler.verify_token_probabilistic(
        proposal_tokens,
        target_logits,
        draft_logits,
        temperature=1.0,
        top_k=-1,
        top_p=0.7,
    )

    empirical = torch.bincount(output_tokens, minlength=3).float() / num_samples
    expected = SpeculativeSampler._filtered_probs(
        target_logits[:1], temperature=1.0, top_k=-1, top_p=0.7
    )[0]
    assert torch.allclose(empirical, expected, atol=0.01)


def test_batch_state_guard_restores_on_exception():
    batch = SimpleNamespace(input_ids="target", seq_lens_sum=7)

    with pytest.raises(RuntimeError):
        with BatchStateGuard(batch, input_ids="amateur", missing="created"):
            assert batch.input_ids == "amateur"
            assert batch.missing == "created"
            raise RuntimeError("boom")

    assert batch.input_ids == "target"
    assert batch.seq_lens_sum == 7
    assert not hasattr(batch, "missing")


def test_role_batch_state_guard_captures_role_state_and_restores_target():
    batch = SimpleNamespace(
        input_ids="target-input",
        req_to_token_pool="target-pool",
        token_to_kv_pool_allocator="target-allocator",
        out_cache_loc="target-cache",
        seq_lens_sum=3,
    )
    role_state = BatchRoleState(
        role=ModelRole.AMATEUR,
        req_to_token_pool="amateur-pool",
        token_to_kv_pool_allocator="amateur-allocator",
        out_cache_loc="amateur-cache",
        seq_lens_sum=5,
    )

    with RoleBatchStateGuard(
        batch,
        role_state,
        capture=True,
        input_ids="amateur-input",
    ):
        assert batch.input_ids == "amateur-input"
        assert batch.req_to_token_pool == "amateur-pool"
        assert batch.token_to_kv_pool_allocator == "amateur-allocator"
        assert batch.out_cache_loc == "amateur-cache"
        batch.out_cache_loc = "new-amateur-cache"
        batch.seq_lens_sum = 11

    assert batch.input_ids == "target-input"
    assert batch.req_to_token_pool == "target-pool"
    assert batch.token_to_kv_pool_allocator == "target-allocator"
    assert batch.out_cache_loc == "target-cache"
    assert batch.seq_lens_sum == 3
    assert role_state.out_cache_loc == "new-amateur-cache"
    assert role_state.seq_lens_sum == 11


def test_sync_amateur_batch_state_persists_role_fields_without_tensor_sum():
    batch = SimpleNamespace(out_cache_loc="active-cache", seq_lens_sum=3)
    req_pool = object()
    kv_allocator = object()

    sync_amateur_batch_state(
        batch,
        req_to_token_pool=req_pool,
        token_to_kv_pool_allocator=kv_allocator,
        seq_lens_sum=11,
        activate_seq_lens_sum=True,
    )

    assert batch.small_out_cache_loc == "active-cache"
    assert batch.small_req_to_token_pool is req_pool
    assert batch.small_token_to_kv_pool_allocator is kv_allocator
    assert batch.small_seq_lens_sum == 11
    assert batch.seq_lens_sum == 11


class _FilterableSpecInfo:
    def __init__(self):
        self.values = torch.tensor([10, 20, 30])

    def filter_batch(self, new_indices, has_been_filtered=True):
        self.values = self.values[new_indices.cpu()]


def test_role_state_filter_updates_spec_info_and_indices():
    spec_info = _FilterableSpecInfo()
    role_state = BatchRoleState(
        role=ModelRole.EAGLE_DRAFT,
        req_pool_indices=torch.tensor([3, 5, 7]),
        output_ids=torch.tensor([11, 13, 17]),
        spec_info=spec_info,
    )

    role_state.filter_batch(torch.tensor([0, 2]), seq_lens_sum=9)

    assert role_state.req_pool_indices.tolist() == [3, 7]
    assert role_state.output_ids.tolist() == [11, 17]
    assert role_state.spec_info.values.tolist() == [10, 30]
    assert role_state.seq_lens_sum == 9


def test_contrastive_batch_small_alias_uses_auxiliary_role():
    batch = object.__new__(ContrastiveBatch)
    batch.role_states = {}
    batch.auxiliary_role = ModelRole.EAGLE_DRAFT
    draft_pool = object()
    batch.register_role_state(
        BatchRoleState(role=ModelRole.EAGLE_DRAFT, req_to_token_pool=draft_pool)
    )

    batch.small_req_pool_indices = torch.tensor([4])

    assert batch.small_req_to_token_pool is draft_pool
    assert batch.role_state(ModelRole.EAGLE_DRAFT).req_pool_indices.tolist() == [4]
    assert batch.role_state(ModelRole.AMATEUR).req_pool_indices is None


class _FakeReqToTokenPool:
    def __init__(self):
        self.free_slots = [3, 5, 7]
        self.req_to_token = torch.arange(100, dtype=torch.int64).reshape(10, 10)

    def alloc(self, need_size, reqs=None):
        ret = self.free_slots[:need_size]
        self.free_slots = self.free_slots[need_size:]
        return ret

    def free(self, free_index):
        if isinstance(free_index, list):
            self.free_slots.extend(free_index)
        else:
            self.free_slots.append(free_index)

    def available_size(self):
        return len(self.free_slots)


class _FakeTokenAllocator:
    def __init__(self):
        self.freed = []

    def free(self, token_indices):
        self.freed.extend(token_indices.cpu().tolist())


def test_role_req_slot_allocation_uses_pool_alloc():
    batch = object.__new__(ContrastiveBatch)
    batch.role_states = {}
    batch.auxiliary_role = ModelRole.EAGLE_DRAFT
    batch.device = torch.device("cpu")
    pool = _FakeReqToTokenPool()
    batch.register_role_state(
        BatchRoleState(role=ModelRole.EAGLE_DRAFT, req_to_token_pool=pool)
    )

    allocated = batch.alloc_role_req_slots(ModelRole.EAGLE_DRAFT, 2)

    assert allocated == [3, 5]
    assert pool.free_slots == [7]
    assert batch.role_state(ModelRole.EAGLE_DRAFT).req_pool_indices.tolist() == [3, 5]


def test_release_role_resources_returns_auxiliary_req_and_token_slots():
    batch = object.__new__(ContrastiveBatch)
    req_pool = _FakeReqToTokenPool()
    token_allocator = _FakeTokenAllocator()
    role_state = BatchRoleState(
        role=ModelRole.EAGLE_DRAFT,
        req_to_token_pool=req_pool,
        token_to_kv_pool_allocator=token_allocator,
        tree_cache=None,
    )
    req = SimpleNamespace(small_prefix_indices=[1, 2])

    batch._release_role_resources(
        role_state,
        req,
        req_pool_idx=5,
        seq_len=6,
        server_args=SimpleNamespace(page_size=1),
    )

    assert token_allocator.freed == [52, 53, 54, 55]
    assert req_pool.free_slots == [3, 5, 7, 5]


def test_filter_release_path_returns_finished_auxiliary_req_slot():
    batch = object.__new__(ContrastiveBatch)
    req_pool = _FakeReqToTokenPool()
    token_allocator = _FakeTokenAllocator()
    batch.req_to_token_pool = object()
    batch.seq_lens = torch.tensor([6], dtype=torch.int64)
    batch.role_states = {}
    batch.auxiliary_role = ModelRole.EAGLE_DRAFT
    batch.register_role_state(
        BatchRoleState(
            role=ModelRole.EAGLE_DRAFT,
            req_to_token_pool=req_pool,
            token_to_kv_pool_allocator=token_allocator,
            tree_cache=None,
            req_pool_indices=torch.tensor([5], dtype=torch.int64),
        )
    )
    req = SimpleNamespace(
        small_prefix_indices=[1, 2],
        finished=lambda: True,
    )

    batch._release_finished_role_resources([req], [0])

    assert token_allocator.freed == [52, 53, 54, 55]
    assert req_pool.free_slots == [3, 5, 7, 5]


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
