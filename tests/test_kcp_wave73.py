# SPDX-License-Identifier: BSD-3-Clause
"""Wave 73 regression tests: 5120 MiB default cache budget (Opt A) + L1-Opt (1+2+4) + ABI lock."""
from pathlib import Path
import re
import subprocess
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from test_kcp_contract import ROOT, ascendc, metadata, shmem
from test_kcp_wave45 import native_budgets

OP_ROOT = ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd"
BUDGET_H = OP_ROOT / "op_host/cache_budget.h"
TILING_CPP = OP_ROOT / "op_host/op_tiling/flash_kda_cp_fwd_tiling.cpp"
MR_H = OP_ROOT / "op_kernel/arch35/multiroot_striped_tree.h"
SLOT_H = OP_ROOT / "op_kernel/slot_transport.h"
SHMEM_COMMON_CPP = ROOT / "torch_custom/fla_npu/csrc/kcp_shmem/shmem_session_common.cpp"
SESSION_API_H = ROOT / "torch_custom/fla_npu/csrc/include/kcp_shmem/session_api.h"


class TestWave73BudgetAndL1Opt(unittest.TestCase):
    def test_h128_32k_and_h64_64k_single_batch_and_train_saved_768m_cap(self):
        self.assertEqual(shmem._FULL_MR_MB, 5120)
        self.assertEqual(shmem._AUTO_CACHE_MB, 5120)
        self.assertEqual(shmem._SAVED_MR_MB, 768)

        with patch.object(ascendc, "_stable", NS(_nowait_allowed=lambda: False), create=True):
            state = shmem._ShmemState(
                7, NS(npu_stream=1), "cpu", None, (), exchange_mode=6, host=None,
                supports_training_caches=True, platform_limits=(True, 32, 16 << 20),
                saved_mr_level=2,
            )
            cp = shmem.FlashKdaCpSession(state, 0, 64, 128, local_world_size=8, mr_tree=True, mr_radix4=True)
            self.assertTrue(cp._auto_cache)
            self.assertEqual(cp._max_cache_mb, 5120)

            rows, expected = [], []
            cases = [
                # (heads, tokens, save_training, disable_recompute, return_inter, max_cache_mb, exp_algo, exp_bh, exp_fit)
                (128, 32768, False, False, False, None, shmem._NORMAL, 128, 128),
                (64, 65536, False, False, False, None, shmem._NORMAL, 64, 64),
                # Opt A locks min(workers, fit) on overflow: H=128 T=65536 auto -> bh=32 (4 batches)
                (128, 65536, False, False, False, None, shmem._RANGE, 32, 32),
                # Explicit 5120 MiB disables auto-clamp -> bh=64 (2 batches)
                (128, 65536, False, False, False, 5120, shmem._RANGE, 64, 71),
                # RECOMPUTE auto shares 5120 MiB -> H=128 T=32768 single batch bh=128
                (128, 32768, True, False, False, None, shmem._RANGE, 128, 128),
                # TRAIN_SAVED explicit 5120 MiB stays strictly capped at 768 MiB -> H=128 T=32768 bh=16
                (128, 32768, True, True, False, 5120, shmem._RANGE, 16, 20),
                # INFER_H explicit 5120 MiB stays strictly capped at 768 MiB -> H=64 T=32768 bh=16
                (64, 32768, False, False, True, 5120, shmem._RANGE, 16, 20),
            ]
            for h, t, st, dr, inter, mb, exp_algo, exp_bh, exp_fit in cases:
                cp._auto_cache = mb is None
                cp._max_cache_mb = 5120 if mb is None else mb
                meta = metadata.build_contiguous_metadata([0, t * 64], rank=1, world_size=64)
                batch = NS(session=cp, metadata=meta, exchange_mode=6)
                wire, chunks, sig = state.resolve_protocol(
                    h, batch, save_training=st, disable_recompute=dr,
                    return_intermediate_states=inter, safe_gate=True, lower_bound=-5.0,
                    use_gate_in_kernel=True, use_qk_l2norm_in_kernel=True,
                    use_beta_sigmoid_in_kernel=True,
                )
                algo = (wire >> 37) & 15
                bh = (wire >> 20) & 255
                self.assertEqual(algo, exp_algo, f"case={(h, t, st, dr, inter, mb)}")
                self.assertEqual(bh, exp_bh, f"case={(h, t, st, dr, inter, mb)}")
                self.assertEqual(sig[5], exp_bh)
                saved_state = int(dr or inter)
                rows.append(f"{wire} {h} {t} {saved_state} {int(bool(chunks))}\n")
                expected.append(f"{exp_fit} {exp_bh}")

        self.assertEqual(native_budgets(rows), expected)

    def test_native_c_budget_alignment_and_v2_fit(self):
        cpp = r"""
        #include "op_host/cache_budget.h"
        #include <cassert>
        #include <cstdio>
        using namespace KcpShmem;
        int main() {
            static_assert(kFullMrMb == 5120U);
            static_assert(kAutoCacheMb == 5120U);
            static_assert(kSavedMrMb == 768U);
            constexpr uint64_t reserve = 16ULL << 20;
            constexpr uint64_t fixed32 = reserve + 32ULL * kTailScratchPerWorkerBytes;
            // H=128 T=32768 fits single-batch V1 & V2 inside 5120 MiB
            const auto autoB = ResolveCacheBudget(0, false);
            assert(autoB.automatic && autoB.limit == (5120ULL << 20));
            assert(autoB.fitHeads(fixed32, PrepareBytesPerHead(1024U), 128U, 32U, true) == 128U);
            assert(reserve + V2Cache3ZoneWorkspaceBytes(128U, 1024U, 32U) <= autoB.limit);
            // H=64 T=65536 fits single-batch V1 & V2 inside 5120 MiB
            assert(autoB.fitHeads(fixed32, PrepareBytesPerHead(2048U), 64U, 32U, true) == 64U);
            assert(reserve + V2Cache3ZoneWorkspaceBytes(64U, 2048U, 32U) <= autoB.limit);
            // H=128 T=65536 auto keeps Opt A min(workers, fit) == 32; explicit 5120 allows fit == 71
            assert(autoB.fitHeads(fixed32, PrepareBytesPerHead(2048U), 128U, 32U, true) == 32U);
            const auto exp5120 = ResolveCacheBudget(5120U, false);
            assert(!exp5120.automatic && exp5120.fitHeads(fixed32, PrepareBytesPerHead(2048U), 128U, 32U, true) == 71U);
            // TRAIN_SAVED / INFER_H strictly capped at 768 MiB
            assert(ResolveCacheBudget(5120U, true).limit == (768ULL << 20));
            assert(ResolveCacheBudget(768U, true).limit == (768ULL << 20));
            std::puts("W73_NATIVE_5120M_OK");
            return 0;
        }
        """
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "w73.cpp"
            exe = Path(tmp) / "w73"
            src.write_text(cpp)
            subprocess.run(
                ["c++", "-std=c++17", "-I", str(OP_ROOT), str(src), "-o", str(exe)],
                check=True,
            )
            out = subprocess.check_output([str(exe)], text=True)
            self.assertIn("W73_NATIVE_5120M_OK", out)

    def test_l1_opt_124_and_abi_qp_env_invariants(self):
        mr = MR_H.read_text(encoding="utf-8")
        slot = SLOT_H.read_text(encoding="utf-8")
        tiling = TILING_CPP.read_text(encoding="utf-8")
        shmem_cpp = SHMEM_COMMON_CPP.read_text(encoding="utf-8")
        api_h = SESSION_API_H.read_text(encoding="utf-8")

        # L1-Opt 1 + 2 + 4 active by default
        self.assertIn("#define KCP_L1_OPT1_STAGEB_FOLD 1", mr)
        self.assertIn("#define KCP_L1_OPT2_MTE_BCAST 1", mr)
        self.assertIn("#define KCP_L1_OPT4_UDMA_MQP_BATCH 1", mr)
        self.assertIn("void PutBroadcastMtePipelined(", slot)
        self.assertIn("void PublishMtePeersBatch(", slot)
        self.assertIn("void PutBatchUdmaParallelAndPublish(", slot)

        # ABI=6, PROTOCOL_WORDS=27, QP=1, 0 ghost env in op_host
        self.assertEqual(shmem.PROTOCOL_WORDS, 27)
        self.assertIn("KCP_HOST_ABI_VERSION = 6", api_h)
        self.assertIn("aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 1U);", shmem_cpp)
        envs = set(re.findall(r'getenv\("([^"]+)"\)', tiling))
        self.assertEqual(envs, {"FLA_NPU_KCP_TRACE_KEY"})


if __name__ == "__main__":
    unittest.main()
