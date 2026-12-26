"""Wave 71 whitebox & policy regression tests for Key 13/19 RECOMPUTE optimizations."""
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREP_H = ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd/op_kernel/arch35_v2/prep_tile_v2.h"
TILING_CPP = ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd/op_host/op_tiling/flash_kda_cp_fwd_tiling.cpp"
BUDGET_H = ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd/op_host/cache_budget.h"
SESSION_PY = ROOT / "torch_custom/fla_npu/fla_npu/cp/session.py"


class TestWave71TrainRecompute(unittest.TestCase):
    def test_prep_tile_v2_invariants(self):
        v2_dir = PREP_H.parent
        src = "".join((v2_dir / n).read_text() for n in ("prep_v2_layout.h", "prep_v2_cube.h", "prep_v2_vec_p0.h", "prep_v2_vec_p2.h", "prep_tile_v2.h"))
        # #1: Double-buffered InvQUb/InvKUb at [247..247.5 KiB) with static_assert <= 248 KiB
        self.assertIn("kInvQUb1         = kSavedDPeer + 1U * kKiB;", src)
        self.assertIn("kInvKUb1         = kInvQUb1 + 256U;", src)
        self.assertIn("static_assert(kEnd <= 248U * 1024U", src)
        self.assertIn("PrepUbMap::InvQUb<WriteTrainAux>(inBank)", src)
        self.assertIn("PrepUbMap::InvKUb<WriteTrainAux>(inBank)", src)
        # #1: WaitFlag<MTE3_V>(0) unified after RunP0GateNormTreeCumsum (no pre-GateNorm WriteTrainAux stall)
        self.assertNotIn("if constexpr (WriteTrainAux) {\n                if (hasPrevP0) { WaitFlag<HardEvent::MTE3_V>(0); }", src)
        # #2: 32B alignment guard for DataCopy on trainQRstd/trainKRstd/trainBetaEff
        self.assertIn("const bool fullQkAligned = (validRows == kChunkRows) && ((qkRow & 7ULL) == 0ULL);", src)
        self.assertIn("const bool fullHAligned  = (validRows == kChunkRows) && ((hRow & 7ULL) == 0ULL);", src)
        # #3: Sync MTE3_V(7) removed from RunAsyncPostInvWriteback; dead kP2Work regions used (kP2BcastL / kP2TDiag)
        idx_post = src.index("void RunAsyncPostInvWriteback(")
        idx_post_end = src.index("void RunAivP0Batch(", idx_post)
        self.assertNotIn("WaitFlag<HardEvent::MTE3_V>(7)", src[idx_post:idx_post_end])
        self.assertIn("PrepUbMap::kP2BcastL + b * 2048U", src[idx_post:idx_post_end])
        # Killer A + Big Fish 1: no runtime if (qkLeader) or if (doNormQk) inside for(i=0..15) P0 Pass A loop
        idx_build = src.index("void RunP0BuildAndExportChunkImpl(")
        idx_burst1 = src.index("// MTE3 Burst 1", idx_build)
        self.assertNotIn("if (qkLeader)", src[idx_build:idx_burst1])
        self.assertNotIn("if (doNormQk)", src[idx_build:idx_burst1])
        # Killer B: no legacy mask=16 AscendC::Copy NZ->ND in RunAsyncPostInvWriteback
        self.assertNotIn("CopyRepeatParams cp{1, 1, 2, 1}", src[idx_post:idx_post_end])
        self.assertIn("DataCopy<uint16_t, DataCopyMode::DATA_BLOCK_COPY>(aqkNd + 0U", src[idx_post:idx_post_end])
        # Global Pure-FP32 AIV inversion permanently locked (BF16 Cube Schur T_10 dead path removed)
        self.assertNotIn("CubeSchurT10", src)
        self.assertNotIn("KCP_V2_CUBE_SCHUR_T10", src)
        self.assertNotIn("SchurMm1", src)
        self.assertIn("DataCopy<uint16_t, DataCopyMode::DATA_BLOCK_COPY>(akkNd + g * 256U + 0U", src)

    def test_r0_ring_hbm_reclaim_and_budget_decouple(self):
        tiling = TILING_CPP.read_text()
        vp = (ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd/op_kernel/v2_routing_policy.h").read_text()
        self.assertIn("const bool savedStateMrCap = savedMrPolicy && IsSavedStateMrPolicy(save);", tiling)
        self.assertIn("(save == SavePolicy::TRAIN_SAVED) || (save == SavePolicy::INFER_H)", vp)
        self.assertIn("if (V2CanReclaimRank0PrepCache(segments, hasTailSplit, stream, uHeads, r0WaveHeads))", tiling)
        self.assertIn("activeCacheAndScratch = r0Bytes;", tiling)
        self.assertIn("td->prepareCacheHeads = 0U;", tiling)
        self.assertIn("td->prepareCacheChunks = 0U;", tiling)

        sess = SESSION_PY.read_text()
        self.assertIn("if mr and saved and limit is not None:", sess)
        self.assertIn("saved_state_mr = self.saved_mr_level >= 1 and (", sess)

    def test_native_cache_budget_recompute_vs_saved_state(self):
        cpp = r"""
        #include "op_host/cache_budget.h"
        #include <cassert>
        #include <cstdio>
        using namespace KcpShmem;
        int main() {
            // RECOMPUTE (savedStateMr=false) shares full explicit 5120 MiB with INFER
            assert(ResolveCacheBudget(5120, false).limit == (5120ULL << 20));
            assert(ResolveCacheBudget(2560, false).limit == (2560ULL << 20));
            assert(ResolveCacheBudget(1280, false).limit == (1280ULL << 20));
            // TRAIN_SAVED / INFER_H (savedStateMr=true) strictly capped at 768 MiB
            assert(ResolveCacheBudget(5120, true).limit == (768ULL << 20));
            assert(ResolveCacheBudget(2560, true).limit == (768ULL << 20));
            assert(ResolveCacheBudget(1280, true).limit == (768ULL << 20));
            assert(ResolveCacheBudget(512, true).limit == (512ULL << 20));
            // Automatic mode (0) is 5120 MiB
            assert(ResolveCacheBudget(0, false).limit == (5120ULL << 20));
            assert(ResolveCacheBudget(0, true).limit == (5120ULL << 20));
            // Rank0Ring workspace for H=64, W=32 is ~74.75 MiB (vs ~2.33 GiB PrepareCache at 32K!)
            const uint64_t r0 = V2Rank0RingWorkspaceBytes(64U, 32U);
            const uint64_t prep32k = 64ULL * PrepareBytesPerHead(1024U) + 32ULL * kTailScratchPerWorkerBytes;
            assert(r0 < (80ULL << 20));
            assert(prep32k - r0 > (2200ULL << 20));
            std::puts("W71_NATIVE_BUDGET_OK");
            return 0;
        }
        """
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "t.cpp"
            exe = Path(tmp) / "t"
            src.write_text(cpp)
            subprocess.run(
                ["c++", "-std=c++17", "-I", str(ROOT / "fla/ops/ascendc/cp/flash_kda_cp_fwd"), str(src), "-o", str(exe)],
                check=True,
            )
            out = subprocess.check_output([str(exe)], text=True)
            self.assertIn("W71_NATIVE_BUDGET_OK", out)


if __name__ == "__main__":
    unittest.main()
