// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Clean-Sheet V2.1 PrepTile Micro-Kernel:
//   - P0: 5-stage deterministic Hillis-Steele tree Cumsum + CACHE_MODE_DISABLE raw streaming
//   - P2: Batch=2 Pairs double-buffered (same-Head across-Chunk) + 100%-SIMD (64 FP32) batch inverse
//         (Step 1: 60 full-width MulAdd/Chunk; Step 2: 8x8 DIST_E2B_B32+DIST_BLK 96 full-width MulAdd/Chunk)
//   - PreMerge64: Double-Negative Case A in-place Cube L0C accumulation (direct GM 3-Zone Fixpipe)
//                 + V2.1 key-path unload (Qbar_1'/Kbar_0'/A_qk moved after SetFlag(kInvReady))
//                 + Compile-time Single-Quantization Fuse toggle (KCP_V2_SINGLE_QUANT_FUSE)
//   - Zero-branch compile-time gate specialization: Key 0 (Bounded+L2), Key 6 (DirectLog+RawQk), Key 8 (Softplus+L2)
//   - Strictly 6 Hardware Mode-4 Flags (F0..F2 slot 0, F4..F6 slot 1), UB <= 224/248 KiB, L1 <= 368/512 KiB, 0-Spill.
#pragma once

#include <cstdint>
#include "kernel_operator.h"
#include "cache_3zone_v2.h"

#ifndef KCP_V2_SINGLE_QUANT_FUSE
#define KCP_V2_SINGLE_QUANT_FUSE 0
#endif

#ifndef KCP_V2_BYPASS_COLD_L2
#define KCP_V2_BYPASS_COLD_L2 1
#endif

#ifndef KCP_V2_CUBE_SCHUR_T10
#define KCP_V2_CUBE_SCHUR_T10 0
#endif

#ifndef KCP_V2_SMART_ZONEH_BYPASS
#define KCP_V2_SMART_ZONEH_BYPASS 1
#endif


namespace KcpV2 {

enum class GateKindV2 : uint32_t {
    BoundedSigmoid = 0, // Key 0
    DirectLog      = 1, // Key 6
    Softplus       = 2, // Key 8
};

constexpr uint32_t kPrepKeyFlex = 0xFFU;

// Compile-time specialization traits for StaticMath keys 0..11 + runtime FlexMath (0xFFU).
// Key 0 (!kFlex, !kGuard, !kCaptureDiag) stays 100% bit-identical to Phase B1 Rev 4.
template <uint32_t KeyId>
struct PrepKeyTraits {
    static_assert(KeyId < 12U || KeyId == kPrepKeyFlex, "PrepKeyTraits requires KeyId in 0..11 or kPrepKeyFlex");
    static constexpr uint32_t kKeyId = KeyId;
    static constexpr bool kFlex = (KeyId == kPrepKeyFlex);
    static constexpr GateKindV2 kGate = kFlex ? GateKindV2::BoundedSigmoid : static_cast<GateKindV2>(KeyId / 4U);
    static constexpr bool kNormalizeQK = kFlex ? true : ((KeyId & 2U) == 0U);
    static constexpr bool kSigmoidBeta = kFlex ? true : ((KeyId & 1U) == 0U);
    static constexpr bool kCaptureDiag = (KeyId != 0U);
    static constexpr bool kGuard = (KeyId != 0U);
    static constexpr bool kGuardNeedsVecCheck =
        kGuard && (kFlex || kGate != GateKindV2::BoundedSigmoid || !kSigmoidBeta);
    static constexpr bool kCubeSchurT10 = (KCP_V2_CUBE_SCHUR_T10 != 0);
};

// ============================================================================
// PrepTile V2.1 Strict Byte-Budget Tables (verified by static_assert)
// ============================================================================
struct PrepUbMap {
    static constexpr uint32_t kKiB = 1024U;

    // [0 .. 32 KiB): g_fp32 Ping-Pong (2 x 16 KiB: even [32,64] + odd [32,64])
    static constexpr uint32_t kG           = 0U;
    static constexpr uint32_t kGSlotBytes  = 16U * kKiB;
    static constexpr uint32_t kGEnd        = kG + 2U * kGSlotBytes;              //  32 KiB

    // [32 .. 82 KiB): kvq_beta Ping-Pong (2 x 25 KiB)
    //   +0..8K: q [32,128] BF16, +8..16K: k [32,128] BF16, +16..24K: v [32,128] BF16
    //   +24..25K: beta_raw(128B) + beta_f32[2](256B) + dt_bias(512B) + diag/meta(128B)
    static constexpr uint32_t kInput          = kGEnd;                            //  32 KiB
    static constexpr uint32_t kInputSlotBytes = 25U * kKiB;
    static constexpr uint32_t kInOffQ         = 0U;
    static constexpr uint32_t kInOffK         = 8U * kKiB;
    static constexpr uint32_t kInOffV         = 16U * kKiB;
    static constexpr uint32_t kInOffAux       = 24U * kKiB;
    // Persistent scalars/vectors inside kInput[0].aux & kInput[1].aux:
    static constexpr uint32_t kAuxOffBetaRaw  = 0U;                               // 128 B (per slot)
    static constexpr uint32_t kAuxOffDtBias   = 512U;                             // 512 B (in slot 0)
    static constexpr uint32_t kInvQUb         = kInput + kInputSlotBytes + kInOffAux + 256U; // 256 B (in slot 1, 256B aligned!)
    static constexpr uint32_t kInvKUb         = kInput + kInputSlotBytes + kInOffAux + 512U; // 256 B (in slot 1, 256B aligned!)
    static constexpr uint32_t kGuardExcessUb  = kInput + kInputSlotBytes + kInOffAux + 768U; // 256 B (in slot 1, 256B aligned!)
    static constexpr uint32_t kInputEnd       = kInput + 2U * kInputSlotBytes;    //  82 KiB

    // [82 .. 137 KiB): Hillis-Steele scratch (16K) + compacted P0 staging (39K)
    //   +0..16K:   hs_tmp [32,128] FP32 (reused in P2 for masked L00/L11/L10)
    //   +16..24.5K: kWorkA (8.5 KiB, NZ33 = 8448 B)
    //   +24.5..33K: kWorkB (8.5 KiB, NZ33 = 8448 B)
    //   +33..41.5K: kStage0 (8.5 KiB, NZ33 = 8448 B)
    //   +41.5..50K: kStage1 (8.5 KiB, NZ33 = 8448 B)
    //   +50..54.5K: kStageHalf (4.5 KiB, NZ17 = 4352 B) + 0.5K pad
    static constexpr uint32_t kWork        = kInputEnd;                           //  82 KiB
    static constexpr uint32_t kWorkHsTmp   = kWork;                               //  16 KiB
    static constexpr uint32_t kWorkA       = kWork + 16U * kKiB;                  // 8.5 KiB (8704 B)
    static constexpr uint32_t kWorkB       = kWorkA + 8704U;                      // 8.5 KiB (8704 B)
    static constexpr uint32_t kStage0      = kWorkB + 8704U;                      // 8.5 KiB (8704 B)
    static constexpr uint32_t kStage1      = kStage0 + 8704U;                     // 8.5 KiB (8704 B)
    static constexpr uint32_t kStageHalf   = kStage1 + 8704U;                     // 4.5 KiB (4608 B)
    static constexpr uint32_t kOutStageEnd = kWork + 55U * kKiB;                  // 137 KiB

    // [137 .. 153 KiB): A_kk_recv Ping-Pong (2 slots x 2 chunks x 4 KiB FP32 = 16 KiB)
    static constexpr uint32_t kAkkRecv          = kOutStageEnd;                   // 137 KiB
    static constexpr uint32_t kAkkSlotBytes     = 8U * kKiB;
    static constexpr uint32_t kAkkRecvEnd       = kAkkRecv + 2U * kAkkSlotBytes;  // 153 KiB

    // [153 .. 161 KiB): A_qk_recv Ping-Pong (2 slots x 2 chunks x 2 KiB BF16 = 8 KiB)
    static constexpr uint32_t kAqkRecv          = kAkkRecvEnd;                    // 153 KiB
    static constexpr uint32_t kAqkSlotBytes     = 4U * kKiB;
    static constexpr uint32_t kAqkRecvEnd       = kAqkRecv + 2U * kAqkSlotBytes;  // 161 KiB

    // [161 .. 179 KiB): P2_pack_work (18 KiB exact, zero wasted padding)
    //   +0..4K:   eye4 [16, 64] FP32 (persistent)
    //   +4..5K:   strict_tril_mask [16, 16] FP32 (persistent)
    //   +5..5.5K: causal_mask_u16 [16, 16] uint16 (persistent)
    //   +5.5..6K: pad (512 B)
    //   +6..14K:  bcastL [16, 16, 8] FP32 (8 KiB; reused in Step 2 for L10_T/T11_T/Z/T10_row/T_nz_out)
    //   +14..18K: T_diag [16, 64] FP32 (4 KiB)
    static constexpr uint32_t kP2Work          = kAqkRecvEnd;                     // 161 KiB
    static constexpr uint32_t kP2Eye4          = kP2Work;                         //   4 KiB
    static constexpr uint32_t kP2StrictTril    = kP2Work + 4U * kKiB;             //   1 KiB
    static constexpr uint32_t kP2CausalMaskU16 = kP2Work + 5U * kKiB;             // 512 B
    static constexpr uint32_t kP2BcastL        = kP2Work + 6U * kKiB;             //   8 KiB
    // Step 2 reuses kP2BcastL (8 KiB) cleanly:
    static constexpr uint32_t kP2L10T          = kP2BcastL;                       //   1 KiB
    static constexpr uint32_t kP2T11T          = kP2BcastL + 1U * kKiB;           //   1 KiB
    static constexpr uint32_t kP2ZTiles        = kP2BcastL + 2U * kKiB;           //   1 KiB
    static constexpr uint32_t kP2T10Row        = kP2BcastL + 3U * kKiB;           //   1 KiB
    static constexpr uint32_t kP2TNzOut        = kP2BcastL + 4U * kKiB;           //   4 KiB (2 chunks x 2 KiB)
    static constexpr uint32_t kP2TDiag         = kP2Work + 14U * kKiB;            //   4 KiB
    static constexpr uint32_t kP2WorkEnd       = kP2Work + 18U * kKiB;            // 179 KiB

    // [179 .. 246 KiB): Double-Buffered saved_post_P0 (2 slots x 33.5 KiB = 67 KiB)
    // Enables TRUE zero-bubble full-duplex overlap: P0(k) || Scores(k-1) AND P2(k-1) || Scores(k)!
    //   Per slot (33.5 KiB = 34,304 B, 512B aligned):
    //     +0..16K:       saved_kq    (2 chunks x 8 KiB compact NZ)
    //     +16..32K:      saved_kb1   (2 chunks x 8 KiB compact NZ)
    //     +32..33K:      d_local     (2 chunks x 512 B FP32)
    //     +33..33.25K:   beta_f32    (2 chunks x 128 B FP32)
    //     +33.25..33.5K: diag_save   (2 chunks x 128 B FP32)
    // [246 .. 247 KiB): d_peer (1 KiB, live only during P2+Post of active prev slot)
    static constexpr uint32_t kSavedPostP0     = kP2WorkEnd;                      // 179 KiB
    static constexpr uint32_t kSavedSlotBytes  = 34304U;                          // 33.5 KiB
    static constexpr uint32_t kSavedOffKq      = 0U;                              //  16 KiB
    static constexpr uint32_t kSavedOffKb1     = 16U * kKiB;                      //  16 KiB
    static constexpr uint32_t kSavedOffDLocal  = 32U * kKiB;                      //   1 KiB
    static constexpr uint32_t kSavedOffBetaF32 = 33U * kKiB;                      // 256 B
    static constexpr uint32_t kSavedOffDiag    = 33U * kKiB + 256U;               // 256 B
    static constexpr uint32_t kSavedDPeer      = kSavedPostP0 + 2U * kSavedSlotBytes; // 246 KiB
    static constexpr uint32_t kInvQUb1         = kSavedDPeer + 1U * kKiB;         // 247.0 KiB (256 B, inBank=1)
    static constexpr uint32_t kInvKUb1         = kInvQUb1 + 256U;                 // 247.25 KiB (256 B, inBank=1)
    static constexpr uint32_t kEnd             = kInvKUb1 + 256U;                 // 247.5 KiB

    static constexpr uint32_t SavedKq(uint32_t slot, uint32_t b)
    {
        return kSavedPostP0 + slot * kSavedSlotBytes + kSavedOffKq + b * 8U * kKiB;
    }
    static constexpr uint32_t SavedKb1(uint32_t slot, uint32_t b)
    {
        return kSavedPostP0 + slot * kSavedSlotBytes + kSavedOffKb1 + b * 8U * kKiB;
    }
    static constexpr uint32_t SavedDLocal(uint32_t slot, uint32_t b)
    {
        return kSavedPostP0 + slot * kSavedSlotBytes + kSavedOffDLocal + b * 512U;
    }
    static constexpr uint32_t SavedBetaF32(uint32_t slot, uint32_t b)
    {
        return kSavedPostP0 + slot * kSavedSlotBytes + kSavedOffBetaF32 + b * 128U;
    }
    static constexpr uint32_t SavedDiag(uint32_t slot, uint32_t b)
    {
        return kSavedPostP0 + slot * kSavedSlotBytes + kSavedOffDiag + b * 128U;
    }

    template <bool DoubleBuf>
    __aicore__ static constexpr uint32_t InvQUb(uint32_t inBank)
    {
        if constexpr (!DoubleBuf) {
            return kInvQUb;
        }
        return (inBank == 0U) ? kInvQUb : kInvQUb1;
    }
    template <bool DoubleBuf>
    __aicore__ static constexpr uint32_t InvKUb(uint32_t inBank)
    {
        if constexpr (!DoubleBuf) {
            return kInvKUb;
        }
        return (inBank == 0U) ? kInvKUb : kInvKUb1;
    }

    static_assert(kStageHalf + 4608U <= kOutStageEnd, "Staging UB overflow");
    static_assert(kP2BcastL + 4U * kKiB == kP2TNzOut, "PostInv trainAqk staging must not overlap kP2TNzOut");
    static_assert(kP2TDiag + 4U * kKiB == kP2WorkEnd, "PostInv trainAkk staging must fit in kP2TDiag");
    static_assert(kEnd == 247U * 1024U + 512U, "PrepTile V2.1 full-duplex AIV UB must be 247.5 KiB");
    static_assert(kEnd <= 248U * 1024U, "PrepTile V2.1 AIV UB exceeds 248 KiB hardware limit");
};

template <bool SingleQuantFuse = (KCP_V2_SINGLE_QUANT_FUSE != 0)>
struct PrepL1Map {
    static constexpr uint32_t kKiB = 1024U;

    // [0 .. 224 KiB): Double-Buffered Score factors (2 slots x 112 KiB = 224 KiB):
    //   Per slot (112 KiB, enables P0(k) || Scores(k-1) zero-bubble overlap!):
    //     +0..32K:   K_plus   [b=0,1][lane=0,1] x 8K (ALIASED by Wu0 [32K] during WU(slot) when dead!)
    //     +32..48K:  K_plus_B [b=0,1][lane=0,1] x 4K (ALIASED by FuseW1 [8K] during WU(slot) when dead!)
    //     +48..64K:  Q_plus_0 [b=0,1] x 8K (lane 0 only; lane 1 reuses -Qbar_1 in batch slot!)
    //     +64..80K:  Q_plus_B [b=0,1][lane=0,1] x 4K
    //     +80..112K: K_minus  [b=0,1][lane=0,1] x 8K
    static constexpr uint32_t kScoreBase      = 0U;
    static constexpr uint32_t kScoreSlotBytes = 112U * kKiB;
    static constexpr uint32_t kScOffKPlus     = 0U;
    static constexpr uint32_t kScOffKPlusB    = 32U * kKiB;
    static constexpr uint32_t kScOffQPlus0    = 48U * kKiB;
    static constexpr uint32_t kScOffQPlusB    = 64U * kKiB;
    static constexpr uint32_t kScOffKMinus    = 80U * kKiB;
    static constexpr uint32_t kScoreEnd       = kScoreBase + 2U * kScoreSlotBytes; // 224 KiB

    // [224 .. 448 KiB) Case A / [224 .. 472 KiB) Fuse: Batch-2 Dual Slots
    //   Per slot (112 KiB Case A / 124 KiB Fuse):
    //     +0..64K:    Rhs [b=0,1][lane=0,1] x 16K ([K_beta 8K | V_beta 8K])
    //     +64..80K:   Kbar0_neg [b=0,1] x 8K
    //     +80..96K:   Qbar1_neg [b=0,1] x 8K (also serves as -Q_plus for lane 1!)
    //     +96..104K:  T [b=0,1][lane=0,1] x 2K
    //     +104..108K: M10_neg [b=0,1] x 2K
    //     +108..112K: G10_neg [b=0,1] x 2K (Case A) OR +108..124K: FuseKb1 [b=0,1] x 8K (Fuse)
    static constexpr uint32_t kBatchBase      = kScoreEnd;                         // 224 KiB
    static constexpr uint32_t kBatchSlotBytes = SingleQuantFuse ? (124U * kKiB) : (112U * kKiB);
    static constexpr uint32_t kBtOffRhs       = 0U;                                //  64 KiB
    static constexpr uint32_t kBtOffK0Neg     = 64U * kKiB;                        //  16 KiB
    static constexpr uint32_t kBtOffQ1Neg     = 80U * kKiB;                        //  16 KiB
    static constexpr uint32_t kBtOffT         = 96U * kKiB;                        //   8 KiB
    static constexpr uint32_t kBtOffM10       = 104U * kKiB;                       //   4 KiB
    static constexpr uint32_t kBtOffExtra     = 108U * kKiB;                       // 4K G10 (Case A) / 16K FuseKb1 (Fuse)
    static constexpr uint32_t kSchurMm1Base   = kBatchBase + 2U * kBatchSlotBytes; // 448 KiB (Case A) / 472 KiB (Fuse)
    static constexpr uint32_t kKb1RawBase     = kSchurMm1Base + 2U * kKiB;         // 450 KiB (Case A) / 474 KiB (Fuse)
    static constexpr uint32_t kKb1RawBytes    = SingleQuantFuse ? 0U : (2U * 2U * 8U * kKiB); // 32 KiB disjoint unscaled K_beta1 (Case A)
    static constexpr uint32_t kEnd            = kKb1RawBase + kKb1RawBytes;        // 482 KiB (Case A) / 474 KiB (Fuse)

    static_assert(!SingleQuantFuse || kEnd == 474U * 1024U, "Full-duplex Fuse L1 must be 474 KiB");
    static_assert(SingleQuantFuse || kEnd == 482U * 1024U, "Full-duplex Case A L1 must be 482 KiB");
    static_assert(kEnd <= 512U * 1024U, "PrepTile V2.2 L1 exceeds 512 KiB hardware limit");
    static_assert(SingleQuantFuse || (kKb1RawBase >= kBatchBase + 2U * kBatchSlotBytes),
                  "Case A Kb1Raw L1 bank must be strictly disjoint from Rhs/Batch slots");

#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
    static __aicore__ inline uint32_t KPlus(uint32_t slot, uint32_t b, uint32_t lane)
    {
        return kScoreBase + slot * kScoreSlotBytes + kScOffKPlus + (b * 2U + lane) * 8U * kKiB;
    }
    static __aicore__ inline uint32_t KPlusB(uint32_t slot, uint32_t b, uint32_t lane)
    {
        return kScoreBase + slot * kScoreSlotBytes + kScOffKPlusB + (b * 2U + lane) * 4U * kKiB;
    }
    static __aicore__ inline uint32_t QPlus0(uint32_t slot, uint32_t b)
    {
        return kScoreBase + slot * kScoreSlotBytes + kScOffQPlus0 + b * 8U * kKiB;
    }
    static __aicore__ inline uint32_t QPlusB(uint32_t slot, uint32_t b, uint32_t lane)
    {
        return kScoreBase + slot * kScoreSlotBytes + kScOffQPlusB + (b * 2U + lane) * 4U * kKiB;
    }
    static __aicore__ inline uint32_t KMinus(uint32_t slot, uint32_t b, uint32_t lane)
    {
        return kScoreBase + slot * kScoreSlotBytes + kScOffKMinus + (b * 2U + lane) * 8U * kKiB;
    }
    static __aicore__ inline uint32_t Rhs(uint32_t slot, uint32_t b, uint32_t lane)
    {
        return kBatchBase + slot * kBatchSlotBytes + kBtOffRhs + (b * 2U + lane) * 16U * kKiB;
    }
    static __aicore__ inline uint32_t K0Neg(uint32_t slot, uint32_t b)
    {
        return kBatchBase + slot * kBatchSlotBytes + kBtOffK0Neg + b * 8U * kKiB;
    }
    static __aicore__ inline uint32_t Q1Neg(uint32_t slot, uint32_t b)
    {
        return kBatchBase + slot * kBatchSlotBytes + kBtOffQ1Neg + b * 8U * kKiB;
    }
    static __aicore__ inline uint32_t TMat(uint32_t slot, uint32_t b, uint32_t lane)
    {
        return kBatchBase + slot * kBatchSlotBytes + kBtOffT + (b * 2U + lane) * 2U * kKiB;
    }
    static __aicore__ inline uint32_t M10(uint32_t slot, uint32_t b)
    {
        return kBatchBase + slot * kBatchSlotBytes + kBtOffM10 + b * 2U * kKiB;
    }
    static __aicore__ inline uint32_t G10(uint32_t slot, uint32_t b)
    {
        return kBatchBase + slot * kBatchSlotBytes + kBtOffExtra + b * 2U * kKiB;
    }
    static __aicore__ inline uint32_t FuseKb1(uint32_t slot, uint32_t b)
    {
        return kBatchBase + slot * kBatchSlotBytes + kBtOffExtra + b * 8U * kKiB;
    }
    // Live-range alias: KPlus(slot) [32K] & KPlusB(slot) [16K] are 100% dead during WU(slot)!
    static __aicore__ inline uint32_t Wu0(uint32_t slot, uint32_t b)
    {
        return kScoreBase + slot * kScoreSlotBytes + kScOffKPlus + b * 16U * kKiB;
    }
    static __aicore__ inline uint32_t FuseW1(uint32_t slot)
    {
        return kScoreBase + slot * kScoreSlotBytes + kScOffKPlusB;
    }
    static __aicore__ inline uint32_t SchurMm1(uint32_t b, uint32_t lane)
    {
        return kSchurMm1Base + (b * 2U + lane) * 512U;
    }
    static __aicore__ inline uint32_t Kb1Raw(uint32_t slot, uint32_t b)
    {
        return kKb1RawBase + (slot * 2U + b) * 8U * kKiB;
    }
#endif
};

// ============================================================================
// Strictly 8 Hardware Mode-4 Flags (Iron Rule #2 + Single-Pipe-Per-Flag Strict):
//   Slot 0: F0 (kP0Ready), F1 (kScoresReady), F2 (kInvReady), F3 (kSlotFree)
//   Slot 1: F4 (kP0Ready), F5 (kScoresReady), F6 (kInvReady), F7 (kSlotFree)
//   - Cube ALWAYS waits on PIPE_MTE1 (F0/F2/F4/F6), sets on PIPE_FIX (F1/F3/F5/F7).
//   - AIV  ALWAYS waits on PIPE_V    (F1/F5) and PIPE_MTE3 (F3/F7), sets on PIPE_MTE3 (F0/F2/F4/F6).
//   - Zero cross-pipe flag ID reuse!
// ============================================================================
struct PrepFlags {
    static constexpr uint16_t kP0Ready0     = 0U;
    static constexpr uint16_t kScoresReady0 = 1U;
    static constexpr uint16_t kInvReady0    = 2U;
    static constexpr uint16_t kSlotFree0    = 3U;
    static constexpr uint16_t kP0Ready1     = 4U;
    static constexpr uint16_t kScoresReady1 = 5U;
    static constexpr uint16_t kInvReady1    = 6U;
    static constexpr uint16_t kSlotFree1    = 7U;
    static constexpr uint16_t kKb1Ready0    = 8U;
    static constexpr uint16_t kKb1Ready1    = 9U;

#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
    static __aicore__ inline uint16_t P0Ready(uint32_t slot)     { return slot == 0U ? kP0Ready0 : kP0Ready1; }
    static __aicore__ inline uint16_t ScoresReady(uint32_t slot) { return slot == 0U ? kScoresReady0 : kScoresReady1; }
    static __aicore__ inline uint16_t InvReady(uint32_t slot)    { return slot == 0U ? kInvReady0 : kInvReady1; }
    static __aicore__ inline uint16_t SlotFree(uint32_t slot)    { return slot == 0U ? kSlotFree0 : kSlotFree1; }
    static __aicore__ inline uint16_t Kb1Ready(uint32_t slot)    { return slot == 0U ? kKb1Ready0 : kKb1Ready1; }
#endif
};

// Runtime arguments for PrepTileV2 (lives in read-only GM tiling buffer -> 1 scalar register!)
struct alignas(64) PrepTileArgs {
    uint64_t q;             // [H_qk, T, 128] BF16 (BNSD head-contiguous)
    uint64_t k;             // [H_qk, T, 128] BF16
    uint64_t v;             // [H_v,  T, 128] BF16
    uint64_t g;             // [H_v,  T, 128] BF16 or FP32
    uint64_t beta;          // [H_v,  T]      BF16 or FP32
    uint64_t aLog;          // [H_v] FP32
    uint64_t dtBias;        // [H_v, 128] FP32
    uint64_t zoneHCubeBase; // Zone H-Cube base (W0, W1', Kbar0', Kbar1; 32 KiB/pair)
    uint64_t zoneHAivUBase; // Zone H-AIV U base (U0, U1'; 16 KiB/pair)
    uint64_t zoneHAivDBase; // Zone H-AIV d_pack base (d64; 512 B/pair)
    uint64_t zoneCFwdBase;  // Zone C-Fwd base (Qbar0, Qbar1', Aqk0, B10, Aqk1; 22 KiB/pair)
    uint64_t scratchBase;   // Per-core decay exchange scratch (numCores * 4 KiB)
    uint64_t laneCycles;    // Optional telemetry [numCores * 4] int64, 0 to disable
    uint32_t heads;         // H_v
    uint32_t qkGroup;       // H_v / H_qk (1 for MHA)
    uint32_t seqLen;        // T
    uint32_t maxPairs;      // ceil(T / 64)
    uint32_t totalChunks;   // ceil(T / 32)
    uint32_t totalPairs;    // ceil(T / 64)
    uint32_t numCores;      // Active MIX cores
    float queryScale;       // 1 / sqrt(128)
    float lowerBound;       // gate_scale (e.g. -5.0f for Key 0)
    float epsilon;          // L2 norm eps (e.g. 1e-6f)
    uint32_t logAlpha;      // 1 = aLog holds log-space A_log (BoundedSigmoid computes -exp(A_log))
    uint32_t useInputStrides; // 1 = use inputStrides[5][2] (BSND/TND/strided views with dimStride==1)
    uint32_t mathMode;      // Runtime math policy 0..11 for kPrepKeyFlex (4*gate + 2*!norm + !beta)
    uint64_t inputStrides[5][2]; // [input][0]=headStride, [input][1]=tokenStride for q,k,v,g,beta
    uint64_t repairBase;    // Per-core kGuard A_kk FP32 NZ repair staging (32 KiB/core == kRepairWorkerBytes)
    uint64_t trainAqk;      // Optional RECOMPUTE [H_v, T, 32] BF16 ND
    uint64_t trainAkk;      // Optional RECOMPUTE [H_v, T, 32] BF16 ND (inverse T = (I+A_kk)^-1)
    uint64_t trainQHat;     // Optional RECOMPUTE [H_qk, T, 128] BF16 ND (unscaled)
    uint64_t trainKHat;     // Optional RECOMPUTE [H_qk, T, 128] BF16 ND
    uint64_t trainQRstd;    // Optional RECOMPUTE [H_qk, T] FP32 (unscaled)
    uint64_t trainKRstd;    // Optional RECOMPUTE [H_qk, T] FP32
    uint64_t trainBetaEff;  // Optional RECOMPUTE [H_v, T] FP32
};

#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
__aicore__ inline GM_ADDR ToGmAddr(uint64_t p)
{
    return reinterpret_cast<GM_ADDR>(p);
}

__aicore__ inline GM_ADDR DecayExchangeAddr(uint64_t scratchBase, uint32_t coreId, uint32_t slot, uint32_t b, uint32_t lane)
{
    const uint64_t coreOff = static_cast<uint64_t>(coreId) * kPrepCoreScratchBytes;
    const uint64_t idx = (static_cast<uint64_t>(slot) * 4U + b * 2U + lane) * kDecay128Fp32Bytes;
    return reinterpret_cast<GM_ADDR>(scratchBase + coreOff + idx);
}

// Exact 32 KiB / core == kRepairWorkerBytes: 2 lanes x 2 slots x 2 batch pairs x 4 KiB (A_kk FP32 NZ).
__aicore__ inline GM_ADDR RepairAkkAddr(uint64_t repairBase, uint32_t coreId, uint32_t lane, uint32_t slot, uint32_t b)
{
    constexpr uint64_t kAkkFp32Bytes = kChunkRows * kChunkRows * sizeof(float); // 4096 B
    const uint64_t slotIdx = (static_cast<uint64_t>(coreId) * 2U + lane) * 4U + static_cast<uint64_t>(slot) * 2U + b;
    return reinterpret_cast<GM_ADDR>(repairBase + slotIdx * kAkkFp32Bytes);
}

template <uint32_t KeyId>
__aicore__ inline GateKindV2 ResolveGateKindV2(uint32_t mathMode)
{
    if constexpr (PrepKeyTraits<KeyId>::kFlex) {
        return static_cast<GateKindV2>(mathMode >> 2U);
    } else {
        (void)mathMode;
        return PrepKeyTraits<KeyId>::kGate;
    }
}

template <uint32_t KeyId>
__aicore__ inline bool ResolveNormQkV2(uint32_t mathMode)
{
    if constexpr (PrepKeyTraits<KeyId>::kFlex) {
        return (mathMode & 2U) == 0U;
    } else {
        (void)mathMode;
        return PrepKeyTraits<KeyId>::kNormalizeQK;
    }
}

template <uint32_t KeyId>
__aicore__ inline bool ResolveSigBetaV2(uint32_t mathMode)
{
    if constexpr (PrepKeyTraits<KeyId>::kFlex) {
        return (mathMode & 1U) == 0U;
    } else {
        (void)mathMode;
        return PrepKeyTraits<KeyId>::kSigmoidBeta;
    }
}
#endif

// ============================================================================
// CUBE SIDE IMPLEMENTATION (__DAV_C310_CUBE__)
// ============================================================================
#if defined(__DAV_C310_CUBE__)

namespace DetailCube {

constexpr uint32_t kL0aBytes = 64U * 1024U;
constexpr uint32_t kL0bBytes = 64U * 1024U;
constexpr uint32_t kL0cBytes = 256U * 1024U;
constexpr uint32_t kL1Bytes  = 512U * 1024U;
constexpr uint32_t kUbBytes  = 248U * 1024U;

static constexpr AscendC::FixpipeConfig kCfgUbNz{AscendC::CO2Layout::NZ, true};

template <typename U>
__aicore__ inline __attribute__((always_inline)) AscendC::LocalTensor<U> L0a(uint32_t off)
{
    return AscendC::LocalTensor<U>(AscendC::TPosition::A2, off, (kL0aBytes - off) / sizeof(U));
}

template <typename U>
__aicore__ inline __attribute__((always_inline)) AscendC::LocalTensor<U> L0b(uint32_t off)
{
    return AscendC::LocalTensor<U>(AscendC::TPosition::B2, off, (kL0bBytes - off) / sizeof(U));
}

template <typename U>
__aicore__ inline __attribute__((always_inline)) AscendC::LocalTensor<U> L0c(uint32_t off)
{
    return AscendC::LocalTensor<U>(AscendC::TPosition::CO1, off, (kL0cBytes - off) / sizeof(U));
}

template <typename U>
__aicore__ inline __attribute__((always_inline)) AscendC::LocalTensor<U> L1(uint32_t off)
{
    return AscendC::LocalTensor<U>(AscendC::TPosition::A1, off, (kL1Bytes - off) / sizeof(U));
}

template <typename U>
__aicore__ inline __attribute__((always_inline)) AscendC::LocalTensor<U> Ub(uint32_t off)
{
    return AscendC::LocalTensor<U>(AscendC::TPosition::VECCALC, off, (kUbBytes - off) / sizeof(U));
}

__aicore__ inline __attribute__((always_inline)) void InitCubeSpr()
{
    uint64_t quant_pre = (((uint64_t)127 << 10) << 13);
    set_quant_pre(quant_pre);
    set_loop3_para(1ULL);
    uint64_t ctrl = get_ctrl();
    ctrl = ctrl & (~(1ULL << 45));
    ctrl = ctrl | (1ULL << 48);
    ctrl = ctrl | (1ULL << 51);
    set_ctrl(ctrl);
}

__aicore__ inline __attribute__((always_inline)) void WaitBothAivMte1(uint16_t flagId)
{
    AscendC::CrossCoreWaitFlag<4, PIPE_MTE1>(flagId);
    AscendC::CrossCoreWaitFlag<4, PIPE_MTE1>(static_cast<uint16_t>(flagId + 16U));
}

__aicore__ inline __attribute__((always_inline)) void SignalBothAivFix(uint16_t flagId)
{
    AscendC::CrossCoreSetFlag<4, PIPE_FIX>(flagId);
    AscendC::CrossCoreSetFlag<4, PIPE_FIX>(static_cast<uint16_t>(flagId + 16U));
}

__aicore__ inline __attribute__((always_inline)) void SignalBothAivMte1(uint16_t flagId)
{
    AscendC::CrossCoreSetFlag<4, PIPE_MTE1>(flagId);
    AscendC::CrossCoreSetFlag<4, PIPE_MTE1>(static_cast<uint16_t>(flagId + 16U));
}

__aicore__ inline __attribute__((always_inline)) void LoadL1ToL0A(
    uint32_t l0aOff, uint32_t l1Off, uint16_t rows, uint16_t cols)
{
    AscendC::LoadData2DParamsV2 p;
    p.mStartPosition = 0; p.kStartPosition = 0;
    p.mStep = rows / 16U;
    p.kStep = cols / 16U;
    p.srcStride = rows / 16U;
    p.dstStride = rows / 16U;
    p.ifTranspose = false;
    p.sid = 0;
    AscendC::LoadData(L0a<bfloat16_t>(l0aOff), L1<bfloat16_t>(l1Off), p);
}

// Loads [N, K] NZ from L1 into L0B as B^T ([K, N]) -> computes A @ B^T
__aicore__ inline __attribute__((always_inline)) void LoadL1ToL0B_NT(
    uint32_t l0bOff, uint32_t l1Off, uint16_t nRows, uint16_t kCols, uint16_t srcTotalRows)
{
    AscendC::LoadData2DParamsV2 p;
    p.mStartPosition = 0; p.kStartPosition = 0;
    p.mStep = nRows / 16U;
    p.kStep = kCols / 16U;
    p.srcStride = srcTotalRows / 16U;
    p.dstStride = nRows / 16U;
    p.ifTranspose = false;
    p.sid = 0;
    AscendC::LoadData(L0b<bfloat16_t>(l0bOff), L1<bfloat16_t>(l1Off), p);
}

// Loads [K, N] NZ from L1 into L0B as B (transposed fractal) -> computes A @ B
__aicore__ inline __attribute__((always_inline)) void LoadL1ToL0B_NN(
    uint32_t l0bOff, uint32_t l1Off, uint16_t kRows, uint16_t nCols)
{
    AscendC::LoadData2DParamsV2 p;
    p.mStartPosition = 0; p.kStartPosition = 0;
    p.mStep = kRows / 16U;
    p.kStep = nCols / 16U;
    p.srcStride = kRows / 16U;
    p.dstStride = nCols / 16U;
    p.ifTranspose = true;
    p.sid = 0;
    AscendC::LoadData(L0b<bfloat16_t>(l0bOff), L1<bfloat16_t>(l1Off), p);
}

__aicore__ inline __attribute__((always_inline)) void MmadRun(
    uint32_t l0cOff, uint32_t l0aOff, uint32_t l0bOff, uint16_t m, uint16_t n, uint16_t k, bool initZero)
{
    AscendC::MmadParams p;
    p.m = m; p.n = n; p.k = k;
    p.unitFlag = 0;
    p.cmatrixSource = false;
    p.cmatrixInitVal = initZero;
    p.disableGemv = true;
    AscendC::Mmad(L0c<float>(l0cOff), L0a<bfloat16_t>(l0aOff), L0b<bfloat16_t>(l0bOff), p);
}

__aicore__ inline __attribute__((always_inline)) void CopyL0cToL1Bf16(
    uint32_t l1Off, uint32_t l0cOff, uint16_t m, uint16_t n)
{
    AscendC::DataCopyCO12DstParams p;
    p.nSize = n;
    p.mSize = m;
    p.dstStride = m;
    p.srcStride = m;
    p.quantPre = QuantMode_t::F322BF16;
    p.nz2ndEn = false;
    AscendC::DataCopy(L1<bfloat16_t>(l1Off), L0c<float>(l0cOff), p);
}

template <bool BypassL2>
__aicore__ inline __attribute__((always_inline)) void StoreL0cToGmNdBf16(
    GM_ADDR dstAddr, uint32_t l0cOff, uint16_t m, uint16_t n)
{
    AscendC::GlobalTensor<bfloat16_t> dst;
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dstAddr));
    if constexpr (BypassL2) {
        dst.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    }
    AscendC::FixpipeParamsArch3510<AscendC::CO2Layout::ROW_MAJOR> fix;
    fix.nSize = n;
    fix.mSize = m;
    fix.srcStride = m;
    fix.dstStride = n;
    fix.params.ndNum = 1;
    fix.quantPre = QuantMode_t::F322BF16;
    AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_ROW_MAJOR>(dst, L0c<float>(l0cOff), fix);
}

template <bool BypassL2>
__aicore__ inline __attribute__((always_inline)) void StoreL0cToGmNzBf16(
    GM_ADDR dstAddr, uint32_t l0cOff, uint16_t m, uint16_t n)
{
    AscendC::GlobalTensor<bfloat16_t> dst;
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dstAddr));
    if constexpr (BypassL2) {
        dst.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    }
    AscendC::FixpipeParamsArch3510<AscendC::CO2Layout::NZ> fix;
    fix.nSize = n;
    fix.mSize = m;
    fix.srcStride = m;
    fix.dstStride = static_cast<uint32_t>(m) * 16U;
    fix.quantPre = QuantMode_t::F322BF16;
    AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_NZ>(dst, L0c<float>(l0cOff), fix);
}

// Compute A_kk (FP32 NZ -> dualDst UB), A_qk (BF16 NZ -> lane 0 & lane 1 UB),
// plus PreMerge64 G10_neg (Case A) and B10 (-> Zone C-Fwd GM) for a Batch of B in {1, 2} pairs.
// V2.2-B5 Two-Pass Split:
//   Pass 1 computes & Fixpipes ALL A_kk & A_qk -> UB for b=0..B-1 and IMMEDIATELY fires ScoresReady!
//   Pass 2 computes & Fixpipes G10 (-> L1) and B_10 (-> GM) 100% overlapped with AIV P2!
template <bool SingleQuantFuse, bool BypassColdZoneL2>
__aicore__ inline __attribute__((always_inline)) void CubeFormScoresBatch(
    const __gm__ PrepTileArgs* args, uint64_t cacheBasePair,
    uint32_t basePair, uint32_t batchCount, uint32_t slot, uint32_t totalChunks,
    bool waitPrevScoresFix, bool& initUpper0, bool& initUpper1)
{
    using L1M = PrepL1Map<SingleQuantFuse>;
    WaitBothAivMte1(PrepFlags::P0Ready(slot));
    if (waitPrevScoresFix) {
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
    }

    // PASS 1: A_kk & A_qk ONLY (zero B_10 HBM write or G10 ahead of ScoresReady!)
    for (uint32_t b = 0U; b < batchCount; ++b) {
        const uint32_t l0cBase = b * 24U * 1024U;
        const uint32_t kL0cAkk = l0cBase + 0U;
        const uint32_t kL0cAqk = l0cBase + 8U * 1024U;
        const bool doInitUpper = (b == 0U) ? initUpper0 : initUpper1;
        if (b == 0U) initUpper0 = false; else initUpper1 = false;

        LoadL1ToL0A(0U,               L1M::KPlus(slot, b, 0U),  32U, 128U);
        LoadL1ToL0A(8U * 1024U,       L1M::KPlus(slot, b, 1U),  32U, 128U);
        LoadL1ToL0A(16U * 1024U,      L1M::KPlusB(slot, b, 0U), 16U, 128U);
        LoadL1ToL0A(20U * 1024U,      L1M::KPlusB(slot, b, 1U), 16U, 128U);
        LoadL1ToL0B_NT(0U,            L1M::KMinus(slot, b, 0U),               16U, 128U, 32U);
        LoadL1ToL0B_NT(4U * 1024U,    L1M::KMinus(slot, b, 0U) + 16U * 16U * 2U, 16U, 128U, 32U);
        LoadL1ToL0B_NT(8U * 1024U,    L1M::KMinus(slot, b, 1U),               16U, 128U, 32U);
        LoadL1ToL0B_NT(12U * 1024U,   L1M::KMinus(slot, b, 1U) + 16U * 16U * 2U, 16U, 128U, 32U);

        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0);

        MmadRun(kL0cAkk + 0U,         0U,          0U,          32U, 16U, 128U, true);
        MmadRun(kL0cAkk + 2U * 1024U, 8U * 1024U,  8U * 1024U,  32U, 16U, 128U, true);
        MmadRun(kL0cAkk + 5U * 1024U, 16U * 1024U, 4U * 1024U,  16U, 16U, 128U, true);
        MmadRun(kL0cAkk + 7U * 1024U, 20U * 1024U, 12U * 1024U, 16U, 16U, 128U, true);
        if (doInitUpper) {
            MmadRun(kL0cAkk + 4U * 1024U, 0U, 0U, 16U, 16U, 16U, true);
            MmadRun(kL0cAkk + 6U * 1024U, 0U, 0U, 16U, 16U, 16U, true);
        }
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0);

        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0);
        LoadL1ToL0A(0U,          L1M::QPlus0(slot, b),       32U, 128U);
        LoadL1ToL0A(8U * 1024U,  L1M::Q1Neg(slot, b),        32U, 128U);
        LoadL1ToL0A(16U * 1024U, L1M::QPlusB(slot, b, 0U),   16U, 128U);
        LoadL1ToL0A(20U * 1024U, L1M::QPlusB(slot, b, 1U),   16U, 128U);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(1);

        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
        {
            AscendC::FixpipeParamsArch3510<AscendC::CO2Layout::NZ> fixAkk;
            fixAkk.nSize = 32U;
            fixAkk.mSize = 64U;
            fixAkk.srcStride = 64U;
            fixAkk.dstStride = 32U * 16U;
            fixAkk.quantPre = QuantMode_t::NoQuant;
            fixAkk.dualDstCtl = 1U;
            fixAkk.subBlockId = false;
            const uint32_t dstAkkUb = PrepUbMap::kAkkRecv + slot * PrepUbMap::kAkkSlotBytes + b * 4U * 1024U;
            AscendC::Fixpipe<float, float, kCfgUbNz>(Ub<float>(dstAkkUb), L0c<float>(kL0cAkk), fixAkk);
        }

        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(1);
        MmadRun(kL0cAqk + 0U,         0U,          0U,          32U, 16U, 128U, true);
        MmadRun(kL0cAqk + 2U * 1024U, 8U * 1024U,  8U * 1024U,  32U, 16U, 128U, true);
        MmadRun(kL0cAqk + 5U * 1024U, 16U * 1024U, 4U * 1024U,  16U, 16U, 128U, true);
        MmadRun(kL0cAqk + 7U * 1024U, 20U * 1024U, 12U * 1024U, 16U, 16U, 128U, true);
        if (doInitUpper) {
            MmadRun(kL0cAqk + 4U * 1024U, 0U, 0U, 16U, 16U, 16U, true);
            MmadRun(kL0cAqk + 6U * 1024U, 0U, 0U, 16U, 16U, 16U, true);
        }
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(1);

        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(1);
        {
            const uint32_t dstAqkUb = PrepUbMap::kAqkRecv + slot * PrepUbMap::kAqkSlotBytes + b * 2U * 1024U;
            AscendC::FixpipeParamsArch3510<AscendC::CO2Layout::NZ> fixAqk;
            fixAqk.nSize = 32U;
            fixAqk.mSize = 32U;
            fixAqk.srcStride = 64U;
            fixAqk.dstStride = 32U * 16U;
            fixAqk.quantPre = QuantMode_t::F322BF16;
            fixAqk.dualDstCtl = 0U;
            fixAqk.subBlockId = false;
            AscendC::Fixpipe<bfloat16_t, float, kCfgUbNz>(Ub<bfloat16_t>(dstAqkUb), L0c<float>(kL0cAqk), fixAqk);
            fixAqk.subBlockId = true;
            AscendC::Fixpipe<bfloat16_t, float, kCfgUbNz>(
                Ub<bfloat16_t>(dstAqkUb), L0c<float>(kL0cAqk + 32U * 16U * 4U), fixAqk);
        }
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(1);
    }

    // Wake AIV P2 IMMEDIATELY once all A_kk & A_qk for the batch are queued to UB!
    SignalBothAivFix(PrepFlags::ScoresReady(slot));

    // PASS 2: PreMerge64 Phase 1 (G10 -> L1 FIRST, then B_10 -> GM) overlapped 100% with AIV P2!
    for (uint32_t b = 0U; b < batchCount; ++b) {
        const uint32_t pair = basePair + b;
        const bool hasChunk1 = (pair * 2U + 1U) < totalChunks;
        if (!hasChunk1) continue;
        const uint32_t l0cBase = b * 24U * 1024U;
        const uint32_t kL0cG10 = l0cBase + 16U * 1024U;
        const uint32_t kL0cB10 = l0cBase + 20U * 1024U;

        LoadL1ToL0A(0U, L1M::Q1Neg(slot, b), 32U, 128U);
        LoadL1ToL0B_NT(0U, L1M::K0Neg(slot, b), 32U, 128U, 32U);
        if constexpr (!SingleQuantFuse) {
            // Read disjoint unscaled Kb1Raw bank (zero L1 WAR vs AIV P2 writing scaled K_beta1*d_0 -> Rhs(1)!)
            LoadL1ToL0A(8U * 1024U, L1M::Kb1Raw(slot, b), 32U, 128U);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(2);

        if constexpr (!SingleQuantFuse) {
            MmadRun(kL0cG10, 8U * 1024U, 0U, 32U, 32U, 128U, true);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(3);
        }
        MmadRun(kL0cB10, 0U, 0U, 32U, 32U, 128U, true);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(2);

        if constexpr (!SingleQuantFuse) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(3);
            CopyL0cToL1Bf16(L1M::G10(slot, b), kL0cG10, 32U, 32U);
        }
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(2);
        GM_ADDR b10Dst = ToGmAddr(args->zoneCFwdBase + (cacheBasePair + b) * kCFwdPairBytes + kCFwdOffB10);
        StoreL0cToGmNzBf16<BypassColdZoneL2>(b10Dst, kL0cB10, 32U, 32U);

        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(3);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(3);
    }

    if constexpr (!SingleQuantFuse) {
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(1);
    }
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
}

// Compute [W_0 | U_0] and PreMerge64 [W_1' | U_1'] IN-PLACE in Cube L0C -> direct 3-Zone GM!
// V2.2-B2 upgrades:
//   1) Batched Cube Schur T_10 (gated by CubeSchurT10 = Traits::kNormalizeQK)
//   2) Decoupled Kb1Ready (F8/F9)
//   3) Early PIPE_MTE1 SlotFree (F3/F7)
//   4) Smart Zone H L2 Bypass (BypassColdZoneL2 && totalPairs > 64U)
template <bool SingleQuantFuse, bool CubeSchurT10, bool BypassColdZoneL2>
__aicore__ inline __attribute__((always_inline)) void CubeFormWuPreMergeBatch(
    const __gm__ PrepTileArgs* args, uint64_t cacheBasePair,
    uint32_t basePair, uint32_t batchCount, uint32_t slot, uint32_t totalChunks,
    bool waitPrevWuFix)
{
    using L1M = PrepL1Map<SingleQuantFuse>;
    WaitBothAivMte1(PrepFlags::InvReady(slot));

    // Phase S1+S2: Batched Cube Schur T_10 = T_11 @ (L_10 @ T_00) in L0C [216..224 KiB)
    if constexpr (CubeSchurT10) {
        const uint32_t kL0cMm1Base = 216U * 1024U;
        const uint32_t kL0cT10Base = 220U * 1024U;
        for (uint32_t b = 0U; b < batchCount; ++b) {
            for (uint32_t lane = 0U; lane < 2U; ++lane) {
                const uint32_t idx = b * 2U + lane;
                const uint32_t tBase = L1M::TMat(slot, b, lane);
                LoadL1ToL0A(idx * 512U, tBase + 512U, 16U, 16U);   // L_10
                LoadL1ToL0B_NN(idx * 512U, tBase + 0U, 16U, 16U);  // T_00
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0);
        for (uint32_t b = 0U; b < batchCount; ++b) {
            for (uint32_t lane = 0U; lane < 2U; ++lane) {
                const uint32_t idx = b * 2U + lane;
                MmadRun(kL0cMm1Base + idx * 1024U, idx * 512U, idx * 512U, 16U, 16U, 16U, true);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
        for (uint32_t b = 0U; b < batchCount; ++b) {
            for (uint32_t lane = 0U; lane < 2U; ++lane) {
                const uint32_t idx = b * 2U + lane;
                CopyL0cToL1Bf16(L1M::SchurMm1(b, lane), kL0cMm1Base + idx * 1024U, 16U, 16U);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(2);

        for (uint32_t b = 0U; b < batchCount; ++b) {
            for (uint32_t lane = 0U; lane < 2U; ++lane) {
                const uint32_t idx = b * 2U + lane;
                LoadL1ToL0A(2048U + idx * 512U, L1M::TMat(slot, b, lane) + 1536U, 16U, 16U); // T_11
            }
        }
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(2);
        for (uint32_t b = 0U; b < batchCount; ++b) {
            for (uint32_t lane = 0U; lane < 2U; ++lane) {
                const uint32_t idx = b * 2U + lane;
                LoadL1ToL0B_NN(2048U + idx * 512U, L1M::SchurMm1(b, lane), 16U, 16U);        // mm1
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0);
        for (uint32_t b = 0U; b < batchCount; ++b) {
            for (uint32_t lane = 0U; lane < 2U; ++lane) {
                const uint32_t idx = b * 2U + lane;
                MmadRun(kL0cT10Base + idx * 1024U, 2048U + idx * 512U, 2048U + idx * 512U, 16U, 16U, 16U, true);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
        for (uint32_t b = 0U; b < batchCount; ++b) {
            for (uint32_t lane = 0U; lane < 2U; ++lane) {
                const uint32_t idx = b * 2U + lane;
                CopyL0cToL1Bf16(L1M::TMat(slot, b, lane) + 512U, kL0cT10Base + idx * 1024U, 16U, 16U);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(3);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(3);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0);
    }

    if constexpr (!SingleQuantFuse) {
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(1);
    }
    if (waitPrevWuFix) {
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(1);
    }

    const bool bypassZoneH = (KCP_V2_SMART_ZONEH_BYPASS != 0) && BypassColdZoneL2 && (args->totalPairs > 64U);
    bool kb1Waited = false;

    for (uint32_t b = 0U; b < batchCount; ++b) {
        const uint32_t l0cBase = 48U * 1024U + b * 84U * 1024U;
        const uint32_t kL0cWu0 = l0cBase + 0U;
        const uint32_t kL0cWu1 = l0cBase + 32U * 1024U;
        const uint32_t kL0cM10 = l0cBase + 64U * 1024U;
        const uint32_t kL0cW1  = l0cBase + 68U * 1024U;

        const uint32_t pair = basePair + b;
        const bool hasChunk1 = (pair * 2U + 1U) < totalChunks;

        // 1. [W_0 | U_0] = T_0 @ [K_beta0 | V_beta0]
        LoadL1ToL0A(0U, L1M::TMat(slot, b, 0U), 32U, 32U);
        LoadL1ToL0B_NN(0U, L1M::Rhs(slot, b, 0U), 32U, 256U);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0);
        if (!hasChunk1 && (b + 1U == batchCount)) {
            if (!kb1Waited) {
                WaitBothAivMte1(PrepFlags::Kb1Ready(slot));
                kb1Waited = true;
            }
            SignalBothAivMte1(PrepFlags::SlotFree(slot));
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0);
        MmadRun(kL0cWu0, 0U, 0U, 32U, 256U, 32U, true);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);

        if (hasChunk1) {
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0);
            if constexpr (!SingleQuantFuse) {
                LoadL1ToL0A(0U, L1M::TMat(slot, b, 1U), 32U, 32U);
                LoadL1ToL0B_NN(0U, L1M::G10(slot, b), 32U, 32U);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(1);
                MmadRun(kL0cM10, 0U, 0U, 32U, 32U, 32U, true);
                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(1);
            } else {
                LoadL1ToL0A(0U, L1M::TMat(slot, b, 1U), 32U, 32U);
                LoadL1ToL0B_NN(0U, L1M::FuseKb1(slot, b), 32U, 128U);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(1);
                MmadRun(kL0cW1, 0U, 0U, 32U, 128U, 32U, true);
                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(2);
                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(2);
                CopyL0cToL1Bf16(L1M::FuseW1(slot), kL0cW1, 32U, 128U);
                AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(2);
                AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(2);
                LoadL1ToL0A(0U, L1M::FuseW1(slot), 32U, 128U);
                LoadL1ToL0B_NT(0U, L1M::K0Neg(slot, b), 32U, 128U, 32U);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(2);
                MmadRun(kL0cM10, 0U, 0U, 32U, 32U, 128U, true);
                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(1);
            }
        }

        const uint64_t pLin = cacheBasePair + b;
        const uint64_t hCubePairAddr = args->zoneHCubeBase + pLin * kHCubePairBytes;
        const uint64_t hAivUPairAddr = args->zoneHAivUBase + pLin * kHAivUPairBytes;
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
        if (hasChunk1) {
            CopyL0cToL1Bf16(L1M::Wu0(slot, b), kL0cWu0, 32U, 256U);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(1);
            CopyL0cToL1Bf16(L1M::M10(slot, b), kL0cM10, 32U, 32U);
            AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(0);
        }
        if (bypassZoneH) {
            StoreL0cToGmNdBf16<true>(ToGmAddr(hCubePairAddr + kHCubeOffW0), kL0cWu0, 32U, 128U);
            StoreL0cToGmNdBf16<true>(ToGmAddr(hAivUPairAddr + kHAivOffU0), kL0cWu0 + 32U * 128U * 4U, 32U, 128U);
        } else {
            StoreL0cToGmNdBf16<false>(ToGmAddr(hCubePairAddr + kHCubeOffW0), kL0cWu0, 32U, 128U);
            StoreL0cToGmNdBf16<false>(ToGmAddr(hAivUPairAddr + kHAivOffU0), kL0cWu0 + 32U * 128U * 4U, 32U, 128U);
        }

        if (hasChunk1) {
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(1);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(1);
            if (!kb1Waited) {
                WaitBothAivMte1(PrepFlags::Kb1Ready(slot));
                kb1Waited = true;
            }
            LoadL1ToL0A(0U, L1M::TMat(slot, b, 1U), 32U, 32U);
            LoadL1ToL0B_NN(0U, L1M::Rhs(slot, b, 1U), 32U, 256U);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(3);
            MmadRun(kL0cWu1, 0U, 0U, 32U, 256U, 32U, true);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(2);

            AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(0);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(2);
            LoadL1ToL0A(0U, L1M::M10(slot, b), 32U, 32U);
            LoadL1ToL0B_NN(0U, L1M::Wu0(slot, b), 32U, 256U);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(4);
            if (b + 1U == batchCount) {
                SignalBothAivMte1(PrepFlags::SlotFree(slot));
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(4);
            MmadRun(kL0cWu1, 0U, 0U, 32U, 256U, 32U, false);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(3);

            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(3);
            if (bypassZoneH) {
                StoreL0cToGmNdBf16<true>(ToGmAddr(hCubePairAddr + kHCubeOffW1), kL0cWu1, 32U, 128U);
                StoreL0cToGmNdBf16<true>(ToGmAddr(hAivUPairAddr + kHAivOffU1), kL0cWu1 + 32U * 128U * 4U, 32U, 128U);
            } else {
                StoreL0cToGmNdBf16<false>(ToGmAddr(hCubePairAddr + kHCubeOffW1), kL0cWu1, 32U, 128U);
                StoreL0cToGmNdBf16<false>(ToGmAddr(hAivUPairAddr + kHAivOffU1), kL0cWu1 + 32U * 128U * 4U, 32U, 128U);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(3);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(3);
    }

    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(1);
}

} // namespace DetailCube

#endif // __DAV_C310_CUBE__

// ============================================================================
// VECTOR SIDE IMPLEMENTATION (__DAV_C310_VEC__)
// ============================================================================
#if defined(__DAV_C310_VEC__)

namespace DetailVec {

using namespace AscendC;
using namespace AscendC::MicroAPI;

constexpr uint32_t kUbBytes = 248U * 1024U;
constexpr uint32_t kL1Bytes = 512U * 1024U;

constexpr static CastTrait kBf2fZero = {
    RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr static CastTrait kBf2fOne = {
    RegLayout::ONE, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr static CastTrait kF2bfZero = {
    RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr static CastTrait kF2bfOne = {
    RegLayout::ONE, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

template <typename U>
__aicore__ inline __attribute__((always_inline)) LocalTensor<U> UbT(uint32_t byteOff, uint32_t elems)
{
    return LocalTensor<U>(TPosition::VECCALC, byteOff, elems);
}

template <typename U>
__aicore__ inline __attribute__((always_inline)) __ubuf__ U* UbPtr(uint32_t byteOff)
{
    return reinterpret_cast<__ubuf__ U*>(UbT<uint8_t>(byteOff, kUbBytes - byteOff).GetPhyAddr());
}

template <typename U>
__aicore__ inline __attribute__((always_inline)) LocalTensor<U> L1T(uint32_t byteOff, uint32_t elems)
{
    return LocalTensor<U>(TPosition::A1, byteOff, elems);
}

__aicore__ inline __attribute__((always_inline)) void WaitCubeV(uint16_t flagId)
{
    CrossCoreWaitFlag<4, PIPE_V>(flagId);
}

__aicore__ inline __attribute__((always_inline)) void WaitCubeMte3(uint16_t flagId)
{
    CrossCoreWaitFlag<4, PIPE_MTE3>(flagId);
}

__aicore__ inline __attribute__((always_inline)) void SignalCubeMte3(uint16_t flagId)
{
    CrossCoreSetFlag<4, PIPE_MTE3>(flagId);
}

__aicore__ inline __attribute__((always_inline)) void CopyUbNz33ToL1(uint32_t dstL1Off, uint32_t srcUbOff, uint16_t rows)
{
    DataCopyParams p;
    p.blockCount = kDim / 16U; // 8 fractal cols
    p.blockLen   = rows;       // rows x 32B
    p.srcStride  = 1U;         // strip 1-block bank-conflict pad
    p.dstStride  = 0U;
    DataCopy(L1T<bfloat16_t>(dstL1Off, static_cast<uint32_t>(rows) * kDim),
             UbT<bfloat16_t>(srcUbOff, static_cast<uint32_t>(rows + 1U) * kDim), p);
}

__aicore__ inline __attribute__((always_inline)) void CopyUbCompactToL1(uint32_t dstL1Off, uint32_t srcUbOff, uint32_t elems)
{
    DataCopy(L1T<bfloat16_t>(dstL1Off, elems), UbT<bfloat16_t>(srcUbOff, elems), elems);
}

template <bool BypassL2>
__aicore__ inline __attribute__((always_inline)) void CopyUbCompactToGm(GM_ADDR dstAddr, uint32_t srcUbOff, uint32_t elems)
{
    GlobalTensor<bfloat16_t> dst;
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dstAddr));
    if constexpr (BypassL2) {
        dst.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
    DataCopy(dst, UbT<bfloat16_t>(srcUbOff, elems), elems);
}

// Initialize persistent P2 tables once per kernel:
//   - eye4 [16, 64] FP32 (4 copies of 16x16 identity side-by-side)
//   - strict_tril_mask [16, 16] FP32 (1.0 for i > j, 0.0 else)
//   - causal_mask_u16 [16, 16] uint16 (0xFFFF for i >= j, 0x0000 else)
__aicore__ inline __attribute__((always_inline)) void InitPersistentTables()
{
    Duplicate(UbT<float>(PrepUbMap::kP2Eye4, 16U * 64U), 0.0f, 16U * 64U);
    Duplicate(UbT<float>(PrepUbMap::kP2StrictTril, 16U * 16U), 0.0f, 16U * 16U);
    Duplicate(UbT<uint16_t>(PrepUbMap::kP2CausalMaskU16, 16U * 16U), static_cast<uint16_t>(0), 16U * 16U);
    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::V_S>(0);
    __ubuf__ float* eye4 = UbPtr<float>(PrepUbMap::kP2Eye4);
    __ubuf__ float* tril = UbPtr<float>(PrepUbMap::kP2StrictTril);
    __ubuf__ uint16_t* causal = UbPtr<uint16_t>(PrepUbMap::kP2CausalMaskU16);
    for (uint32_t i = 0U; i < 16U; ++i) {
        eye4[i * 64U + i]       = 1.0f;
        eye4[i * 64U + 16U + i] = 1.0f;
        eye4[i * 64U + 32U + i] = 1.0f;
        eye4[i * 64U + 48U + i] = 1.0f;
        causal[i * 16U + i]     = 0xFFFFU;
        for (uint32_t j = 0U; j < i; ++j) {
            tril[i * 16U + j]   = 1.0f;
            causal[i * 16U + j] = 0xFFFFU;
        }
    }
    SetFlag<HardEvent::S_V>(0);
    WaitFlag<HardEvent::S_V>(0);
}

// Issue async MTE2 prefetch for 1 chunk (32 tokens) into input ping-pong bank `inBank` (0 or 1).
// Raw streaming inputs v, g, beta (and q, k when G==1) set CACHE_MODE_DISABLE!
template <bool GateFp32, bool BetaFp32, bool BypassRawL2>
__aicore__ inline __attribute__((always_inline)) void IssueChunkPrefetch(
    const __gm__ PrepTileArgs* args, uint32_t head, uint32_t qkHead, uint32_t rowBase, uint32_t validRows, uint32_t inBank)
{
    const uint32_t inBase = PrepUbMap::kInput + inBank * PrepUbMap::kInputSlotBytes;
    const uint32_t gBase  = PrepUbMap::kG + inBank * PrepUbMap::kGSlotBytes;
    const bool bypassQk = BypassRawL2 && (args->qkGroup == 1U);

    if (validRows == 0U) {
        return;
    }

    const uint32_t betaRawUb = inBase + PrepUbMap::kInOffAux + PrepUbMap::kAuxOffBetaRaw;
    if (args->useInputStrides == 0U) {
        const uint32_t seqLen = args->seqLen;
        const uint64_t qkRowOff = (static_cast<uint64_t>(qkHead) * seqLen + rowBase) * kDim;
        const uint64_t vRowOff  = (static_cast<uint64_t>(head)   * seqLen + rowBase) * kDim;
        const uint64_t bRowOff  =  static_cast<uint64_t>(head)   * seqLen + rowBase;

        GlobalTensor<bfloat16_t> qGm, kGm, vGm;
        qGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->q) + qkRowOff);
        kGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->k) + qkRowOff);
        vGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->v) + vRowOff);
        if (bypassQk) {
            qGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            kGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
        if constexpr (BypassRawL2) {
            vGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
        DataCopy(UbT<bfloat16_t>(inBase + PrepUbMap::kInOffQ, kChunkRows * kDim), qGm, validRows * kDim);
        DataCopy(UbT<bfloat16_t>(inBase + PrepUbMap::kInOffK, kChunkRows * kDim), kGm, validRows * kDim);
        DataCopy(UbT<bfloat16_t>(inBase + PrepUbMap::kInOffV, kChunkRows * kDim), vGm, validRows * kDim);

        if constexpr (GateFp32) {
            GlobalTensor<float> gGm;
            gGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args->g) + vRowOff);
            if constexpr (BypassRawL2) {
                gGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            }
            DataCopy(UbT<float>(gBase, kChunkRows * kDim), gGm, validRows * kDim);
        } else {
            GlobalTensor<bfloat16_t> gGm;
            gGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->g) + vRowOff);
            if constexpr (BypassRawL2) {
                gGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            }
            DataCopy(UbT<bfloat16_t>(gBase, kChunkRows * kDim), gGm, validRows * kDim);
        }

        if constexpr (BetaFp32) {
            GlobalTensor<float> bGm;
            bGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args->beta) + bRowOff);
            if constexpr (BypassRawL2) {
                bGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            }
            DataCopyPad(UbT<float>(betaRawUb, kChunkRows), bGm,
                        DataCopyExtParams{1, static_cast<uint32_t>(validRows * sizeof(float)), 0, 0, 0},
                        DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
        } else {
            GlobalTensor<bfloat16_t> bGm;
            bGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->beta) + bRowOff);
            if constexpr (BypassRawL2) {
                bGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            }
            DataCopyPad(UbT<bfloat16_t>(betaRawUb, kChunkRows), bGm,
                        DataCopyExtParams{1, static_cast<uint32_t>(validRows * sizeof(bfloat16_t)), 0, 0, 0},
                        DataCopyPadExtParams<bfloat16_t>{false, 0, 0, static_cast<bfloat16_t>(0)});
        }
    } else {
        const uint64_t qTok = args->inputStrides[0][1];
        const uint64_t kTok = args->inputStrides[1][1];
        const uint64_t vTok = args->inputStrides[2][1];
        const uint64_t gTok = args->inputStrides[3][1];
        const uint64_t bTok = args->inputStrides[4][1];
        const uint64_t qOff = static_cast<uint64_t>(qkHead) * args->inputStrides[0][0] + static_cast<uint64_t>(rowBase) * qTok;
        const uint64_t kOff = static_cast<uint64_t>(qkHead) * args->inputStrides[1][0] + static_cast<uint64_t>(rowBase) * kTok;
        const uint64_t vOff = static_cast<uint64_t>(head)   * args->inputStrides[2][0] + static_cast<uint64_t>(rowBase) * vTok;
        const uint64_t gOff = static_cast<uint64_t>(head)   * args->inputStrides[3][0] + static_cast<uint64_t>(rowBase) * gTok;
        const uint64_t bOff = static_cast<uint64_t>(head)   * args->inputStrides[4][0] + static_cast<uint64_t>(rowBase) * bTok;

        const DataCopyPadExtParams<bfloat16_t> padBf16{false, 0, 0, static_cast<bfloat16_t>(0)};
        const DataCopyPadExtParams<float> padFp32{false, 0, 0, 0.0f};

        GlobalTensor<bfloat16_t> qGm, kGm, vGm;
        qGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->q) + qOff);
        kGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->k) + kOff);
        vGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->v) + vOff);
        if (bypassQk) {
            qGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            kGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
        if constexpr (BypassRawL2) {
            vGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
        if (qTok == kDim) {
            DataCopy(UbT<bfloat16_t>(inBase + PrepUbMap::kInOffQ, kChunkRows * kDim), qGm, validRows * kDim);
        } else {
            DataCopyPad(UbT<bfloat16_t>(inBase + PrepUbMap::kInOffQ, kChunkRows * kDim), qGm,
                        DataCopyExtParams{static_cast<uint16_t>(validRows), static_cast<uint32_t>(kDim * sizeof(bfloat16_t)),
                                          static_cast<uint32_t>((qTok - kDim) * sizeof(bfloat16_t)), 0U, 0U}, padBf16);
        }
        if (kTok == kDim) {
            DataCopy(UbT<bfloat16_t>(inBase + PrepUbMap::kInOffK, kChunkRows * kDim), kGm, validRows * kDim);
        } else {
            DataCopyPad(UbT<bfloat16_t>(inBase + PrepUbMap::kInOffK, kChunkRows * kDim), kGm,
                        DataCopyExtParams{static_cast<uint16_t>(validRows), static_cast<uint32_t>(kDim * sizeof(bfloat16_t)),
                                          static_cast<uint32_t>((kTok - kDim) * sizeof(bfloat16_t)), 0U, 0U}, padBf16);
        }
        if (vTok == kDim) {
            DataCopy(UbT<bfloat16_t>(inBase + PrepUbMap::kInOffV, kChunkRows * kDim), vGm, validRows * kDim);
        } else {
            DataCopyPad(UbT<bfloat16_t>(inBase + PrepUbMap::kInOffV, kChunkRows * kDim), vGm,
                        DataCopyExtParams{static_cast<uint16_t>(validRows), static_cast<uint32_t>(kDim * sizeof(bfloat16_t)),
                                          static_cast<uint32_t>((vTok - kDim) * sizeof(bfloat16_t)), 0U, 0U}, padBf16);
        }

        if constexpr (GateFp32) {
            GlobalTensor<float> gGm;
            gGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args->g) + gOff);
            if constexpr (BypassRawL2) {
                gGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            }
            if (gTok == kDim) {
                DataCopy(UbT<float>(gBase, kChunkRows * kDim), gGm, validRows * kDim);
            } else {
                DataCopyPad(UbT<float>(gBase, kChunkRows * kDim), gGm,
                            DataCopyExtParams{static_cast<uint16_t>(validRows), static_cast<uint32_t>(kDim * sizeof(float)),
                                              static_cast<uint32_t>((gTok - kDim) * sizeof(float)), 0U, 0U}, padFp32);
            }
        } else {
            GlobalTensor<bfloat16_t> gGm;
            gGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->g) + gOff);
            if constexpr (BypassRawL2) {
                gGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            }
            if (gTok == kDim) {
                DataCopy(UbT<bfloat16_t>(gBase, kChunkRows * kDim), gGm, validRows * kDim);
            } else {
                DataCopyPad(UbT<bfloat16_t>(gBase, kChunkRows * kDim), gGm,
                            DataCopyExtParams{static_cast<uint16_t>(validRows), static_cast<uint32_t>(kDim * sizeof(bfloat16_t)),
                                              static_cast<uint32_t>((gTok - kDim) * sizeof(bfloat16_t)), 0U, 0U}, padBf16);
            }
        }

        if constexpr (BetaFp32) {
            GlobalTensor<float> bGm;
            bGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args->beta) + bOff);
            if constexpr (BypassRawL2) {
                bGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            }
            if (bTok == 1ULL) {
                DataCopyPad(UbT<float>(betaRawUb, kChunkRows), bGm,
                            DataCopyExtParams{1, static_cast<uint32_t>(validRows * sizeof(float)), 0, 0, 0}, padFp32);
            } else {
                DataCopyPad<float, PaddingMode::Compact>(
                    UbT<float>(betaRawUb, kChunkRows), bGm,
                    DataCopyExtParams{static_cast<uint16_t>(validRows), static_cast<uint32_t>(sizeof(float)),
                                      static_cast<uint32_t>((bTok - 1ULL) * sizeof(float)), 0U, 0U}, padFp32);
            }
        } else {
            GlobalTensor<bfloat16_t> bGm;
            bGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->beta) + bOff);
            if constexpr (BypassRawL2) {
                bGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            }
            if (bTok == 1ULL) {
                DataCopyPad(UbT<bfloat16_t>(betaRawUb, kChunkRows), bGm,
                            DataCopyExtParams{1, static_cast<uint32_t>(validRows * sizeof(bfloat16_t)), 0, 0, 0}, padBf16);
            } else {
                DataCopyPad<bfloat16_t, PaddingMode::Compact>(
                    UbT<bfloat16_t>(betaRawUb, kChunkRows), bGm,
                    DataCopyExtParams{static_cast<uint16_t>(validRows), static_cast<uint32_t>(sizeof(bfloat16_t)),
                                      static_cast<uint32_t>((bTok - 1ULL) * sizeof(bfloat16_t)), 0U, 0U}, padBf16);
            }
        }
    }
}

// ============================================================================
// P0 Part 1: Gate evaluation (Key 0/6/8), Beta sigmoid, Q/K L2 Norm,
//            and 5-Stage Deterministic Hillis-Steele Tree Cumsum!
// Outputs:
//   - gEven [32, 64] FP32 at gBase+0,   holding G_0[0..15] & G_1_local[0..15]
//   - gOdd  [32, 64] FP32 at gBase+8K,  holding G_0[0..15] & G_1_local[0..15]
//   - betaF32 [32] FP32 at betaF32Ub
//   - dLocal [128] FP32 (exp(g_total)) at dLocalUb
// ============================================================================
// Cold helper: ONLY called when needRepair == true (0.001% extreme inputs: G_local < -72, DirectLog > 0, |beta| > 1, |qScale| > 4).
// Re-evaluates per-step gate values from untouched raw gBase -> kWorkHsTmp so RunP0RepairChunk runs unchanged.
template <GateKindV2 GK, bool GateFp32>
__aicore__ inline void RunGateEvalPerStepForRepair(
    uint32_t gBase, uint32_t dtUb, uint32_t validRows, float alpha, float lowerBound)
{
    __ubuf__ float* dstEven = UbPtr<float>(PrepUbMap::kWorkHsTmp);
    __ubuf__ float* dstOdd  = UbPtr<float>(PrepUbMap::kWorkHsTmp + 8U * 1024U);
    __ubuf__ float* dtPtr   = UbPtr<float>(dtUb);
    __VEC_SCOPE__ {
        MaskReg all16 = CreateMask<uint16_t, MaskPattern::ALL>();
        MaskReg all32 = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> be, bo, lower, zero, thresh, limit;
        if constexpr (GK != GateKindV2::DirectLog) {
            DataCopy<float, LoadDist::DIST_DINTLV_B32>(be, bo, dtPtr);
        }
        if constexpr (GK == GateKindV2::BoundedSigmoid) {
            Duplicate(lower, lowerBound);
        }
        if constexpr (GK == GateKindV2::Softplus) {
            Duplicate(zero, 0.0f);
            Duplicate(thresh, -16.0f);
            Duplicate(limit, 88.72283f);
        }
        for (uint16_t r = 0U; r < static_cast<uint16_t>(kChunkRows); ++r) {
            RegTensor<float> e, o;
            if (r < static_cast<uint16_t>(validRows)) {
                if constexpr (GateFp32) {
                    DataCopy<float, LoadDist::DIST_DINTLV_B32>(e, o, UbPtr<float>(gBase) + r * kDim);
                } else {
                    RegTensor<bfloat16_t> raw;
                    DataCopy(raw, UbPtr<bfloat16_t>(gBase) + r * kDim);
                    Cast<float, bfloat16_t, kBf2fZero>(e, raw, all16);
                    Cast<float, bfloat16_t, kBf2fOne>(o, raw, all16);
                }
                if constexpr (GK == GateKindV2::BoundedSigmoid) {
                    Add(e, e, be, all32); Add(o, o, bo, all32);
                    Muls(e, e, alpha, all32); Muls(o, o, alpha, all32);
                    Exp(e, e, all32); Exp(o, o, all32);
                    Adds(e, e, 1.0f, all32); Adds(o, o, 1.0f, all32);
                    Div(e, lower, e, all32); Div(o, lower, o, all32);
                } else if constexpr (GK == GateKindV2::Softplus) {
                    Add(e, e, be, all32); Add(o, o, bo, all32);
                    {
                        MaskReg small; RegTensor<float> u, sum, res, pos;
                        Compare<float, CMPMODE::LT>(small, e, thresh, all32);
                        Max(pos, e, zero, all32); Abs(u, e, all32);
                        FusedExpSub(u, zero, u, all32);
                        Adds(sum, u, 1.0f, all32); Adds(res, sum, -1.0f, all32);
                        Sub(res, u, res, all32); Div(res, res, sum, all32);
                        Ln(u, sum, all32); Add(u, u, res, all32); Add(u, u, pos, all32);
                        Select(u, limit, u, small); Ln(u, u, all32); Select(u, e, u, small);
                        Adds(u, u, alpha, all32); Min(u, u, limit, all32);
                        Exp(u, u, all32); Muls(e, u, -1.0f, all32);
                    }
                    {
                        MaskReg small; RegTensor<float> u, sum, res, pos;
                        Compare<float, CMPMODE::LT>(small, o, thresh, all32);
                        Max(pos, o, zero, all32); Abs(u, o, all32);
                        FusedExpSub(u, zero, u, all32);
                        Adds(sum, u, 1.0f, all32); Adds(res, sum, -1.0f, all32);
                        Sub(res, u, res, all32); Div(res, res, sum, all32);
                        Ln(u, sum, all32); Add(u, u, res, all32); Add(u, u, pos, all32);
                        Select(u, limit, u, small); Ln(u, u, all32); Select(u, o, u, small);
                        Adds(u, u, alpha, all32); Min(u, u, limit, all32);
                        Exp(u, u, all32); Muls(o, u, -1.0f, all32);
                    }
                }
            } else {
                Duplicate(e, 0.0f);
                Duplicate(o, 0.0f);
            }
            DataCopy(dstEven + r * 64U, e, all32);
            DataCopy(dstOdd  + r * 64U, o, all32);
        }
    }
    PipeBarrier<PIPE_V>();
}

// Hot 1-pass fused Gate Evaluation + Deterministic 4-Chain Register Cumsum (reads raw gBase RO -> prefix sums in kWorkHsTmp).
// When TrackExcess == true, tracks DirectLog > 0 / G_local < -72 in registers with ZERO extra UB traffic!
template <GateKindV2 GK, bool GateFp32, bool TrackExcess, bool ReduceInGate>
__aicore__ inline __attribute__((always_inline)) void RunGateEvalAndCumsum1Pass(
    uint32_t gBase, uint32_t dtUb, uint32_t validRows, float alpha, float lowerBound)
{
    __ubuf__ float* dstEven = UbPtr<float>(PrepUbMap::kWorkHsTmp);
    __ubuf__ float* dstOdd  = UbPtr<float>(PrepUbMap::kWorkHsTmp + 8U * 1024U);
    __ubuf__ float* dtPtr   = UbPtr<float>(dtUb);
    __VEC_SCOPE__ {
        MaskReg all16 = CreateMask<uint16_t, MaskPattern::ALL>();
        MaskReg all32 = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> be, bo, lower, zero, thresh, limit, posEx;
        RegTensor<float> acc0e, acc0o, acc1e, acc1o;
        Duplicate(acc0e, 0.0f); Duplicate(acc0o, 0.0f);
        Duplicate(acc1e, 0.0f); Duplicate(acc1o, 0.0f);
        if constexpr (TrackExcess && GK == GateKindV2::DirectLog) {
            Duplicate(posEx, 0.0f);
        }
        if constexpr (GK != GateKindV2::DirectLog) {
            DataCopy<float, LoadDist::DIST_DINTLV_B32>(be, bo, dtPtr);
        }
        if constexpr (GK == GateKindV2::BoundedSigmoid) {
            Duplicate(lower, lowerBound);
        }
        if constexpr (GK == GateKindV2::Softplus) {
            Duplicate(zero, 0.0f);
            Duplicate(thresh, -16.0f);
            Duplicate(limit, 88.72283f);
        }
        if (validRows == kChunkRows) {
            // Fast hot path (branch-free -> hardware VLOOPV2_V310!)
            for (uint16_t i = 0U; i < 16U; ++i) {
                RegTensor<float> e, o;
                // Band 0: row i
                if constexpr (GateFp32) {
                    DataCopy<float, LoadDist::DIST_DINTLV_B32>(e, o, UbPtr<float>(gBase) + i * kDim);
                } else {
                    RegTensor<bfloat16_t> raw;
                    DataCopy(raw, UbPtr<bfloat16_t>(gBase) + i * kDim);
                    Cast<float, bfloat16_t, kBf2fZero>(e, raw, all16);
                    Cast<float, bfloat16_t, kBf2fOne>(o, raw, all16);
                }
                if constexpr (GK == GateKindV2::BoundedSigmoid) {
                    Add(e, e, be, all32); Add(o, o, bo, all32);
                    Muls(e, e, alpha, all32); Muls(o, o, alpha, all32);
                    Exp(e, e, all32); Exp(o, o, all32);
                    Adds(e, e, 1.0f, all32); Adds(o, o, 1.0f, all32);
                    Div(e, lower, e, all32); Div(o, lower, o, all32);
                } else if constexpr (GK == GateKindV2::Softplus) {
                    Add(e, e, be, all32); Add(o, o, bo, all32);
                    {
                        MaskReg small; RegTensor<float> u, sum, res, pos;
                        Compare<float, CMPMODE::LT>(small, e, thresh, all32);
                        Max(pos, e, zero, all32); Abs(u, e, all32);
                        FusedExpSub(u, zero, u, all32);
                        Adds(sum, u, 1.0f, all32); Adds(res, sum, -1.0f, all32);
                        Sub(res, u, res, all32); Div(res, res, sum, all32);
                        Ln(u, sum, all32); Add(u, u, res, all32); Add(u, u, pos, all32);
                        Select(u, limit, u, small); Ln(u, u, all32); Select(u, e, u, small);
                        Adds(u, u, alpha, all32); Min(u, u, limit, all32);
                        Exp(u, u, all32); Muls(e, u, -1.0f, all32);
                    }
                    {
                        MaskReg small; RegTensor<float> u, sum, res, pos;
                        Compare<float, CMPMODE::LT>(small, o, thresh, all32);
                        Max(pos, o, zero, all32); Abs(u, o, all32);
                        FusedExpSub(u, zero, u, all32);
                        Adds(sum, u, 1.0f, all32); Adds(res, sum, -1.0f, all32);
                        Sub(res, u, res, all32); Div(res, res, sum, all32);
                        Ln(u, sum, all32); Add(u, u, res, all32); Add(u, u, pos, all32);
                        Select(u, limit, u, small); Ln(u, u, all32); Select(u, o, u, small);
                        Adds(u, u, alpha, all32); Min(u, u, limit, all32);
                        Exp(u, u, all32); Muls(o, u, -1.0f, all32);
                    }
                } else if constexpr (TrackExcess) {
                    Max(posEx, posEx, e, all32);
                    Max(posEx, posEx, o, all32);
                }
                Add(acc0e, acc0e, e, all32);
                Add(acc0o, acc0o, o, all32);
                DataCopy(dstEven + i * 64U, acc0e, all32);
                DataCopy(dstOdd  + i * 64U, acc0o, all32);

                // Band 1: row i + 16
                const uint16_t r1 = static_cast<uint16_t>(i + 16U);
                if constexpr (GateFp32) {
                    DataCopy<float, LoadDist::DIST_DINTLV_B32>(e, o, UbPtr<float>(gBase) + r1 * kDim);
                } else {
                    RegTensor<bfloat16_t> raw;
                    DataCopy(raw, UbPtr<bfloat16_t>(gBase) + r1 * kDim);
                    Cast<float, bfloat16_t, kBf2fZero>(e, raw, all16);
                    Cast<float, bfloat16_t, kBf2fOne>(o, raw, all16);
                }
                if constexpr (GK == GateKindV2::BoundedSigmoid) {
                    Add(e, e, be, all32); Add(o, o, bo, all32);
                    Muls(e, e, alpha, all32); Muls(o, o, alpha, all32);
                    Exp(e, e, all32); Exp(o, o, all32);
                    Adds(e, e, 1.0f, all32); Adds(o, o, 1.0f, all32);
                    Div(e, lower, e, all32); Div(o, lower, o, all32);
                } else if constexpr (GK == GateKindV2::Softplus) {
                    Add(e, e, be, all32); Add(o, o, bo, all32);
                    {
                        MaskReg small; RegTensor<float> u, sum, res, pos;
                        Compare<float, CMPMODE::LT>(small, e, thresh, all32);
                        Max(pos, e, zero, all32); Abs(u, e, all32);
                        FusedExpSub(u, zero, u, all32);
                        Adds(sum, u, 1.0f, all32); Adds(res, sum, -1.0f, all32);
                        Sub(res, u, res, all32); Div(res, res, sum, all32);
                        Ln(u, sum, all32); Add(u, u, res, all32); Add(u, u, pos, all32);
                        Select(u, limit, u, small); Ln(u, u, all32); Select(u, e, u, small);
                        Adds(u, u, alpha, all32); Min(u, u, limit, all32);
                        Exp(u, u, all32); Muls(e, u, -1.0f, all32);
                    }
                    {
                        MaskReg small; RegTensor<float> u, sum, res, pos;
                        Compare<float, CMPMODE::LT>(small, o, thresh, all32);
                        Max(pos, o, zero, all32); Abs(u, o, all32);
                        FusedExpSub(u, zero, u, all32);
                        Adds(sum, u, 1.0f, all32); Adds(res, sum, -1.0f, all32);
                        Sub(res, u, res, all32); Div(res, res, sum, all32);
                        Ln(u, sum, all32); Add(u, u, res, all32); Add(u, u, pos, all32);
                        Select(u, limit, u, small); Ln(u, u, all32); Select(u, o, u, small);
                        Adds(u, u, alpha, all32); Min(u, u, limit, all32);
                        Exp(u, u, all32); Muls(o, u, -1.0f, all32);
                    }
                } else if constexpr (TrackExcess) {
                    Max(posEx, posEx, e, all32);
                    Max(posEx, posEx, o, all32);
                }
                Add(acc1e, acc1e, e, all32);
                Add(acc1o, acc1o, o, all32);
                DataCopy(dstEven + r1 * 64U, acc1e, all32);
                DataCopy(dstOdd  + r1 * 64U, acc1o, all32);
            }
        } else {
            for (uint16_t i = 0U; i < 16U; ++i) {
                {
                    RegTensor<float> e, o;
                    if (i < static_cast<uint16_t>(validRows)) {
                        if constexpr (GateFp32) {
                            DataCopy<float, LoadDist::DIST_DINTLV_B32>(e, o, UbPtr<float>(gBase) + i * kDim);
                        } else {
                            RegTensor<bfloat16_t> raw;
                            DataCopy(raw, UbPtr<bfloat16_t>(gBase) + i * kDim);
                            Cast<float, bfloat16_t, kBf2fZero>(e, raw, all16);
                            Cast<float, bfloat16_t, kBf2fOne>(o, raw, all16);
                        }
                        if constexpr (GK == GateKindV2::BoundedSigmoid) {
                            Add(e, e, be, all32); Add(o, o, bo, all32);
                            Muls(e, e, alpha, all32); Muls(o, o, alpha, all32);
                            Exp(e, e, all32); Exp(o, o, all32);
                            Adds(e, e, 1.0f, all32); Adds(o, o, 1.0f, all32);
                            Div(e, lower, e, all32); Div(o, lower, o, all32);
                        } else if constexpr (GK == GateKindV2::Softplus) {
                            Add(e, e, be, all32); Add(o, o, bo, all32);
                            {
                                MaskReg small; RegTensor<float> u, sum, res, pos;
                                Compare<float, CMPMODE::LT>(small, e, thresh, all32);
                                Max(pos, e, zero, all32); Abs(u, e, all32);
                                FusedExpSub(u, zero, u, all32);
                                Adds(sum, u, 1.0f, all32); Adds(res, sum, -1.0f, all32);
                                Sub(res, u, res, all32); Div(res, res, sum, all32);
                                Ln(u, sum, all32); Add(u, u, res, all32); Add(u, u, pos, all32);
                                Select(u, limit, u, small); Ln(u, u, all32); Select(u, e, u, small);
                                Adds(u, u, alpha, all32); Min(u, u, limit, all32);
                                Exp(u, u, all32); Muls(e, u, -1.0f, all32);
                            }
                            {
                                MaskReg small; RegTensor<float> u, sum, res, pos;
                                Compare<float, CMPMODE::LT>(small, o, thresh, all32);
                                Max(pos, o, zero, all32); Abs(u, o, all32);
                                FusedExpSub(u, zero, u, all32);
                                Adds(sum, u, 1.0f, all32); Adds(res, sum, -1.0f, all32);
                                Sub(res, u, res, all32); Div(res, res, sum, all32);
                                Ln(u, sum, all32); Add(u, u, res, all32); Add(u, u, pos, all32);
                                Select(u, limit, u, small); Ln(u, u, all32); Select(u, o, u, small);
                                Adds(u, u, alpha, all32); Min(u, u, limit, all32);
                                Exp(u, u, all32); Muls(o, u, -1.0f, all32);
                            }
                        } else if constexpr (TrackExcess) {
                            Max(posEx, posEx, e, all32);
                            Max(posEx, posEx, o, all32);
                        }
                        Add(acc0e, acc0e, e, all32);
                        Add(acc0o, acc0o, o, all32);
                    }
                    DataCopy(dstEven + i * 64U, acc0e, all32);
                    DataCopy(dstOdd  + i * 64U, acc0o, all32);
                }
                const uint16_t r1 = static_cast<uint16_t>(i + 16U);
                {
                    RegTensor<float> e, o;
                    if (r1 < static_cast<uint16_t>(validRows)) {
                        if constexpr (GateFp32) {
                            DataCopy<float, LoadDist::DIST_DINTLV_B32>(e, o, UbPtr<float>(gBase) + r1 * kDim);
                        } else {
                            RegTensor<bfloat16_t> raw;
                            DataCopy(raw, UbPtr<bfloat16_t>(gBase) + r1 * kDim);
                            Cast<float, bfloat16_t, kBf2fZero>(e, raw, all16);
                            Cast<float, bfloat16_t, kBf2fOne>(o, raw, all16);
                        }
                        if constexpr (GK == GateKindV2::BoundedSigmoid) {
                            Add(e, e, be, all32); Add(o, o, bo, all32);
                            Muls(e, e, alpha, all32); Muls(o, o, alpha, all32);
                            Exp(e, e, all32); Exp(o, o, all32);
                            Adds(e, e, 1.0f, all32); Adds(o, o, 1.0f, all32);
                            Div(e, lower, e, all32); Div(o, lower, o, all32);
                        } else if constexpr (GK == GateKindV2::Softplus) {
                            Add(e, e, be, all32); Add(o, o, bo, all32);
                            {
                                MaskReg small; RegTensor<float> u, sum, res, pos;
                                Compare<float, CMPMODE::LT>(small, e, thresh, all32);
                                Max(pos, e, zero, all32); Abs(u, e, all32);
                                FusedExpSub(u, zero, u, all32);
                                Adds(sum, u, 1.0f, all32); Adds(res, sum, -1.0f, all32);
                                Sub(res, u, res, all32); Div(res, res, sum, all32);
                                Ln(u, sum, all32); Add(u, u, res, all32); Add(u, u, pos, all32);
                                Select(u, limit, u, small); Ln(u, u, all32); Select(u, e, u, small);
                                Adds(u, u, alpha, all32); Min(u, u, limit, all32);
                                Exp(u, u, all32); Muls(e, u, -1.0f, all32);
                            }
                            {
                                MaskReg small; RegTensor<float> u, sum, res, pos;
                                Compare<float, CMPMODE::LT>(small, o, thresh, all32);
                                Max(pos, o, zero, all32); Abs(u, o, all32);
                                FusedExpSub(u, zero, u, all32);
                                Adds(sum, u, 1.0f, all32); Adds(res, sum, -1.0f, all32);
                                Sub(res, u, res, all32); Div(res, res, sum, all32);
                                Ln(u, sum, all32); Add(u, u, res, all32); Add(u, u, pos, all32);
                                Select(u, limit, u, small); Ln(u, u, all32); Select(u, o, u, small);
                                Adds(u, u, alpha, all32); Min(u, u, limit, all32);
                                Exp(u, u, all32); Muls(o, u, -1.0f, all32);
                            }
                        } else if constexpr (TrackExcess) {
                            Max(posEx, posEx, e, all32);
                            Max(posEx, posEx, o, all32);
                        }
                        Add(acc1e, acc1e, e, all32);
                        Add(acc1o, acc1o, o, all32);
                    }
                    DataCopy(dstEven + r1 * 64U, acc1e, all32);
                    DataCopy(dstOdd  + r1 * 64U, acc1o, all32);
                }
            }
        }
        if constexpr (TrackExcess) {
            if constexpr (GK == GateKindV2::BoundedSigmoid) {
                RegTensor<float> ex;
                Duplicate(ex, 0.0f);
                DataCopy(UbPtr<float>(PrepUbMap::kGuardExcessUb), ex, all32);
            } else {
                RegTensor<float> totE, totO, mn;
                Add(totE, acc0e, acc1e, all32);
                Add(totO, acc0o, acc1o, all32);
                Min(mn, acc0e, acc0o, all32);
                Min(mn, mn, acc1e, all32);
                Min(mn, mn, acc1o, all32);
                Min(mn, mn, totE,  all32);
                Min(mn, mn, totO,  all32);
                Muls(mn, mn, -1.0f, all32);
                Adds(mn, mn, -72.0f, all32);
                if constexpr (GK == GateKindV2::DirectLog) {
                    Max(mn, mn, posEx, all32);
                }
                if constexpr (ReduceInGate) {
                    ReduceMax(mn, mn, all32);
                }
                DataCopy(UbPtr<float>(PrepUbMap::kGuardExcessUb), mn, all32);
            }
        }
    }
}

template <uint32_t KeyId, bool GateFp32, bool BetaFp32, bool WriteTrainAux = false>
__aicore__ inline __attribute__((always_inline)) bool RunP0GateNormTreeCumsum(
    uint32_t inBank, uint32_t validRows, float alpha, float lowerBound, float queryScale, float eps,
    uint32_t mathMode, uint32_t betaF32Ub, uint32_t diagSaveUb)
{
    using Traits = PrepKeyTraits<KeyId>;
    const GateKindV2 gateKind = ResolveGateKindV2<KeyId>(mathMode);
    const bool doNormQk       = ResolveNormQkV2<KeyId>(mathMode);
    const bool doSigBeta      = ResolveSigBetaV2<KeyId>(mathMode);
    const uint32_t inBase = PrepUbMap::kInput + inBank * PrepUbMap::kInputSlotBytes;
    const uint32_t gBase  = PrepUbMap::kG + inBank * PrepUbMap::kGSlotBytes;
    const uint32_t qUb    = inBase + PrepUbMap::kInOffQ;
    const uint32_t kUb    = inBase + PrepUbMap::kInOffK;
    const uint32_t vUb    = inBase + PrepUbMap::kInOffV;
    const uint32_t bRawUb = inBase + PrepUbMap::kInOffAux + PrepUbMap::kAuxOffBetaRaw;
    const uint32_t dtUb   = PrepUbMap::kInput + PrepUbMap::kInOffAux + PrepUbMap::kAuxOffDtBias;

    // 1. Tail padding (zero Q/K/V, pad G with -Inf for BoundedSigmoid or 0.0 for DirectLog/Softplus)
    if (validRows < kChunkRows) {
        const uint32_t padRows = kChunkRows - validRows;
        Duplicate(UbT<uint16_t>(qUb + validRows * kDim * 2U, padRows * kDim), static_cast<uint16_t>(0), padRows * kDim);
        Duplicate(UbT<uint16_t>(kUb + validRows * kDim * 2U, padRows * kDim), static_cast<uint16_t>(0), padRows * kDim);
        Duplicate(UbT<uint16_t>(vUb + validRows * kDim * 2U, padRows * kDim), static_cast<uint16_t>(0), padRows * kDim);
        if constexpr (GateFp32) {
            float padG = 0.0f;
            if (gateKind == GateKindV2::BoundedSigmoid) {
                uint32_t ninf = 0xFF800000U;
                padG = *reinterpret_cast<const float*>(&ninf);
            }
            Duplicate(UbT<float>(gBase + validRows * kDim * 4U, padRows * kDim), padG, padRows * kDim);
        } else {
            uint16_t padG = (gateKind == GateKindV2::BoundedSigmoid) ? 0xFF80U : 0U;
            Duplicate(UbT<uint16_t>(gBase + validRows * kDim * 2U, padRows * kDim), padG, padRows * kDim);
        }
        PipeBarrier<PIPE_V>();
    }

    // Early V_S(0) signal for static SigmoidBeta keys (Keys 4/6/8/10): hides V_S latency behind Beta + L2Norm Pass 1!
    constexpr bool kEarlyVsAfterGate = Traits::kGuardNeedsVecCheck && !Traits::kFlex && Traits::kSigmoidBeta;

    // 2+3. Hot 1-Pass Speculative Gate Evaluation + Deterministic 4-Chain Register Cumsum!
    //      Reads raw gBase RO -> writes prefix sums directly into kWorkHsTmp (0 2-pass traffic, 0 16 KiB copy, 0 MTE3_V stall!).
    if constexpr (Traits::kFlex) {
        if (gateKind == GateKindV2::BoundedSigmoid) {
            RunGateEvalAndCumsum1Pass<GateKindV2::BoundedSigmoid, GateFp32, true, false>(gBase, dtUb, validRows, alpha, lowerBound);
        } else if (gateKind == GateKindV2::DirectLog) {
            RunGateEvalAndCumsum1Pass<GateKindV2::DirectLog, GateFp32, true, false>(gBase, dtUb, validRows, alpha, lowerBound);
        } else {
            RunGateEvalAndCumsum1Pass<GateKindV2::Softplus, GateFp32, true, false>(gBase, dtUb, validRows, alpha, lowerBound);
        }
    } else {
        RunGateEvalAndCumsum1Pass<Traits::kGate, GateFp32, Traits::kGuardNeedsVecCheck, kEarlyVsAfterGate>(gBase, dtUb, validRows, alpha, lowerBound);
    }
    if constexpr (kEarlyVsAfterGate) {
        SetFlag<HardEvent::V_S>(0);
    } else if constexpr (Traits::kGuardNeedsVecCheck) {
        PipeBarrier<PIPE_V>();
    }

    // 4. Beta activation (Sigmoid + tail zero mask)
    __VEC_SCOPE__ {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> x, zero, one, idx, vLim;
        Duplicate(zero, 0.0f);
        Duplicate(one, 1.0f);
        if constexpr (BetaFp32) {
            DataCopy(x, UbPtr<float>(bRawUb));
        } else {
            DataCopy<uint16_t, LoadDist::DIST_US_B16>(
                reinterpret_cast<RegTensor<uint16_t>&>(x), UbPtr<uint16_t>(bRawUb));
            ShiftLefts(reinterpret_cast<RegTensor<uint32_t>&>(x),
                       reinterpret_cast<RegTensor<uint32_t>&>(x), static_cast<int16_t>(16), all);
        }
        if (doSigBeta) {
            FusedExpSub(x, zero, x, all);
            Adds(x, x, 1.0f, all);
            Div(x, one, x, all);
        }
        if (validRows < kChunkRows) {
            Arange(idx, 0.0f);
            Duplicate(vLim, static_cast<float>(validRows));
            MaskReg validMask;
            Compare<float, CMPMODE::LT>(validMask, idx, vLim, all);
            Select(x, x, zero, validMask);
        }
        uint32_t cnt32 = kChunkRows;
        MaskReg m32 = UpdateMask<float>(cnt32);
        DataCopy(UbPtr<float>(betaF32Ub), x, m32);
        if constexpr (Traits::kGuardNeedsVecCheck && !kEarlyVsAfterGate) {
            RegTensor<float> ex;
            DataCopy(ex, UbPtr<float>(PrepUbMap::kGuardExcessUb));
            if (!doSigBeta) {
                RegTensor<float> bx;
                Select(bx, x, zero, m32);
                Abs(bx, bx, all);
                Adds(bx, bx, -1.0f, all);
                Max(ex, ex, bx, all);
            }
            ReduceMax(ex, ex, all);
            DataCopy(UbPtr<float>(PrepUbMap::kGuardExcessUb), ex, all);
        }
    }
    // Signal V_S(0) right after Beta for RawBeta/Flex keys: hides V_S latency behind L2Norm Pass 1!
    if constexpr (Traits::kGuardNeedsVecCheck && !kEarlyVsAfterGate) {
        SetFlag<HardEvent::V_S>(0);
    }

    // 5. Q & K L2 Normalization Pass 1 ONLY (invQ [32], invK [32])
    //    Wave 70 contract: RawQk (!doNormQk) inputs are externally L2-normalized (||q||_2=||k||_2=1), so 0 vector scan!
    if (doNormQk) {
        __ubuf__ bfloat16_t* qPtr = UbPtr<bfloat16_t>(qUb);
        __ubuf__ bfloat16_t* kPtr = UbPtr<bfloat16_t>(kUb);
        __ubuf__ float* invQ = UbPtr<float>(PrepUbMap::InvQUb<WriteTrainAux>(inBank));
        __ubuf__ float* invK = UbPtr<float>(PrepUbMap::InvKUb<WriteTrainAux>(inBank));
        __VEC_SCOPE__ {
            MaskReg all16 = CreateMask<uint16_t, MaskPattern::ALL>();
            MaskReg all32 = CreateMask<float, MaskPattern::ALL>();
            UnalignReg storeQ, storeK;
            __ubuf__ float* curQ = invQ;
            __ubuf__ float* curK = invK;
            for (uint16_t r = 0U; r < static_cast<uint16_t>(kChunkRows); ++r) {
                RegTensor<bfloat16_t> rq, rk;
                RegTensor<float> qe, qo, ke, ko;
                DataCopy(rq, qPtr + r * kDim);
                DataCopy(rk, kPtr + r * kDim);
                Cast<float, bfloat16_t, kBf2fZero>(qe, rq, all16);
                Cast<float, bfloat16_t, kBf2fOne>(qo, rq, all16);
                Cast<float, bfloat16_t, kBf2fZero>(ke, rk, all16);
                Cast<float, bfloat16_t, kBf2fOne>(ko, rk, all16);
                Mul(qe, qe, qe, all32);
                AscendC::Reg::MulAddDst(qe, qo, qo, all32);
                ReduceSum(qe, qe, all32);
                DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>(curQ, qe, storeQ, 1);
                Mul(ke, ke, ke, all32);
                AscendC::Reg::MulAddDst(ke, ko, ko, all32);
                ReduceSum(ke, ke, all32);
                DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>(curK, ke, storeK, 1);
            }
            vstas(storeQ, curQ, 0, POST_UPDATE);
            vstas(storeK, curK, 0, POST_UPDATE);
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

            RegTensor<float> sq, sk, one;
            Duplicate(one, 1.0f);
            DataCopy(sq, invQ);
            DataCopy(sk, invK);
            uint32_t cnt = kChunkRows;
            MaskReg valid = UpdateMask<float>(cnt);
            Select(sq, sq, one, valid);
            Select(sk, sk, one, valid);
            Adds(sq, sq, eps, all32);
            Adds(sk, sk, eps, all32);
            Sqrt(sq, sq, all32);
            Sqrt(sk, sk, all32);
            Div(sq, one, sq, all32);
            Div(sk, one, sk, all32);
            if constexpr (!WriteTrainAux) {
                Muls(sq, sq, queryScale, all32); // Fold queryScale for INFER; RECOMPUTE keeps unscaled q_rstd!
            }
            DataCopy(invQ, sq, all32);
            DataCopy(invK, sk, all32);
        }
    }
    (void)diagSaveUb;
    PipeBarrier<PIPE_V>();

    if constexpr (Traits::kGuard) {
        const bool scalarScaleBad = !(queryScale >= -4.0f && queryScale <= 4.0f);
        bool needRepair = scalarScaleBad;
        if constexpr (Traits::kGuardNeedsVecCheck) {
            WaitFlag<HardEvent::V_S>(0);
            const float excess = UbPtr<float>(PrepUbMap::kGuardExcessUb)[0];
            needRepair = !(excess <= 0.0f) || scalarScaleBad;
        }
        if (__builtin_expect(needRepair, 0)) {
            // Cold path ONLY: re-evaluate per-step g from untouched raw gBase -> kWorkHsTmp for RunP0RepairChunk!
            if constexpr (Traits::kFlex) {
                if (gateKind == GateKindV2::BoundedSigmoid) {
                    RunGateEvalPerStepForRepair<GateKindV2::BoundedSigmoid, GateFp32>(gBase, dtUb, validRows, alpha, lowerBound);
                } else if (gateKind == GateKindV2::DirectLog) {
                    RunGateEvalPerStepForRepair<GateKindV2::DirectLog, GateFp32>(gBase, dtUb, validRows, alpha, lowerBound);
                } else {
                    RunGateEvalPerStepForRepair<GateKindV2::Softplus, GateFp32>(gBase, dtUb, validRows, alpha, lowerBound);
                }
            } else {
                RunGateEvalPerStepForRepair<Traits::kGate, GateFp32>(gBase, dtUb, validRows, alpha, lowerBound);
            }
        }
        return needRepair;
    }
    return false;
}

// ============================================================================
// P0 Part 2 (SINGLE-PASS FUSED!):
//   - Fuses L2 Norm Pass 2 + Single Exp(G) + K_plus/K_plus_B/K_minus/Kbar/K_beta
//     + Q_plus/Q_plus_B/Qbar_1 + exact diag capture + V_beta in ONE unbroken pass!
//   - Reuses dead gBase (16 KiB) for qPlusB (4.5K) + vBeta (8.5K) -> 0 mid-pass MTE3_V stall!
//   - Writes K_beta directly to SavedKb1(slot, b) on BOTH lanes (0 extra UB reload!)
//   - Direct FP32 Muls(-1.0f) negation for -Kbar_0 (lane 0) & -Qbar_1 (lane 1) (0 Xor bugs!)
// ============================================================================
// Cold kGuard repair pass (only entered when excess > 0.0f: G_local < -72, DirectLog > 0, or large raw Q/K/beta).
// Computes exact FP32 A_kk (4 KiB NZ -> args->repairBase) & BF16 A_qk (2 KiB NZ -> Zone C-Fwd GM + optional trainAqk)
// using non-positive interval sums (j, i], and builds K_res/K_plus/Q_plus/dLocal via exp(<= 0) with ZERO +Inf/NaN!
template <uint32_t KeyId, bool SingleQuantFuse, bool BypassColdZoneL2, bool WriteTrainAux>
__aicore__ inline void RunP0RepairChunk(
    const __gm__ PrepTileArgs* args, uint64_t cachePairIdx,
    uint32_t coreId, uint32_t lane, uint32_t head, uint32_t qkHead,
    uint32_t rowBase, uint32_t validRows, uint32_t slot, uint32_t b, uint32_t inBank,
    bool mergePair, bool validChunk, uint32_t betaF32Ub,
    bool waitSlotFreeMte3, bool signalP0Ready)
{
    using L1M = PrepL1Map<SingleQuantFuse>;
    const bool doNormQk  = ResolveNormQkV2<KeyId>(args->mathMode);
    const bool doSigBeta = ResolveSigBetaV2<KeyId>(args->mathMode);
    const bool qkLeader  = (head % args->qkGroup) == 0U;
    const uint32_t inBase    = PrepUbMap::kInput + inBank * PrepUbMap::kInputSlotBytes;
    const uint32_t gBaseFree = PrepUbMap::kG + inBank * PrepUbMap::kGSlotBytes;
    const uint32_t qUb       = inBase + PrepUbMap::kInOffQ;
    const uint32_t kUb       = inBase + PrepUbMap::kInOffK;
    const uint32_t vUb       = inBase + PrepUbMap::kInOffV;
    const uint32_t stepEvenUb = PrepUbMap::kWorkHsTmp;
    const uint32_t stepOddUb  = PrepUbMap::kWorkHsTmp + 8U * 1024U;
    const uint32_t dLocalUb   = PrepUbMap::SavedDLocal(slot, b);
    const uint32_t savedKqUb  = PrepUbMap::SavedKq(slot, b);
    const uint32_t savedKbUb  = PrepUbMap::SavedKb1(slot, b);

    const uint32_t kPlusUb   = PrepUbMap::kStage0;    // 8.5 KiB (reused as reverse FP32 dot buffer first!)
    const uint32_t kMinusUb  = PrepUbMap::kStage1;    // 8.5 KiB (reused as FP32 NZ A_kk/A_qk staging first!)
    const uint32_t kPlusBUb  = PrepUbMap::kStageHalf; // 4.5 KiB
    const uint32_t kResUb    = PrepUbMap::kWorkA;     // 8.5 KiB
    const uint32_t qPlusUb   = PrepUbMap::kWorkB;     // 8.5 KiB
    const uint32_t qPlusBUb  = gBaseFree;             // 4.5 KiB
    const uint32_t vBetaUb   = gBaseFree + 4608U;     // 8.5 KiB

    __ubuf__ float* evenStep = UbPtr<float>(stepEvenUb);
    __ubuf__ float* oddStep  = UbPtr<float>(stepOddUb);
    __ubuf__ bfloat16_t* kPtr = UbPtr<bfloat16_t>(kUb);
    __ubuf__ bfloat16_t* qPtr = UbPtr<bfloat16_t>(qUb);
    __ubuf__ bfloat16_t* vPtr = UbPtr<bfloat16_t>(vUb);
    __ubuf__ float* invQ = UbPtr<float>(PrepUbMap::InvQUb<WriteTrainAux>(inBank));
    __ubuf__ float* invK = UbPtr<float>(PrepUbMap::InvKUb<WriteTrainAux>(inBank));
    __ubuf__ float* bPtr = UbPtr<float>(betaF32Ub);
    const float qScaleRaw = args->queryScale;

    // 1. Normalize qUb & kUb in-place if doNormQk (note: qUb stores UNSCALED q_hat if WriteTrainAux, scaled if !WriteTrainAux!)
    if (doNormQk) {
        __VEC_SCOPE__ {
            MaskReg all16 = CreateMask<uint16_t, MaskPattern::ALL>();
            MaskReg all32 = CreateMask<float, MaskPattern::ALL>();
            for (uint16_t r = 0U; r < 32U; ++r) {
                RegTensor<bfloat16_t> rq, rk, lo, hi, pk;
                RegTensor<float> qe, qo, ke, ko, sq, sk;
                DataCopy(rq, qPtr + r * kDim);
                DataCopy(rk, kPtr + r * kDim);
                Cast<float, bfloat16_t, kBf2fZero>(qe, rq, all16); Cast<float, bfloat16_t, kBf2fOne>(qo, rq, all16);
                Cast<float, bfloat16_t, kBf2fZero>(ke, rk, all16); Cast<float, bfloat16_t, kBf2fOne>(ko, rk, all16);
                DataCopy<float, LoadDist::DIST_BRC_B32>(sq, invQ + r);
                DataCopy<float, LoadDist::DIST_BRC_B32>(sk, invK + r);
                Mul(qe, qe, sq, all32); Mul(qo, qo, sq, all32);
                Mul(ke, ke, sk, all32); Mul(ko, ko, sk, all32);
                Cast<bfloat16_t, float, kF2bfZero>(lo, qe, all16); Cast<bfloat16_t, float, kF2bfOne>(hi, qo, all16);
                Or(reinterpret_cast<RegTensor<uint16_t>&>(pk), reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
                DataCopy(qPtr + r * kDim, pk, all16);
                Cast<bfloat16_t, float, kF2bfZero>(lo, ke, all16); Cast<bfloat16_t, float, kF2bfOne>(hi, ko, all16);
                Or(reinterpret_cast<RegTensor<uint16_t>&>(pk), reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
                DataCopy(kPtr + r * kDim, pk, all16);
            }
        }
        PipeBarrier<PIPE_V>();
    }

    // 2. Exact reverse interval sum (j, i] for A_kk & A_qk in FP32 (exp(<=0) in [0,1] -> ZERO Inf/NaN!)
    constexpr uint32_t kMat = kChunkRows * kChunkRows; // 1024 floats = 4 KiB
    __ubuf__ float* scores  = UbPtr<float>(kMinusUb);  // [0..4K): A_kk FP32 NZ, [4K..8K): A_qk FP32 NZ
    __ubuf__ float* reverse = UbPtr<float>(kPlusUb);   // [0..4K): A_kk rev,     [4K..8K): A_qk rev
    Duplicate(UbT<float>(kMinusUb, 2U * kMat), 0.0f, 2U * kMat);
    PipeBarrier<PIPE_V>();
    const bool applyQScaleInDot = WriteTrainAux || !doNormQk;
    __VEC_SCOPE__ {
        MaskReg all16 = CreateMask<uint16_t, MaskPattern::ALL>();
        MaskReg all32 = CreateMask<float, MaskPattern::ALL>();
        for (uint16_t i = 0U; i < static_cast<uint16_t>(validRows); ++i) {
            RegTensor<bfloat16_t> row;
            RegTensor<float> ke, ko, qe, qo, se, so;
            DataCopy(row, kPtr + i * kDim);
            Cast<float, bfloat16_t, kBf2fZero>(ke, row, all16);
            Cast<float, bfloat16_t, kBf2fOne>(ko, row, all16);
            DataCopy(row, qPtr + i * kDim);
            Cast<float, bfloat16_t, kBf2fZero>(qe, row, all16);
            Cast<float, bfloat16_t, kBf2fOne>(qo, row, all16);
            if (applyQScaleInDot) {
                Muls(qe, qe, qScaleRaw, all32);
                Muls(qo, qo, qScaleRaw, all32);
            }
            Duplicate(se, 0.0f); Duplicate(so, 0.0f);
            UnalignReg kkStore, qkStore;
            __ubuf__ float* kk = reverse + i * kChunkRows;
            __ubuf__ float* qk = kk + kMat;
            for (uint16_t n = 0U; n <= i; ++n) {
                const uint16_t j = i - n;
                RegTensor<float> we, wo, x, y;
                DataCopy(row, kPtr + j * kDim);
                Cast<float, bfloat16_t, kBf2fZero>(we, row, all16);
                Cast<float, bfloat16_t, kBf2fOne>(wo, row, all16);
                Exp(x, se, all32); Exp(y, so, all32);
                Mul(we, we, x, all32); Mul(wo, wo, y, all32);
                Mul(x, ke, we, all32); AscendC::Reg::MulAddDst(x, ko, wo, all32); ReduceSum(x, x, all32);
                DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>(kk, x, kkStore, 1);
                Mul(y, qe, we, all32); AscendC::Reg::MulAddDst(y, qo, wo, all32); ReduceSum(y, y, all32);
                DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>(qk, y, qkStore, 1);
                DataCopy(x, evenStep + j * 64U); DataCopy(y, oddStep + j * 64U);
                Add(se, se, x, all32); Add(so, so, y, all32);
            }
            vstas(kkStore, kk, 0, POST_UPDATE);
            vstas(qkStore, qk, 0, POST_UPDATE);
        }
    }
    PipeBarrier<PIPE_V>();
    // Pack into FP32 NZ (A_kk at scores[0..1024), A_qk at scores[1024..2048))
    __VEC_SCOPE__ {
        for (uint16_t i = 0U; i < static_cast<uint16_t>(validRows); ++i) {
            const uint16_t blkCnt = static_cast<uint16_t>(i / 16U + 1U);
            for (uint16_t blk = 0U; blk < blkCnt; ++blk) {
                const uint16_t first = blk * 16U;
                const uint32_t nz = (blk * kChunkRows + i) * 16U;
                __ubuf__ float* kk = scores + nz;
                __ubuf__ float* qk = kk + kMat;
                UnalignReg kkStore, qkStore;
                const uint16_t rem = static_cast<uint16_t>(i + 1U - first);
                const uint16_t cols = (rem < 16U) ? rem : static_cast<uint16_t>(16U);
                for (uint16_t c = 0U; c < cols; ++c) {
                    const uint32_t src = i * kChunkRows + (i - first - c);
                    RegTensor<float> dot;
                    DataCopy<float, LoadDist::DIST_BRC_B32>(dot, reverse + src);
                    DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>(kk, dot, kkStore, 1);
                    DataCopy<float, LoadDist::DIST_BRC_B32>(dot, reverse + kMat + src);
                    DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>(qk, dot, qkStore, 1);
                }
                vstas(kkStore, kk, 0, POST_UPDATE);
                vstas(qkStore, qk, 0, POST_UPDATE);
            }
        }
    }
    PipeBarrier<PIPE_V>();
    // Cast A_qk FP32 NZ (scores+1024) -> BF16 NZ (qPlusUb, 2 KiB) & export A_kk FP32 -> repairBase, A_qk BF16 -> Zone C-Fwd!
    __VEC_SCOPE__ {
        MaskReg all16 = CreateMask<uint16_t, MaskPattern::ALL>();
        __ubuf__ float* srcQk = scores + kMat;
        __ubuf__ bfloat16_t* dstQk = UbPtr<bfloat16_t>(qPlusUb);
        for (uint16_t k = 0U; k < 8U; ++k) {
            RegTensor<float> e, o;
            RegTensor<bfloat16_t> lo, hi, pk;
            DataCopy<float, LoadDist::DIST_DINTLV_B32>(e, o, srcQk + k * 128U);
            Cast<bfloat16_t, float, kF2bfZero>(lo, e, all16);
            Cast<bfloat16_t, float, kF2bfOne>(hi, o, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(pk), reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy(dstQk + k * 128U, pk, all16);
        }
    }
    SetFlag<HardEvent::V_MTE3>(7);
    WaitFlag<HardEvent::V_MTE3>(7);
    if (args->repairBase != 0ULL) {
        GlobalTensor<float> repGm;
        repGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(RepairAkkAddr(args->repairBase, coreId, lane, slot, b)));
        DataCopy(repGm, UbT<float>(kMinusUb, kMat), kMat);
    }
    const uint64_t pLin = cachePairIdx;
    if (validChunk) {
        GM_ADDR aqkAddr = ToGmAddr(args->zoneCFwdBase + pLin * kCFwdPairBytes + (lane == 0U ? kCFwdOffAqk0 : kCFwdOffAqk1));
        CopyUbCompactToGm<BypassColdZoneL2>(aqkAddr, qPlusUb, kMat);
        if constexpr (WriteTrainAux) {
            if (args->trainAqk != 0ULL && validRows > 0U) {
                auto nz16 = UbT<uint16_t>(qPlusUb, kMat);
                auto st16 = UbT<uint16_t>(qPlusUb + 2048U, kMat);
                const CopyRepeatParams cp{1, 1, 2, 1};
                Copy(st16[0],  nz16[0],   16U, static_cast<uint8_t>(validRows), cp);
                Copy(st16[16], nz16[512], 16U, static_cast<uint8_t>(validRows), cp);
                SetFlag<HardEvent::V_MTE3>(6);
                WaitFlag<HardEvent::V_MTE3>(6);
                GlobalTensor<bfloat16_t> tAqk;
                tAqk.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->trainAqk) +
                                     (static_cast<uint64_t>(head) * args->seqLen + rowBase) * kChunkRows);
                tAqk.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
                DataCopy(tAqk, UbT<bfloat16_t>(qPlusUb + 2048U, kMat), validRows * kChunkRows);
            }
        }
    }
    SetFlag<HardEvent::MTE3_V>(7);
    WaitFlag<HardEvent::MTE3_V>(7);

    // 3. Zero K_minus, K_plus_B, Q_plus_B so Cube FormScores stays 100% live & NaN-free!
    Duplicate(UbT<uint16_t>(kMinusUb, 33U * kDim), static_cast<uint16_t>(0), 33U * kDim);
    Duplicate(UbT<uint16_t>(kPlusBUb, 17U * kDim), static_cast<uint16_t>(0), 17U * kDim);
    Duplicate(UbT<uint16_t>(qPlusBUb, 17U * kDim), static_cast<uint16_t>(0), 17U * kDim);
    PipeBarrier<PIPE_V>();

    // 4. Reverse exclusive suffix -> kResUb (Kbar, strictly exp(<=0)!)
    __VEC_SCOPE__ {
        MaskReg all16 = CreateMask<uint16_t, MaskPattern::ALL>();
        MaskReg all32 = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> se, so;
        Duplicate(se, 0.0f); Duplicate(so, 0.0f);
        for (uint16_t n = 0U; n < 32U; ++n) {
            const uint16_t j = 31U - n;
            RegTensor<bfloat16_t> row, lo, hi;
            RegTensor<float> x, y, e, o;
            DataCopy(row, kPtr + j * kDim);
            Cast<float, bfloat16_t, kBf2fZero>(x, row, all16); Cast<float, bfloat16_t, kBf2fOne>(y, row, all16);
            Exp(e, se, all32); Exp(o, so, all32);
            Mul(x, x, e, all32); Mul(y, y, o, all32);
            Cast<bfloat16_t, float, kF2bfZero>(lo, x, all16); Cast<bfloat16_t, float, kF2bfOne>(hi, y, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(row), reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(UbPtr<bfloat16_t>(kResUb) + j * 16U, row, 33U, all16);
            DataCopy(x, evenStep + j * 64U); DataCopy(y, oddStep + j * 64U);
            Add(se, se, x, all32); Add(so, so, y, all32);
        }
    }
    PipeBarrier<PIPE_V>();

    // 5. Forward prefix -> kPlusUb, qPlusUb, dLocal (strictly exp(<=0)!)
    __VEC_SCOPE__ {
        MaskReg all16 = CreateMask<uint16_t, MaskPattern::ALL>();
        MaskReg all32 = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> se, so, e, o;
        Duplicate(se, 0.0f); Duplicate(so, 0.0f);
        for (uint16_t i = 0U; i < 32U; ++i) {
            RegTensor<float> x, y;
            DataCopy(x, evenStep + i * 64U); DataCopy(y, oddStep + i * 64U);
            Add(se, se, x, all32); Add(so, so, y, all32);
            Exp(e, se, all32); Exp(o, so, all32);
            RegTensor<bfloat16_t> row, lo, hi;
            DataCopy(row, kPtr + i * kDim);
            Cast<float, bfloat16_t, kBf2fZero>(x, row, all16); Cast<float, bfloat16_t, kBf2fOne>(y, row, all16);
            Mul(x, x, e, all32); Mul(y, y, o, all32);
            Cast<bfloat16_t, float, kF2bfZero>(lo, x, all16); Cast<bfloat16_t, float, kF2bfOne>(hi, y, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(row), reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(UbPtr<bfloat16_t>(kPlusUb) + i * 16U, row, 33U, all16);

            DataCopy(row, qPtr + i * kDim);
            Cast<float, bfloat16_t, kBf2fZero>(x, row, all16); Cast<float, bfloat16_t, kBf2fOne>(y, row, all16);
            if (applyQScaleInDot) {
                Muls(x, x, qScaleRaw, all32); Muls(y, y, qScaleRaw, all32);
            }
            Mul(x, x, e, all32); Mul(y, y, o, all32);
            Cast<bfloat16_t, float, kF2bfZero>(lo, x, all16); Cast<bfloat16_t, float, kF2bfOne>(hi, y, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(row), reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(UbPtr<bfloat16_t>(qPlusUb) + i * 16U, row, 33U, all16);
        }
        Exp(e, se, all32); Exp(o, so, all32);
        DataCopy<float, StoreDist::DIST_INTLV_B32>(UbPtr<float>(dLocalUb), e, o, all32);
    }

    // MTE3 Burst 1 (+ optional RECOMPUTE 5 aux writes)
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    if (waitSlotFreeMte3) {
        WaitCubeMte3(PrepFlags::SlotFree(slot));
    }
    CopyUbNz33ToL1(L1M::KPlus(slot, b, lane),  kPlusUb,  32U);
    CopyUbNz33ToL1(L1M::KPlusB(slot, b, lane), kPlusBUb, 16U);
    CopyUbNz33ToL1(L1M::KMinus(slot, b, lane), kMinusUb, 32U);
    if (mergePair) {
        GlobalTensor<float> dExchGm;
        dExchGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(DecayExchangeAddr(args->scratchBase, coreId, slot, b, lane)));
        DataCopy(dExchGm, UbT<float>(dLocalUb, kDim), kDim);
    } else if (lane == 0U && validChunk) {
        GlobalTensor<float> dOutGm;
        dOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args->zoneHAivDBase + pLin * kHAivDPairBytes));
        DataCopy(dOutGm, UbT<float>(dLocalUb, kDim), kDim);
    }
    PipeBarrier<PIPE_V>();

    // Pass B (exact same K_beta, V_beta, savedKqUb & lane sign flips!)
    __VEC_SCOPE__ {
        MaskReg all16 = CreateMask<uint16_t, MaskPattern::ALL>();
        MaskReg all32 = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> b0, b1, b2, b3;
        DataCopy<float, LoadDist::DIST_E2B_B32>(b0, bPtr);
        DataCopy<float, LoadDist::DIST_E2B_B32>(b1, bPtr + 8U);
        DataCopy<float, LoadDist::DIST_E2B_B32>(b2, bPtr + 16U);
        DataCopy<float, LoadDist::DIST_E2B_B32>(b3, bPtr + 24U);
        __ubuf__ bfloat16_t* kpSrc = UbPtr<bfloat16_t>(kPlusUb);
        __ubuf__ bfloat16_t* kbDst = UbPtr<bfloat16_t>(savedKbUb);
        for (uint16_t s = 0U; s < 8U; ++s) {
            const uint32_t sOff = s * 33U * 16U;
            const uint32_t dOff = s * 32U * 16U;
            RegTensor<bfloat16_t> x, lo, hi;
            RegTensor<float> ev, od;
            DataCopy(x, kpSrc + sOff);
            Cast<float, bfloat16_t, kBf2fZero>(ev, x, all16); Cast<float, bfloat16_t, kBf2fOne>(od, x, all16);
            Mul(ev, ev, b0, all32); Mul(od, od, b0, all32);
            Cast<bfloat16_t, float, kF2bfZero>(lo, ev, all16); Cast<bfloat16_t, float, kF2bfOne>(hi, od, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy(kbDst + dOff, lo, all16);

            DataCopy(x, kpSrc + sOff + 128U);
            Cast<float, bfloat16_t, kBf2fZero>(ev, x, all16); Cast<float, bfloat16_t, kBf2fOne>(od, x, all16);
            Mul(ev, ev, b1, all32); Mul(od, od, b1, all32);
            Cast<bfloat16_t, float, kF2bfZero>(lo, ev, all16); Cast<bfloat16_t, float, kF2bfOne>(hi, od, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy(kbDst + dOff + 128U, lo, all16);

            DataCopy(x, kpSrc + sOff + 256U);
            Cast<float, bfloat16_t, kBf2fZero>(ev, x, all16); Cast<float, bfloat16_t, kBf2fOne>(od, x, all16);
            Mul(ev, ev, b2, all32); Mul(od, od, b2, all32);
            Cast<bfloat16_t, float, kF2bfZero>(lo, ev, all16); Cast<bfloat16_t, float, kF2bfOne>(hi, od, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy(kbDst + dOff + 256U, lo, all16);

            DataCopy(x, kpSrc + sOff + 384U);
            Cast<float, bfloat16_t, kBf2fZero>(ev, x, all16); Cast<float, bfloat16_t, kBf2fOne>(od, x, all16);
            Mul(ev, ev, b3, all32); Mul(od, od, b3, all32);
            Cast<bfloat16_t, float, kF2bfZero>(lo, ev, all16); Cast<bfloat16_t, float, kF2bfOne>(hi, od, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy(kbDst + dOff + 384U, lo, all16);
        }
        __ubuf__ bfloat16_t* vDst = UbPtr<bfloat16_t>(vBetaUb);
        for (uint16_t r = 0U; r < 32U; ++r) {
            RegTensor<float> sc, ev, od;
            RegTensor<bfloat16_t> x, lo, hi;
            DataCopy<float, LoadDist::DIST_BRC_B32>(sc, bPtr + r);
            DataCopy(x, vPtr + r * kDim);
            Cast<float, bfloat16_t, kBf2fZero>(ev, x, all16); Cast<float, bfloat16_t, kBf2fOne>(od, x, all16);
            Mul(ev, ev, sc, all32); Mul(od, od, sc, all32);
            Cast<bfloat16_t, float, kF2bfZero>(lo, ev, all16); Cast<bfloat16_t, float, kF2bfOne>(hi, od, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(vDst + r * 16U, lo, 33U, all16);
        }
        RegTensor<uint16_t> signMask;
        Duplicate(signMask, static_cast<uint16_t>(0x8000U));
        __ubuf__ uint16_t* kqSrc = UbPtr<uint16_t>(lane == 0U ? kResUb : qPlusUb);
        __ubuf__ uint16_t* kqDst = UbPtr<uint16_t>(savedKqUb);
        for (uint16_t s = 0U; s < 8U; ++s) {
            const uint32_t sOff = s * 33U * 16U;
            const uint32_t dOff = s * 32U * 16U;
            RegTensor<uint16_t> v0, v1, v2, v3;
            DataCopy(v0, kqSrc + sOff); DataCopy(v1, kqSrc + sOff + 128U);
            DataCopy(v2, kqSrc + sOff + 256U); DataCopy(v3, kqSrc + sOff + 384U);
            DataCopy(kqDst + dOff, v0, all16); DataCopy(kqDst + dOff + 128U, v1, all16);
            DataCopy(kqDst + dOff + 256U, v2, all16); DataCopy(kqDst + dOff + 384U, v3, all16);
            Xor(v0, v0, signMask, all16); Xor(v1, v1, signMask, all16);
            Xor(v2, v2, signMask, all16); Xor(v3, v3, signMask, all16);
            DataCopy(kqSrc + sOff, v0, all16); DataCopy(kqSrc + sOff + 128U, v1, all16);
            DataCopy(kqSrc + sOff + 256U, v2, all16); DataCopy(kqSrc + sOff + 384U, v3, all16);
        }
    }

    // MTE3 Burst 2 -> P0Ready + Cold GM writes
    SetFlag<HardEvent::V_MTE3>(1);
    WaitFlag<HardEvent::V_MTE3>(1);
    if (lane == 0U) {
        if (mergePair) { CopyUbNz33ToL1(L1M::K0Neg(slot, b), kResUb, 32U); }
        CopyUbNz33ToL1(L1M::QPlus0(slot, b), qPlusUb, 32U);
        CopyUbNz33ToL1(L1M::QPlusB(slot, b, 0U), qPlusBUb, 16U);
        CopyUbCompactToL1(L1M::Rhs(slot, b, 0U), savedKbUb, kChunkRows * kDim);
        CopyUbNz33ToL1(L1M::Rhs(slot, b, 0U) + 8U * 1024U, vBetaUb, 32U);
        if (signalP0Ready) { SignalCubeMte3(PrepFlags::P0Ready(slot)); }
        if (!mergePair && validChunk) {
            CopyUbCompactToGm<false>(ToGmAddr(args->zoneHCubeBase + pLin * kHCubePairBytes + kHCubeOffKbar0),
                                     savedKqUb, kChunkRows * kDim);
        }
        if (validChunk) {
            GlobalTensor<bfloat16_t> q0Gm;
            q0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->zoneCFwdBase + pLin * kCFwdPairBytes + kCFwdOffQbar0));
            if constexpr (BypassColdZoneL2) { q0Gm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE); }
            DataCopyParams packNz{static_cast<uint16_t>(kDim / 16U), static_cast<uint16_t>(kChunkRows), 1U, 0U};
            DataCopy(q0Gm, UbT<bfloat16_t>(qPlusUb, 33U * kDim), packNz);
        }
    } else {
        CopyUbNz33ToL1(L1M::Q1Neg(slot, b), qPlusUb, 32U);
        CopyUbNz33ToL1(L1M::QPlusB(slot, b, 1U), qPlusBUb, 16U);
        if constexpr (!SingleQuantFuse) {
            // Write unscaled K_beta1 into disjoint Kb1Raw bank so Two-Pass G10 never races AIV P2 Rhs(1) overwrite!
            CopyUbCompactToL1(L1M::Kb1Raw(slot, b), savedKbUb, kChunkRows * kDim);
        } else {
            CopyUbCompactToL1(L1M::FuseKb1(slot, b), savedKbUb, kChunkRows * kDim);
        }
        CopyUbNz33ToL1(L1M::Rhs(slot, b, 1U) + 8U * 1024U, vBetaUb, 32U);
        if (signalP0Ready) { SignalCubeMte3(PrepFlags::P0Ready(slot)); }
        if (validChunk) {
            GlobalTensor<bfloat16_t> k1Gm;
            k1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->zoneHCubeBase + pLin * kHCubePairBytes + kHCubeOffKbar1));
            DataCopyParams packNz{static_cast<uint16_t>(kDim / 16U), static_cast<uint16_t>(kChunkRows), 1U, 0U};
            DataCopy(k1Gm, UbT<bfloat16_t>(kResUb, 33U * kDim), packNz);
        }
    }
    if constexpr (WriteTrainAux) {
        if (validRows > 0U) {
            const uint64_t qkRow = static_cast<uint64_t>(qkHead) * args->seqLen + rowBase;
            const uint64_t hRow  = static_cast<uint64_t>(head) * args->seqLen + rowBase;
            const bool fullQkAligned = (validRows == kChunkRows) && ((qkRow & 7ULL) == 0ULL);
            const bool fullHAligned  = (validRows == kChunkRows) && ((hRow & 7ULL) == 0ULL);
            const DataCopyExtParams f32Copy{1, static_cast<uint32_t>(validRows * sizeof(float)), 0, 0, 0};
            if (qkLeader && doNormQk) {
                if (args->trainQHat != 0ULL) {
                    GlobalTensor<bfloat16_t> g; g.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->trainQHat) + qkRow * kDim);
                    g.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE); DataCopy(g, UbT<bfloat16_t>(qUb, kChunkRows * kDim), validRows * kDim);
                }
                if (args->trainKHat != 0ULL) {
                    GlobalTensor<bfloat16_t> g; g.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->trainKHat) + qkRow * kDim);
                    g.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE); DataCopy(g, UbT<bfloat16_t>(kUb, kChunkRows * kDim), validRows * kDim);
                }
                if (args->trainQRstd != 0ULL) {
                    GlobalTensor<float> g; g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args->trainQRstd) + qkRow);
                    g.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
                    if (fullQkAligned) {
                        DataCopy(g, UbT<float>(PrepUbMap::InvQUb<WriteTrainAux>(inBank), kChunkRows), kChunkRows);
                    } else {
                        DataCopyPad(g, UbT<float>(PrepUbMap::InvQUb<WriteTrainAux>(inBank), kChunkRows), f32Copy);
                    }
                }
                if (args->trainKRstd != 0ULL) {
                    GlobalTensor<float> g; g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args->trainKRstd) + qkRow);
                    g.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
                    if (fullQkAligned) {
                        DataCopy(g, UbT<float>(PrepUbMap::InvKUb<WriteTrainAux>(inBank), kChunkRows), kChunkRows);
                    } else {
                        DataCopyPad(g, UbT<float>(PrepUbMap::InvKUb<WriteTrainAux>(inBank), kChunkRows), f32Copy);
                    }
                }
            }
            if (doSigBeta && args->trainBetaEff != 0ULL) {
                GlobalTensor<float> g; g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args->trainBetaEff) + hRow);
                g.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
                if (fullHAligned) {
                    DataCopy(g, UbT<float>(betaF32Ub, kChunkRows), kChunkRows);
                } else {
                    DataCopyPad(g, UbT<float>(betaF32Ub, kChunkRows), f32Copy);
                }
            }
        }
    }
}

template <uint32_t KeyId, bool SingleQuantFuse, bool BypassColdZoneL2, bool WriteTrainAux, bool DoNormQk>
__aicore__ inline __attribute__((always_inline)) void RunP0BuildAndExportChunkImpl(
    const __gm__ PrepTileArgs* args, uint64_t cachePairIdx,
    uint32_t coreId, uint32_t lane, uint32_t head, uint32_t qkHead, uint32_t rowBase, uint32_t validRows, uint32_t pair,
    uint32_t slot, uint32_t b, uint32_t inBank, bool mergePair, bool validChunk,
    uint32_t betaF32Ub, uint32_t diagSaveUb,
    bool waitSlotFreeMte3, bool signalP0Ready)
{
    using Traits = PrepKeyTraits<KeyId>;
    using L1M    = PrepL1Map<SingleQuantFuse>;
    constexpr bool doNormQk = DoNormQk;
    const bool doSigBeta = ResolveSigBetaV2<KeyId>(args->mathMode);
    const bool qkLeader  = (head % args->qkGroup) == 0U;
    const uint32_t inBase     = PrepUbMap::kInput + inBank * PrepUbMap::kInputSlotBytes;
    const uint32_t gBaseFree  = PrepUbMap::kG + inBank * PrepUbMap::kGSlotBytes; // 16 KiB dead after Hillis-Steele!
    const uint32_t qUb        = inBase + PrepUbMap::kInOffQ;
    const uint32_t kUb        = inBase + PrepUbMap::kInOffK;
    const uint32_t vUb        = inBase + PrepUbMap::kInOffV;
    const uint32_t gEvenUb    = PrepUbMap::kWorkHsTmp;
    const uint32_t gOddUb     = PrepUbMap::kWorkHsTmp + 8U * 1024U;
    const uint32_t dLocalUb   = PrepUbMap::SavedDLocal(slot, b);
    const uint32_t savedKqUb  = PrepUbMap::SavedKq(slot, b);
    const uint32_t savedKbUb  = PrepUbMap::SavedKb1(slot, b); // Used for K_beta compact NZ on BOTH lanes!

    const uint32_t kPlusUb    = PrepUbMap::kStage0;           // 8.5 KiB (NZ33)
    const uint32_t kMinusUb   = PrepUbMap::kStage1;           // 8.5 KiB (NZ33)
    const uint32_t kPlusBUb   = PrepUbMap::kStageHalf;        // 4.5 KiB (NZ17)
    const uint32_t kResUb     = PrepUbMap::kWorkA;            // 8.5 KiB (NZ33: -Kbar_0 on lane 0, Kbar_1 on lane 1)
    const uint32_t qPlusUb    = PrepUbMap::kWorkB;            // 8.5 KiB (NZ33: +Q_plus on lane 0, -Qbar_1 on lane 1)
    const uint32_t qPlusBUb   = gBaseFree;                    // 4.5 KiB (NZ17)
    const uint32_t vBetaUb    = gBaseFree + 4608U;            // 8.5 KiB (NZ33; 4608+8704 = 13312 <= 16384 B)

    __ubuf__ float* gE   = UbPtr<float>(gEvenUb);
    __ubuf__ float* gO   = UbPtr<float>(gOddUb);
    __ubuf__ bfloat16_t* kPtr = UbPtr<bfloat16_t>(kUb);
    __ubuf__ bfloat16_t* qPtr = UbPtr<bfloat16_t>(qUb);
    __ubuf__ bfloat16_t* vPtr = UbPtr<bfloat16_t>(vUb);
    __ubuf__ float* invQ = UbPtr<float>(PrepUbMap::InvQUb<WriteTrainAux>(inBank));
    __ubuf__ float* invK = UbPtr<float>(PrepUbMap::InvKUb<WriteTrainAux>(inBank));
    __ubuf__ float* bPtr = UbPtr<float>(betaF32Ub);

    // 256B-aligned temporary buffers in unused tail of gBaseFree (13312..13824 <= 16384 B) for kCaptureDiag!
    const uint32_t diagTmp0Ub = gBaseFree + 13312U;
    const uint32_t diagTmp1Ub = gBaseFree + 13568U;

    // SINGLE FUSED PASS: Exp(G) ONCE -> K_minus, Kbar (+ savedKq0 / -Kbar_0 via 1-cycle Xor), K_plus, K_plus_B, K_beta,
    //                                 -> Q_plus (+ savedKq1 / -Qbar_1 via 1-cycle Xor), Q_plus_B, exact diag!
    __VEC_SCOPE__ {
        MaskReg all16 = CreateMask<uint16_t, MaskPattern::ALL>();
        MaskReg all32 = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> gHalfE, gHalfO, gB1E, gB1O, gTotE, gTotO;
        RegTensor<float> dHalfE, dHalfO, dB1E, dB1O, dTotE, dTotO, zero;
        RegTensor<uint16_t> signMask;
        Duplicate(zero, 0.0f);
        Duplicate(signMask, static_cast<uint16_t>(0x8000U));

        DataCopy(gHalfE, gE + 15U * 64U);
        DataCopy(gHalfO, gO + 15U * 64U);
        DataCopy(gB1E,   gE + 31U * 64U);
        DataCopy(gB1O,   gO + 31U * 64U);
        // Stage 4 (stride=16): g_total = G_0[15] + G_1_local[15]
        Add(gTotE, gHalfE, gB1E, all32);
        Add(gTotO, gHalfO, gB1O, all32);
        Exp(dHalfE, gHalfE, all32);
        Exp(dHalfO, gHalfO, all32);
        Exp(dB1E,   gB1E,   all32);
        Exp(dB1O,   gB1O,   all32);
        Exp(dTotE,  gTotE,  all32);
        Exp(dTotO,  gTotO,  all32);
        // Store interleaved d_local [128] FP32
        DataCopy<float, StoreDist::DIST_INTLV_B32>(UbPtr<float>(dLocalUb), dTotE, dTotO, all32);

        UnalignReg storeDiag0, storeDiag1;
        __ubuf__ float* curDiag0 = UbPtr<float>(diagTmp0Ub);
        __ubuf__ float* curDiag1 = UbPtr<float>(diagTmp1Ub);
        const float qScaleRaw = args->queryScale;

        for (uint16_t i = 0U; i < 16U; ++i) {
            RegTensor<bfloat16_t> rk0, rk1, rq0, rq1, lo, hi, pack;
            RegTensor<float> k0e, k0o, k1e, k1o, q0e, q0o, q1e, q1o;
            RegTensor<float> g0e, g0o, g1e, g1o;
            RegTensor<float> ep0e, ep0o, en0e, en0o, ep1e, ep1o, en1e, en1o;
            RegTensor<float> t0, t1, t2, t3, sc0, sc1;

            // Load G_0[i], G_1_local[i] & compute Exp/FusedExpSub ONCE!
            DataCopy(g0e, gE + i * 64U);
            DataCopy(g0o, gO + i * 64U);
            DataCopy(g1e, gE + (i + 16U) * 64U);
            DataCopy(g1o, gO + (i + 16U) * 64U);
            Exp(ep0e, g0e, all32);
            Exp(ep0o, g0o, all32);
            FusedExpSub(en0e, zero, g0e, all32);
            FusedExpSub(en0o, zero, g0o, all32);
            Exp(ep1e, g1e, all32);
            Exp(ep1o, g1o, all32);
            FusedExpSub(en1e, zero, g1e, all32);
            FusedExpSub(en1o, zero, g1o, all32);

            // Load & normalize K[i], K[16+i]
            DataCopy(rk0, kPtr + i * kDim);
            DataCopy(rk1, kPtr + (i + 16U) * kDim);
            Cast<float, bfloat16_t, kBf2fZero>(k0e, rk0, all16);
            Cast<float, bfloat16_t, kBf2fOne>(k0o, rk0, all16);
            Cast<float, bfloat16_t, kBf2fZero>(k1e, rk1, all16);
            Cast<float, bfloat16_t, kBf2fOne>(k1o, rk1, all16);
            if constexpr (DoNormQk) {
                DataCopy<float, LoadDist::DIST_BRC_B32>(sc0, invK + i);
                DataCopy<float, LoadDist::DIST_BRC_B32>(sc1, invK + i + 16U);
                Mul(k0e, k0e, sc0, all32); Mul(k0o, k0o, sc0, all32);
                Mul(k1e, k1e, sc1, all32); Mul(k1o, k1o, sc1, all32);
                if constexpr (WriteTrainAux) {
                    // Unconditional UB store keeps for(i=0..15) 100% branch-free VLOOPV2_V310! (GM export gates on qkLeader.)
                    Cast<bfloat16_t, float, kF2bfZero>(lo, k0e, all16); Cast<bfloat16_t, float, kF2bfOne>(hi, k0o, all16);
                    Or(reinterpret_cast<RegTensor<uint16_t>&>(pack), reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
                    DataCopy(kPtr + i * kDim, pack, all16);
                    Cast<bfloat16_t, float, kF2bfZero>(lo, k1e, all16); Cast<bfloat16_t, float, kF2bfOne>(hi, k1o, all16);
                    Or(reinterpret_cast<RegTensor<uint16_t>&>(pack), reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
                    DataCopy(kPtr + (i + 16U) * kDim, pack, all16);
                }
            }

            // K_minus[i] = k[i] * exp(-G_0[i]), K_minus[16+i] = k[16+i] * exp(-G_1_local[i])
            Mul(t0, k0e, en0e, all32); Mul(t1, k0o, en0o, all32);
            Mul(t2, k1e, en1e, all32); Mul(t3, k1o, en1o, all32);
            Cast<bfloat16_t, float, kF2bfZero>(lo, t0, all16);
            Cast<bfloat16_t, float, kF2bfOne>(hi, t1, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(pack),
               reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(UbPtr<bfloat16_t>(kMinusUb) + i * 16U, pack, 33U, all16);
            Cast<bfloat16_t, float, kF2bfZero>(lo, t2, all16);
            Cast<bfloat16_t, float, kF2bfOne>(hi, t3, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(pack),
               reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(UbPtr<bfloat16_t>(kMinusUb) + (i + 16U) * 16U, pack, 33U, all16);

            // Kbar[i] = K_minus[i] * d_half * d_band1, Kbar[16+i] = K_minus[16+i] * d_band1 (positive -> kResUb; contiguous copy+Xor below!)
            Mul(t0, t0, dHalfE, all32); Mul(t1, t1, dHalfO, all32);
            Mul(t0, t0, dB1E,   all32); Mul(t1, t1, dB1O,   all32);
            Mul(t2, t2, dB1E,   all32); Mul(t3, t3, dB1O,   all32);
            Cast<bfloat16_t, float, kF2bfZero>(lo, t0, all16);
            Cast<bfloat16_t, float, kF2bfOne>(hi, t1, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(pack),
               reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(UbPtr<bfloat16_t>(kResUb) + i * 16U, pack, 33U, all16);
            Cast<bfloat16_t, float, kF2bfZero>(lo, t2, all16);
            Cast<bfloat16_t, float, kF2bfOne>(hi, t3, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(pack),
               reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(UbPtr<bfloat16_t>(kResUb) + (i + 16U) * 16U, pack, 33U, all16);

            // K_plus[i] = k[i] * exp(G_0[i]), K_plus_B[i] = k[16+i] * exp(G_1_local[i]), K_plus[16+i] = K_plus_B[i] * d_half
            // (K_beta computed contiguously from kPlusUb below with 0 VSSTB!)
            Mul(t0, k0e, ep0e, all32); Mul(t1, k0o, ep0o, all32);
            Cast<bfloat16_t, float, kF2bfZero>(lo, t0, all16);
            Cast<bfloat16_t, float, kF2bfOne>(hi, t1, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(pack),
               reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(UbPtr<bfloat16_t>(kPlusUb) + i * 16U, pack, 33U, all16);

            Mul(t0, k1e, ep1e, all32); Mul(t1, k1o, ep1o, all32);
            Mul(t2, t0, dHalfE, all32); Mul(t3, t1, dHalfO, all32);
            Cast<bfloat16_t, float, kF2bfZero>(lo, t0, all16);
            Cast<bfloat16_t, float, kF2bfOne>(hi, t1, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(pack),
               reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(UbPtr<bfloat16_t>(kPlusBUb) + i * 16U, pack, 17U, all16);

            Cast<bfloat16_t, float, kF2bfZero>(lo, t2, all16);
            Cast<bfloat16_t, float, kF2bfOne>(hi, t3, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(pack),
               reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(UbPtr<bfloat16_t>(kPlusUb) + (i + 16U) * 16U, pack, 33U, all16);

            // Load & normalize Q[i], Q[16+i] — REUSE ep0e/ep0o/ep1e/ep1o ALREADY IN REGISTERS (0 extra Exp!)
            DataCopy(rq0, qPtr + i * kDim);
            DataCopy(rq1, qPtr + (i + 16U) * kDim);
            Cast<float, bfloat16_t, kBf2fZero>(q0e, rq0, all16);
            Cast<float, bfloat16_t, kBf2fOne>(q0o, rq0, all16);
            Cast<float, bfloat16_t, kBf2fZero>(q1e, rq1, all16);
            Cast<float, bfloat16_t, kBf2fOne>(q1o, rq1, all16);
            if constexpr (DoNormQk) {
                DataCopy<float, LoadDist::DIST_BRC_B32>(sc0, invQ + i);
                DataCopy<float, LoadDist::DIST_BRC_B32>(sc1, invQ + i + 16U);
                Mul(q0e, q0e, sc0, all32); Mul(q0o, q0o, sc0, all32);
                Mul(q1e, q1e, sc1, all32); Mul(q1o, q1o, sc1, all32);
                if constexpr (WriteTrainAux) {
                    // Unconditional UB store keeps for(i=0..15) 100% branch-free VLOOPV2_V310! (GM export gates on qkLeader.)
                    Cast<bfloat16_t, float, kF2bfZero>(lo, q0e, all16); Cast<bfloat16_t, float, kF2bfOne>(hi, q0o, all16);
                    Or(reinterpret_cast<RegTensor<uint16_t>&>(pack), reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
                    DataCopy(qPtr + i * kDim, pack, all16);
                    Cast<bfloat16_t, float, kF2bfZero>(lo, q1e, all16); Cast<bfloat16_t, float, kF2bfOne>(hi, q1o, all16);
                    Or(reinterpret_cast<RegTensor<uint16_t>&>(pack), reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
                    DataCopy(qPtr + (i + 16U) * kDim, pack, all16);
                    // Immediately scale in-register (16 ns/Pair) -> downstream Q_plus/Qbar/Aqk/PairB10/Sum128/FwdTile 100% identical!
                    Muls(q0e, q0e, qScaleRaw, all32); Muls(q0o, q0o, qScaleRaw, all32);
                    Muls(q1e, q1e, qScaleRaw, all32); Muls(q1o, q1o, qScaleRaw, all32);
                }
            } else {
                Muls(q0e, q0e, qScaleRaw, all32); Muls(q0o, q0o, qScaleRaw, all32);
                Muls(q1e, q1e, qScaleRaw, all32); Muls(q1o, q1o, qScaleRaw, all32);
            }
            if constexpr (Traits::kCaptureDiag) {
                RegTensor<float> d0, d1;
                Mul(d0, q0e, k0e, all32); AscendC::Reg::MulAddDst(d0, q0o, k0o, all32); ReduceSum(d0, d0, all32);
                DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>(curDiag0, d0, storeDiag0, 1);
                Mul(d1, q1e, k1e, all32); AscendC::Reg::MulAddDst(d1, q1o, k1o, all32); ReduceSum(d1, d1, all32);
                DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>(curDiag1, d1, storeDiag1, 1);
            }

            // Q_plus[i] = q[i] * exp(G_0[i]), Q_plus_B[i] = q[16+i] * exp(G_1_local[i]), Q_plus[16+i] = Q_plus_B[i] * d_half
            // (100% branch-free -> hardware VLOOPV2_V310! Contiguous savedKq + lane-1 Xor below!)
            Mul(t0, q0e, ep0e, all32); Mul(t1, q0o, ep0o, all32);
            Mul(t2, q1e, ep1e, all32); Mul(t3, q1o, ep1o, all32);
            Mul(q1e, t2, dHalfE, all32); Mul(q1o, t3, dHalfO, all32);

            Cast<bfloat16_t, float, kF2bfZero>(lo, t0, all16);
            Cast<bfloat16_t, float, kF2bfOne>(hi, t1, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(pack),
               reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(UbPtr<bfloat16_t>(qPlusUb) + i * 16U, pack, 33U, all16);

            Cast<bfloat16_t, float, kF2bfZero>(lo, t2, all16);
            Cast<bfloat16_t, float, kF2bfOne>(hi, t3, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(pack),
               reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(UbPtr<bfloat16_t>(qPlusBUb) + i * 16U, pack, 17U, all16);

            Cast<bfloat16_t, float, kF2bfZero>(lo, q1e, all16);
            Cast<bfloat16_t, float, kF2bfOne>(hi, q1o, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(pack),
               reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(UbPtr<bfloat16_t>(qPlusUb) + (i + 16U) * 16U, pack, 33U, all16);
        }
        if constexpr (Traits::kCaptureDiag) {
            vstas(storeDiag0, curDiag0, 0, POST_UPDATE);
            vstas(storeDiag1, curDiag1, 0, POST_UPDATE);
        }
        (void)signMask;
    }

    // MTE3 Burst 1 (overlaps 100% with Pass B on PIPE_V!):
    // WaitCubeMte3(SlotFree) stalls ONLY PIPE_MTE3 — PIPE_V immediately runs Pass B in parallel with Cube WU!
    (void)pair;
    const uint64_t pLin = cachePairIdx;
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    if (waitSlotFreeMte3) {
        WaitCubeMte3(PrepFlags::SlotFree(slot));
    }
    CopyUbNz33ToL1(L1M::KPlus(slot, b, lane),  kPlusUb,  32U);
    CopyUbNz33ToL1(L1M::KPlusB(slot, b, lane), kPlusBUb, 16U);
    CopyUbNz33ToL1(L1M::KMinus(slot, b, lane), kMinusUb, 32U);
    if (mergePair) {
        GlobalTensor<float> dExchGm;
        dExchGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(DecayExchangeAddr(args->scratchBase, coreId, slot, b, lane)));
        DataCopy(dExchGm, UbT<float>(dLocalUb, kDim), kDim);
    } else if (lane == 0U && validChunk) {
        GlobalTensor<float> dOutGm;
        dOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args->zoneHAivDBase + pLin * kHAivDPairBytes));
        DataCopy(dOutGm, UbT<float>(dLocalUb, kDim), kDim);
    }

    PipeBarrier<PIPE_V>();

    // Pass B (100% contiguous VLOOPV2_V310, overlapped with MTE3 Burst 1!):
    //   1) K_beta = K_plus * beta -> savedKbUb (NZ32, via DIST_E2B_B32 — 8x faster than 32 VSSTB!)
    //   2) V_beta = V * beta -> vBetaUb (NZ33)
    //   3) Save positive Kbar_0 / Qbar_1 -> savedKqUb (NZ32) & negate kResUb (lane 0) / qPlusUb+qPlusBUb (lane 1) in-place!
    __VEC_SCOPE__ {
        MaskReg all16 = CreateMask<uint16_t, MaskPattern::ALL>();
        MaskReg all32 = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> b0, b1, b2, b3;
        DataCopy<float, LoadDist::DIST_E2B_B32>(b0, bPtr);
        DataCopy<float, LoadDist::DIST_E2B_B32>(b1, bPtr + 8U);
        DataCopy<float, LoadDist::DIST_E2B_B32>(b2, bPtr + 16U);
        DataCopy<float, LoadDist::DIST_E2B_B32>(b3, bPtr + 24U);
        __ubuf__ bfloat16_t* kpSrc = UbPtr<bfloat16_t>(kPlusUb);
        __ubuf__ bfloat16_t* kbDst = UbPtr<bfloat16_t>(savedKbUb);
        for (uint16_t s = 0U; s < 8U; ++s) {
            const uint32_t sOff = s * 33U * 16U;
            const uint32_t dOff = s * 32U * 16U;
            RegTensor<bfloat16_t> x, lo, hi;
            RegTensor<float> ev, od;

            DataCopy(x, kpSrc + sOff);
            Cast<float, bfloat16_t, kBf2fZero>(ev, x, all16); Cast<float, bfloat16_t, kBf2fOne>(od, x, all16);
            Mul(ev, ev, b0, all32); Mul(od, od, b0, all32);
            Cast<bfloat16_t, float, kF2bfZero>(lo, ev, all16); Cast<bfloat16_t, float, kF2bfOne>(hi, od, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy(kbDst + dOff, lo, all16);

            DataCopy(x, kpSrc + sOff + 128U);
            Cast<float, bfloat16_t, kBf2fZero>(ev, x, all16); Cast<float, bfloat16_t, kBf2fOne>(od, x, all16);
            Mul(ev, ev, b1, all32); Mul(od, od, b1, all32);
            Cast<bfloat16_t, float, kF2bfZero>(lo, ev, all16); Cast<bfloat16_t, float, kF2bfOne>(hi, od, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy(kbDst + dOff + 128U, lo, all16);

            DataCopy(x, kpSrc + sOff + 256U);
            Cast<float, bfloat16_t, kBf2fZero>(ev, x, all16); Cast<float, bfloat16_t, kBf2fOne>(od, x, all16);
            Mul(ev, ev, b2, all32); Mul(od, od, b2, all32);
            Cast<bfloat16_t, float, kF2bfZero>(lo, ev, all16); Cast<bfloat16_t, float, kF2bfOne>(hi, od, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy(kbDst + dOff + 256U, lo, all16);

            DataCopy(x, kpSrc + sOff + 384U);
            Cast<float, bfloat16_t, kBf2fZero>(ev, x, all16); Cast<float, bfloat16_t, kBf2fOne>(od, x, all16);
            Mul(ev, ev, b3, all32); Mul(od, od, b3, all32);
            Cast<bfloat16_t, float, kF2bfZero>(lo, ev, all16); Cast<bfloat16_t, float, kF2bfOne>(hi, od, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(lo), reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy(kbDst + dOff + 384U, lo, all16);
        }

        // V_beta = V * beta -> vBetaUb (NZ33, clean VLOOPV2!)
        __ubuf__ bfloat16_t* vDst = UbPtr<bfloat16_t>(vBetaUb);
        for (uint16_t r = 0U; r < 32U; ++r) {
            RegTensor<float> sc, ev, od;
            RegTensor<bfloat16_t> x, lo, hi;
            DataCopy<float, LoadDist::DIST_BRC_B32>(sc, bPtr + r);
            DataCopy(x, vPtr + r * kDim);
            Cast<float, bfloat16_t, kBf2fZero>(ev, x, all16);
            Cast<float, bfloat16_t, kBf2fOne>(od, x, all16);
            Mul(ev, ev, sc, all32);
            Mul(od, od, sc, all32);
            Cast<bfloat16_t, float, kF2bfZero>(lo, ev, all16);
            Cast<bfloat16_t, float, kF2bfOne>(hi, od, all16);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(lo),
               reinterpret_cast<RegTensor<uint16_t>&>(hi), all16);
            DataCopy<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(vDst + r * 16U, lo, 33U, all16);
        }

        // Contiguous Pack + 1-cycle Xor sign flip (0 VSSTB!):
        //   lane 0: kResUb -> savedKqUb (+Kbar_0) & in-place negate kResUb (-Kbar_0)
        //   lane 1: qPlusUb -> savedKqUb (+Qbar_1) & in-place negate qPlusUb (-Qbar_1) + qPlusBUb (-Q_plus_B)
        RegTensor<uint16_t> signMask;
        Duplicate(signMask, static_cast<uint16_t>(0x8000U));
        __ubuf__ uint16_t* kqSrc = UbPtr<uint16_t>(lane == 0U ? kResUb : qPlusUb);
        __ubuf__ uint16_t* kqDst = UbPtr<uint16_t>(savedKqUb);
        for (uint16_t s = 0U; s < 8U; ++s) {
            const uint32_t sOff = s * 33U * 16U;
            const uint32_t dOff = s * 32U * 16U;
            RegTensor<uint16_t> v0, v1, v2, v3;
            DataCopy(v0, kqSrc + sOff);
            DataCopy(v1, kqSrc + sOff + 128U);
            DataCopy(v2, kqSrc + sOff + 256U);
            DataCopy(v3, kqSrc + sOff + 384U);
            DataCopy(kqDst + dOff,        v0, all16);
            DataCopy(kqDst + dOff + 128U, v1, all16);
            DataCopy(kqDst + dOff + 256U, v2, all16);
            DataCopy(kqDst + dOff + 384U, v3, all16);
            Xor(v0, v0, signMask, all16);
            Xor(v1, v1, signMask, all16);
            Xor(v2, v2, signMask, all16);
            Xor(v3, v3, signMask, all16);
            DataCopy(kqSrc + sOff,        v0, all16);
            DataCopy(kqSrc + sOff + 128U, v1, all16);
            DataCopy(kqSrc + sOff + 256U, v2, all16);
            DataCopy(kqSrc + sOff + 384U, v3, all16);
        }
        if (lane == 1U) {
            __ubuf__ uint16_t* qbPtr = UbPtr<uint16_t>(qPlusBUb);
            for (uint16_t s = 0U; s < 8U; ++s) {
                const uint32_t sOff = s * 17U * 16U;
                RegTensor<uint16_t> v0, v1;
                DataCopy(v0, qbPtr + sOff);
                DataCopy(v1, qbPtr + sOff + 128U);
                Xor(v0, v0, signMask, all16);
                Xor(v1, v1, signMask, all16);
                DataCopy(qbPtr + sOff,        v0, all16);
                DataCopy(qbPtr + sOff + 128U, v1, all16);
            }
        }
    }
    if constexpr (Traits::kCaptureDiag) {
        PipeBarrier<PIPE_V>();
        DataCopy(UbT<float>(diagSaveUb, 16U), UbT<float>(diagTmp0Ub, 16U), 16U);
        DataCopy(UbT<float>(diagSaveUb + 64U, 16U), UbT<float>(diagTmp1Ub, 16U), 16U);
    }

    // MTE3 Burst 2: Remaining L1 factors -> SignalCubeMte3(P0Ready) IMMEDIATELY -> Cold GM writes AFTER!
    SetFlag<HardEvent::V_MTE3>(1);
    WaitFlag<HardEvent::V_MTE3>(1);
    if (lane == 0U) {
        if (mergePair) {
            CopyUbNz33ToL1(L1M::K0Neg(slot, b), kResUb, 32U);
        }
        CopyUbNz33ToL1(L1M::QPlus0(slot, b), qPlusUb, 32U);
        CopyUbNz33ToL1(L1M::QPlusB(slot, b, 0U), qPlusBUb, 16U);
        CopyUbCompactToL1(L1M::Rhs(slot, b, 0U), savedKbUb, kChunkRows * kDim);
        CopyUbNz33ToL1(L1M::Rhs(slot, b, 0U) + 8U * 1024U, vBetaUb, 32U);
        if (signalP0Ready) {
            SignalCubeMte3(PrepFlags::P0Ready(slot));
        }
        if (!mergePair && validChunk) {
            CopyUbCompactToGm<false>(ToGmAddr(args->zoneHCubeBase + pLin * kHCubePairBytes + kHCubeOffKbar0),
                                     savedKqUb, kChunkRows * kDim);
        }
        if (validChunk) {
            GlobalTensor<bfloat16_t> q0Gm;
            q0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->zoneCFwdBase + pLin * kCFwdPairBytes + kCFwdOffQbar0));
            if constexpr (BypassColdZoneL2) {
                q0Gm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            }
            DataCopyParams packNz{static_cast<uint16_t>(kDim / 16U), static_cast<uint16_t>(kChunkRows), 1U, 0U};
            DataCopy(q0Gm, UbT<bfloat16_t>(qPlusUb, 33U * kDim), packNz);
        }
    } else {
        CopyUbNz33ToL1(L1M::Q1Neg(slot, b), qPlusUb, 32U);
        CopyUbNz33ToL1(L1M::QPlusB(slot, b, 1U), qPlusBUb, 16U);
        if constexpr (!SingleQuantFuse) {
            // Write unscaled K_beta1 into disjoint Kb1Raw bank so Two-Pass G10 never races AIV P2 Rhs(1) overwrite!
            CopyUbCompactToL1(L1M::Kb1Raw(slot, b), savedKbUb, kChunkRows * kDim);
        } else {
            CopyUbCompactToL1(L1M::FuseKb1(slot, b), savedKbUb, kChunkRows * kDim);
        }
        CopyUbNz33ToL1(L1M::Rhs(slot, b, 1U) + 8U * 1024U, vBetaUb, 32U);
        if (signalP0Ready) {
            SignalCubeMte3(PrepFlags::P0Ready(slot));
        }
        if (validChunk) {
            GlobalTensor<bfloat16_t> k1Gm;
            k1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->zoneHCubeBase + pLin * kHCubePairBytes + kHCubeOffKbar1));
            DataCopyParams packNz{static_cast<uint16_t>(kDim / 16U), static_cast<uint16_t>(kChunkRows), 1U, 0U};
            DataCopy(k1Gm, UbT<bfloat16_t>(kResUb, 33U * kDim), packNz);
        }
    }
    if constexpr (WriteTrainAux) {
        if (validRows > 0U) {
            const uint64_t qkRow = static_cast<uint64_t>(qkHead) * args->seqLen + rowBase;
            const uint64_t hRow  = static_cast<uint64_t>(head) * args->seqLen + rowBase;
            const bool fullQkAligned = (validRows == kChunkRows) && ((qkRow & 7ULL) == 0ULL);
            const bool fullHAligned  = (validRows == kChunkRows) && ((hRow & 7ULL) == 0ULL);
            const DataCopyExtParams f32Copy{1, static_cast<uint32_t>(validRows * sizeof(float)), 0, 0, 0};
            if (qkLeader && doNormQk) {
                if (args->trainQHat != 0ULL) {
                    GlobalTensor<bfloat16_t> g; g.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->trainQHat) + qkRow * kDim);
                    g.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE); DataCopy(g, UbT<bfloat16_t>(qUb, kChunkRows * kDim), validRows * kDim);
                }
                if (args->trainKHat != 0ULL) {
                    GlobalTensor<bfloat16_t> g; g.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->trainKHat) + qkRow * kDim);
                    g.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE); DataCopy(g, UbT<bfloat16_t>(kUb, kChunkRows * kDim), validRows * kDim);
                }
                if (args->trainQRstd != 0ULL) {
                    GlobalTensor<float> g; g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args->trainQRstd) + qkRow);
                    g.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
                    if (fullQkAligned) {
                        DataCopy(g, UbT<float>(PrepUbMap::InvQUb<WriteTrainAux>(inBank), kChunkRows), kChunkRows);
                    } else {
                        DataCopyPad(g, UbT<float>(PrepUbMap::InvQUb<WriteTrainAux>(inBank), kChunkRows), f32Copy);
                    }
                }
                if (args->trainKRstd != 0ULL) {
                    GlobalTensor<float> g; g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args->trainKRstd) + qkRow);
                    g.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
                    if (fullQkAligned) {
                        DataCopy(g, UbT<float>(PrepUbMap::InvKUb<WriteTrainAux>(inBank), kChunkRows), kChunkRows);
                    } else {
                        DataCopyPad(g, UbT<float>(PrepUbMap::InvKUb<WriteTrainAux>(inBank), kChunkRows), f32Copy);
                    }
                }
            }
            if (doSigBeta && args->trainBetaEff != 0ULL) {
                GlobalTensor<float> g; g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args->trainBetaEff) + hRow);
                g.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
                if (fullHAligned) {
                    DataCopy(g, UbT<float>(betaF32Ub, kChunkRows), kChunkRows);
                } else {
                    DataCopyPad(g, UbT<float>(betaF32Ub, kChunkRows), f32Copy);
                }
            }
        }
    }
}

template <uint32_t KeyId, bool SingleQuantFuse, bool BypassColdZoneL2, bool WriteTrainAux = false>
__aicore__ inline __attribute__((always_inline)) void RunP0BuildAndExportChunk(
    const __gm__ PrepTileArgs* args, uint64_t cachePairIdx,
    uint32_t coreId, uint32_t lane, uint32_t head, uint32_t qkHead, uint32_t rowBase, uint32_t validRows, uint32_t pair,
    uint32_t slot, uint32_t b, uint32_t inBank, bool mergePair, bool validChunk,
    uint32_t betaF32Ub, uint32_t diagSaveUb,
    bool waitSlotFreeMte3, bool signalP0Ready)
{
    using Traits = PrepKeyTraits<KeyId>;
    if constexpr (!Traits::kFlex) {
        RunP0BuildAndExportChunkImpl<KeyId, SingleQuantFuse, BypassColdZoneL2, WriteTrainAux, Traits::kNormalizeQK>(
            args, cachePairIdx, coreId, lane, head, qkHead, rowBase, validRows, pair,
            slot, b, inBank, mergePair, validChunk, betaF32Ub, diagSaveUb, waitSlotFreeMte3, signalP0Ready);
    } else if (ResolveNormQkV2<KeyId>(args->mathMode)) {
        RunP0BuildAndExportChunkImpl<KeyId, SingleQuantFuse, BypassColdZoneL2, WriteTrainAux, true>(
            args, cachePairIdx, coreId, lane, head, qkHead, rowBase, validRows, pair,
            slot, b, inBank, mergePair, validChunk, betaF32Ub, diagSaveUb, waitSlotFreeMte3, signalP0Ready);
    } else {
        RunP0BuildAndExportChunkImpl<KeyId, SingleQuantFuse, BypassColdZoneL2, WriteTrainAux, false>(
            args, cachePairIdx, coreId, lane, head, qkHead, rowBase, validRows, pair,
            slot, b, inBank, mergePair, validChunk, betaF32Ub, diagSaveUb, waitSlotFreeMte3, signalP0Ready);
    }
}

// ============================================================================
// P2: 100%-SIMD (64 FP32 = 256B) Batch=2 Pairs Triangular Inverse!
//   Step 1: Simultaneous inversion of 4 diagonal 16x16 blocks:
//           {L00^(0), L11^(0), L00^(1), L11^(1)} via DIST_E2B_B32 (120 full-width MulAdd = 60/Chunk)
//   Step 2: Pure FP32 T_10 = T_11 @ L_10 @ T_00 via 8x8 DIST_E2B_B32 + DIST_BLK
//           (48 + 48 = 96 full-width MulAdd / Chunk)
//   Zero MaskPattern::Q, zero scalar loops, zero register spills!
// ============================================================================

// Pure-register 3-cycle 8x16 -> 16x8 transpose macro (expanded directly inside __VEC_SCOPE__, 0 UB round-trip!)
#define KCP_V2_TRANSPOSE_8X16(colLo, colHi, r03, r47)     \
    do {                                                  \
        RegTensor<float> _u0, _u1, _w0, _w1;              \
        Interleave(_u0, _u1, (r03), (r47));               \
        Interleave(_w0, _w1, _u0, _u1);                   \
        Interleave((colLo), (colHi), _w0, _w1);           \
    } while (0)

// Compile-time pivot macro for Step 1 inside __VEC_SCOPE__:
// keeps all 16 row registers v0..v15 strictly in hardware vector registers (0 spills, 0 calls!).
#define KCP_V2_STEP1_UPD(vr, vk, R, K, bcastPtr, maskAll)                                        \
    do {                                                                                         \
        if constexpr ((R) > (K)) {                                                               \
            RegTensor<float> _s;                                                                 \
            DataCopy<float, LoadDist::DIST_E2B_B32>(_s, (bcastPtr) + ((R) * 16U + (K)) * 8U);    \
            AscendC::Reg::MulAddDst((vr), (vk), _s, (maskAll));                                  \
        }                                                                                        \
    } while (0)

#define KCP_V2_STEP1_PIVOT(K, vk, bcastPtr, tDiagPtr, maskAll)                                   \
    do {                                                                                         \
        DataCopy((tDiagPtr) + (K) * 64U, (vk), (maskAll));                                       \
        KCP_V2_STEP1_UPD(v1,  vk, 1U,  K, bcastPtr, maskAll);                                    \
        KCP_V2_STEP1_UPD(v2,  vk, 2U,  K, bcastPtr, maskAll);                                    \
        KCP_V2_STEP1_UPD(v3,  vk, 3U,  K, bcastPtr, maskAll);                                    \
        KCP_V2_STEP1_UPD(v4,  vk, 4U,  K, bcastPtr, maskAll);                                    \
        KCP_V2_STEP1_UPD(v5,  vk, 5U,  K, bcastPtr, maskAll);                                    \
        KCP_V2_STEP1_UPD(v6,  vk, 6U,  K, bcastPtr, maskAll);                                    \
        KCP_V2_STEP1_UPD(v7,  vk, 7U,  K, bcastPtr, maskAll);                                    \
        KCP_V2_STEP1_UPD(v8,  vk, 8U,  K, bcastPtr, maskAll);                                    \
        KCP_V2_STEP1_UPD(v9,  vk, 9U,  K, bcastPtr, maskAll);                                    \
        KCP_V2_STEP1_UPD(v10, vk, 10U, K, bcastPtr, maskAll);                                    \
        KCP_V2_STEP1_UPD(v11, vk, 11U, K, bcastPtr, maskAll);                                    \
        KCP_V2_STEP1_UPD(v12, vk, 12U, K, bcastPtr, maskAll);                                    \
        KCP_V2_STEP1_UPD(v13, vk, 13U, K, bcastPtr, maskAll);                                    \
        KCP_V2_STEP1_UPD(v14, vk, 14U, K, bcastPtr, maskAll);                                    \
        KCP_V2_STEP1_UPD(v15, vk, 15U, K, bcastPtr, maskAll);                                    \
    } while (0)

template <bool CubeSchurT10>
__aicore__ inline __attribute__((always_inline)) void RunP2BatchInverse(
    uint32_t slot, uint32_t batchCount, uint32_t betaF32BaseUb)
{
    // 1. Scale & mask A_kk -> L00, L10, L11 in kWorkHsTmp (6 KiB):
    //    kWorkHsTmp + 0K: L00^(0) [1K]
    //    kWorkHsTmp + 1K: L11^(0) [1K]
    //    kWorkHsTmp + 2K: L00^(1) [1K]
    //    kWorkHsTmp + 3K: L11^(1) [1K]
    //    kWorkHsTmp + 4K: L10^(0) [1K]
    //    kWorkHsTmp + 5K: L10^(1) [1K]
    __ubuf__ float* l00_0 = UbPtr<float>(PrepUbMap::kWorkHsTmp + 0U * 1024U);
    __ubuf__ float* l11_0 = UbPtr<float>(PrepUbMap::kWorkHsTmp + 1U * 1024U);
    __ubuf__ float* l00_1 = UbPtr<float>(PrepUbMap::kWorkHsTmp + 2U * 1024U);
    __ubuf__ float* l11_1 = UbPtr<float>(PrepUbMap::kWorkHsTmp + 3U * 1024U);
    __ubuf__ float* l10_0 = UbPtr<float>(PrepUbMap::kWorkHsTmp + 4U * 1024U);
    __ubuf__ float* l10_1 = UbPtr<float>(PrepUbMap::kWorkHsTmp + 5U * 1024U);
    __ubuf__ float* trilMask = UbPtr<float>(PrepUbMap::kP2StrictTril);

    __VEC_SCOPE__ {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        for (uint16_t b = 0U; b < static_cast<uint16_t>(batchCount); ++b) {
            __ubuf__ float* akk = UbPtr<float>(PrepUbMap::kAkkRecv + slot * PrepUbMap::kAkkSlotBytes + b * 4U * 1024U);
            __ubuf__ float* bPtr = UbPtr<float>(betaF32BaseUb + b * 128U);
            __ubuf__ float* d00 = (b == 0U) ? l00_0 : l00_1;
            __ubuf__ float* d11 = (b == 0U) ? l11_0 : l11_1;
            __ubuf__ float* d10 = (b == 0U) ? l10_0 : l10_1;

            // Band 0 (rows 0..15): L00 = -beta * A_kk(0,0) * strict_tril
            for (uint16_t j = 0U; j < 2U; ++j) {
                RegTensor<float> bv, bLo, bHi, a0, a1, m0, m1;
                DataCopy<float, LoadDist::DIST_E2B_B32>(bv, bPtr + j * 8U);
                Muls(bv, bv, -1.0f, all);
                Interleave(bLo, bHi, bv, bv);
                DataCopy(a0, akk + j * 128U);
                DataCopy(a1, akk + j * 128U + 64U);
                DataCopy(m0, trilMask + j * 128U);
                DataCopy(m1, trilMask + j * 128U + 64U);
                Mul(a0, a0, bLo, all); Mul(a0, a0, m0, all);
                Mul(a1, a1, bHi, all); Mul(a1, a1, m1, all);
                DataCopy(d00 + j * 128U, a0, all);
                DataCopy(d00 + j * 128U + 64U, a1, all);
            }
            // Band 1 (rows 16..31): L10 = -beta * A_kk(1,0), L11 = -beta * A_kk(1,1) * strict_tril
            for (uint16_t j = 0U; j < 2U; ++j) {
                RegTensor<float> bv, bLo, bHi, a0, a1, c0, c1, m0, m1;
                DataCopy<float, LoadDist::DIST_E2B_B32>(bv, bPtr + 16U + j * 8U);
                Muls(bv, bv, -1.0f, all);
                Interleave(bLo, bHi, bv, bv);
                // A_kk(1,0) at akk + 256, A_kk(1,1) at akk + 768
                DataCopy(c0, akk + 256U + j * 128U);
                DataCopy(c1, akk + 256U + j * 128U + 64U);
                DataCopy(a0, akk + 768U + j * 128U);
                DataCopy(a1, akk + 768U + j * 128U + 64U);
                DataCopy(m0, trilMask + j * 128U);
                DataCopy(m1, trilMask + j * 128U + 64U);
                Mul(c0, c0, bLo, all);
                Mul(c1, c1, bHi, all);
                Mul(a0, a0, bLo, all); Mul(a0, a0, m0, all);
                Mul(a1, a1, bHi, all); Mul(a1, a1, m1, all);
                DataCopy(d10 + j * 128U, c0, all);
                DataCopy(d10 + j * 128U + 64U, c1, all);
                DataCopy(d11 + j * 128U, a0, all);
                DataCopy(d11 + j * 128U + 64U, a1, all);
            }
        }
        // If batchCount == 1, mirror chunk 0 into chunk 1 slots (keeps Step 1 100% branch-free)
        if (batchCount == 1U) {
            for (uint16_t k = 0U; k < 4U; ++k) {
                RegTensor<float> t;
                DataCopy(t, l00_0 + k * 64U);
                DataCopy(l00_1 + k * 64U, t, all);
                DataCopy(t, l11_0 + k * 64U);
                DataCopy(l11_1 + k * 64U, t, all);
            }
        }
    }
    PipeBarrier<PIPE_V>();

    // 2. Pack bcastL [256 x 8] FP32 in pure 100%-SIMD (0 scalar ops!):
    //    bcastL[(r*16 + k)*8 + 0..7] = [L00^(0), L00^(0), L11^(0), L11^(0), L00^(1), L00^(1), L11^(1), L11^(1)]
    __ubuf__ float* bcastL = UbPtr<float>(PrepUbMap::kP2BcastL);
    __VEC_SCOPE__ {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        for (uint16_t blk = 0U; blk < 4U; ++blk) {
            RegTensor<float> vA, vB, vC, vD;
            RegTensor<float> ac0, ac1, bd0, bd1, abcd0, abcd1, o0, o1;
            DataCopy(vA, l00_0 + blk * 64U);
            DataCopy(vB, l11_0 + blk * 64U);
            DataCopy(vC, l00_1 + blk * 64U);
            DataCopy(vD, l11_1 + blk * 64U);
            Interleave(ac0, ac1, vA, vC);
            Interleave(bd0, bd1, vB, vD);
            // First 32 elements -> 256 floats (4 stores)
            Interleave(abcd0, abcd1, ac0, bd0);
            Interleave(o0, o1, abcd0, abcd0);
            DataCopy(bcastL + (blk * 64U + 0U)  * 8U, o0, all);
            DataCopy(bcastL + (blk * 64U + 8U)  * 8U, o1, all);
            Interleave(o0, o1, abcd1, abcd1);
            DataCopy(bcastL + (blk * 64U + 16U) * 8U, o0, all);
            DataCopy(bcastL + (blk * 64U + 24U) * 8U, o1, all);
            // Second 32 elements -> 256 floats (4 stores)
            Interleave(abcd0, abcd1, ac1, bd1);
            Interleave(o0, o1, abcd0, abcd0);
            DataCopy(bcastL + (blk * 64U + 32U) * 8U, o0, all);
            DataCopy(bcastL + (blk * 64U + 40U) * 8U, o1, all);
            Interleave(o0, o1, abcd1, abcd1);
            DataCopy(bcastL + (blk * 64U + 48U) * 8U, o0, all);
            DataCopy(bcastL + (blk * 64U + 56U) * 8U, o1, all);
        }
    }
    PipeBarrier<PIPE_V>();

    // 3. Step 1: Simultaneous 100%-SIMD Forward Substitution across all 4 diagonal 16x16 blocks!
    //    Exact 120 full-width 64-FP32 MulAddDst = 60 full-width MulAdd / Chunk!
    __ubuf__ float* eye4  = UbPtr<float>(PrepUbMap::kP2Eye4);
    __ubuf__ float* tDiag = UbPtr<float>(PrepUbMap::kP2TDiag);
    __VEC_SCOPE__ {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> v0, v1, v2, v3, v4, v5, v6, v7;
        RegTensor<float> v8, v9, v10, v11, v12, v13, v14, v15;
        DataCopy(v0,  eye4 + 0U  * 64U); DataCopy(v1,  eye4 + 1U  * 64U);
        DataCopy(v2,  eye4 + 2U  * 64U); DataCopy(v3,  eye4 + 3U  * 64U);
        DataCopy(v4,  eye4 + 4U  * 64U); DataCopy(v5,  eye4 + 5U  * 64U);
        DataCopy(v6,  eye4 + 6U  * 64U); DataCopy(v7,  eye4 + 7U  * 64U);
        DataCopy(v8,  eye4 + 8U  * 64U); DataCopy(v9,  eye4 + 9U  * 64U);
        DataCopy(v10, eye4 + 10U * 64U); DataCopy(v11, eye4 + 11U * 64U);
        DataCopy(v12, eye4 + 12U * 64U); DataCopy(v13, eye4 + 13U * 64U);
        DataCopy(v14, eye4 + 14U * 64U); DataCopy(v15, eye4 + 15U * 64U);

        KCP_V2_STEP1_PIVOT(0U,  v0,  bcastL, tDiag, all);
        KCP_V2_STEP1_PIVOT(1U,  v1,  bcastL, tDiag, all);
        KCP_V2_STEP1_PIVOT(2U,  v2,  bcastL, tDiag, all);
        KCP_V2_STEP1_PIVOT(3U,  v3,  bcastL, tDiag, all);
        KCP_V2_STEP1_PIVOT(4U,  v4,  bcastL, tDiag, all);
        KCP_V2_STEP1_PIVOT(5U,  v5,  bcastL, tDiag, all);
        KCP_V2_STEP1_PIVOT(6U,  v6,  bcastL, tDiag, all);
        KCP_V2_STEP1_PIVOT(7U,  v7,  bcastL, tDiag, all);
        KCP_V2_STEP1_PIVOT(8U,  v8,  bcastL, tDiag, all);
        KCP_V2_STEP1_PIVOT(9U,  v9,  bcastL, tDiag, all);
        KCP_V2_STEP1_PIVOT(10U, v10, bcastL, tDiag, all);
        KCP_V2_STEP1_PIVOT(11U, v11, bcastL, tDiag, all);
        KCP_V2_STEP1_PIVOT(12U, v12, bcastL, tDiag, all);
        KCP_V2_STEP1_PIVOT(13U, v13, bcastL, tDiag, all);
        KCP_V2_STEP1_PIVOT(14U, v14, bcastL, tDiag, all);
        DataCopy(tDiag + 15U * 64U, v15, all);
    }
    PipeBarrier<PIPE_V>();

    // 4. Step 2: Pure FP32 T_10 = T_11 @ L_10 @ T_00 via 8x8 DIST_E2B_B32 + DIST_BLK (96 full-width MulAdd / Chunk)
    //    and pack final [32, 32] BF16 NZ T -> PrepUbMap::kP2TNzOut + b * 2 KiB!
    __ubuf__ float* l10T   = UbPtr<float>(PrepUbMap::kP2L10T);   // [2 row-bands][16 cols][8 floats] = 1 KiB
    __ubuf__ float* t11T   = UbPtr<float>(PrepUbMap::kP2T11T);   // [2 row-bands][16 cols][8 floats] = 1 KiB
    __ubuf__ float* zTiles = UbPtr<float>(PrepUbMap::kP2ZTiles); // 4 x 8x8 tiles = 1 KiB
    __ubuf__ float* t10Row = UbPtr<float>(PrepUbMap::kP2T10Row); // [16, 16] FP32 row-major = 1 KiB

    for (uint32_t b = 0U; b < batchCount; ++b) {
        __ubuf__ float* l10Src = (b == 0U) ? l10_0 : l10_1;
        __ubuf__ bfloat16_t* tNzDst = UbPtr<bfloat16_t>(PrepUbMap::kP2TNzOut + b * 2U * 1024U);
        const uint32_t qOff00 = b * 32U;        // col offset of T00^(b) inside tDiag[r, 0..63]
        const uint32_t qOff11 = b * 32U + 16U;  // col offset of T11^(b) inside tDiag[r, 0..63]

        // 4a. Transpose L10 (16x16 -> l10T) and extract+transpose T11 (from tDiag -> t11T) + pack T00 & T11 BF16!
        //     l10T[0..127] = rows 0..7 cols 0..15 transposed (col k is at l10T + k*8)
        //     l10T[128..255] = rows 8..15 cols 0..15 transposed (col k is at l10T + 128 + k*8)
        //     Wait: also gather T00^(b) [16, 16] contiguous into l00_0 (reusing kWorkHsTmp[0..1K]) for T00 BF16 & DIST_BLK!
        __ubuf__ float* t00Contig = l00_0;
        __ubuf__ float* t11Contig = l11_0;
        // Gather T00 & T11 from tDiag [16, 64] using DATA_BLOCK_COPY? Even faster: 4-row loads of tDiag + DataCopy!
        // Remember tDiag[r] has 64 floats = 8 blocks of 8 floats:
        //   b=0: T00 at +0 (16 floats), T11 at +16 (16 floats)
        //   b=1: T00 at +32 (16 floats), T11 at +48 (16 floats)
        // Use AscendC DataCopy (UB->UB) with blockCount=16, blockLen=2 (64B=16 floats), srcStride=6, dstStride=0!
        DataCopyParams gatherDiag{16U, 2U, 6U, 0U};
        DataCopy(UbT<float>(PrepUbMap::kWorkHsTmp, 256U),
                 UbT<float>(PrepUbMap::kP2TDiag + qOff00 * 4U, 16U * 64U), gatherDiag);
        DataCopy(UbT<float>(PrepUbMap::kWorkHsTmp + 1024U, 256U),
                 UbT<float>(PrepUbMap::kP2TDiag + qOff11 * 4U, 16U * 64U), gatherDiag);
        PipeBarrier<PIPE_V>();

        if constexpr (CubeSchurT10) {
            // V2.2-B2 Cube Schur Offload: pack [T_00, L_10; 0, T_11] BF16 NZ into tNzDst
            __VEC_SCOPE__ {
                MaskReg all = CreateMask<float, MaskPattern::ALL>();
                MaskReg bf16All = CreateMask<bfloat16_t, MaskPattern::ALL>();
                RegTensor<uint16_t> zeroBf;
                Duplicate(zeroBf, static_cast<uint16_t>(0));
                DataCopy(reinterpret_cast<__ubuf__ uint16_t*>(tNzDst) + 512U, zeroBf, bf16All);
                DataCopy(reinterpret_cast<__ubuf__ uint16_t*>(tNzDst) + 640U, zeroBf, bf16All);
                for (uint16_t k = 0U; k < 4U; ++k) {
                    RegTensor<float> f0, f1, f2;
                    RegTensor<bfloat16_t> b0, b1, b2;
                    DataCopy(f0, t00Contig + k * 64U);
                    DataCopy(f1, l10Src    + k * 64U);
                    DataCopy(f2, t11Contig + k * 64U);
                    Cast<bfloat16_t, float, kF2bfZero>(b0, f0, all);
                    Cast<bfloat16_t, float, kF2bfZero>(b1, f1, all);
                    Cast<bfloat16_t, float, kF2bfZero>(b2, f2, all);
                    DataCopy<uint32_t, StoreDist::DIST_PACK_B32>(
                        reinterpret_cast<__ubuf__ uint32_t*>(tNzDst + k * 64U),
                        reinterpret_cast<RegTensor<uint32_t>&>(b0), all);
                    DataCopy<uint32_t, StoreDist::DIST_PACK_B32>(
                        reinterpret_cast<__ubuf__ uint32_t*>(tNzDst + 256U + k * 64U),
                        reinterpret_cast<RegTensor<uint32_t>&>(b1), all);
                    DataCopy<uint32_t, StoreDist::DIST_PACK_B32>(
                        reinterpret_cast<__ubuf__ uint32_t*>(tNzDst + 768U + k * 64U),
                        reinterpret_cast<RegTensor<uint32_t>&>(b2), all);
                }
            }
        } else {
        __VEC_SCOPE__ {
            MaskReg all = CreateMask<float, MaskPattern::ALL>();
            MaskReg bf16All = CreateMask<bfloat16_t, MaskPattern::ALL>();

            // Transpose L10 (2 halves of 8x16 -> 3 Interleaves each!)
            {
                RegTensor<float> r03, r47, cLo, cHi;
                DataCopy(r03, l10Src + 0U);
                DataCopy(r47, l10Src + 64U);
                KCP_V2_TRANSPOSE_8X16(cLo, cHi, r03, r47);
                DataCopy(l10T + 0U, cLo, all);
                DataCopy(l10T + 64U, cHi, all);

                DataCopy(r03, l10Src + 128U);
                DataCopy(r47, l10Src + 192U);
                KCP_V2_TRANSPOSE_8X16(cLo, cHi, r03, r47);
                DataCopy(l10T + 128U, cLo, all);
                DataCopy(l10T + 192U, cHi, all);
            }
            // Transpose T11 (2 halves of 8x16 -> 3 Interleaves each!)
            {
                RegTensor<float> r03, r47, cLo, cHi;
                DataCopy(r03, t11Contig + 0U);
                DataCopy(r47, t11Contig + 64U);
                KCP_V2_TRANSPOSE_8X16(cLo, cHi, r03, r47);
                DataCopy(t11T + 0U, cLo, all);
                DataCopy(t11T + 64U, cHi, all);

                DataCopy(r03, t11Contig + 128U);
                DataCopy(r47, t11Contig + 192U);
                KCP_V2_TRANSPOSE_8X16(cLo, cHi, r03, r47);
                DataCopy(t11T + 128U, cLo, all);
                DataCopy(t11T + 192U, cHi, all);
            }
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

            // 4b. Z = L_10 @ T_00 (4 x 8x8 tiles: exact 32 + 16 = 48 full-width MulAdd!)
            {
                RegTensor<float> z00, z01, z10, z11;
                Duplicate(z00, 0.0f); Duplicate(z01, 0.0f);
                Duplicate(z10, 0.0f); Duplicate(z11, 0.0f);
                // k = 0..7: only jb=0 (cols 0..7 of T00) is nonzero (T00 is lower triangular!)
                for (uint16_t k = 0U; k < 8U; ++k) {
                    RegTensor<float> a0, a1, b0;
                    DataCopy<float, LoadDist::DIST_E2B_B32>(a0, l10T + k * 8U);
                    DataCopy<float, LoadDist::DIST_E2B_B32>(a1, l10T + 128U + k * 8U);
                    DataCopy<float, LoadDist::DIST_BLK>(b0, t00Contig + k * 16U);
                    AscendC::Reg::MulAddDst(z00, a0, b0, all);
                    AscendC::Reg::MulAddDst(z10, a1, b0, all);
                }
                // k = 8..15: both jb=0 and jb=1 are nonzero!
                for (uint16_t k = 8U; k < 16U; ++k) {
                    RegTensor<float> a0, a1, b0, b1;
                    DataCopy<float, LoadDist::DIST_E2B_B32>(a0, l10T + k * 8U);
                    DataCopy<float, LoadDist::DIST_E2B_B32>(a1, l10T + 128U + k * 8U);
                    DataCopy<float, LoadDist::DIST_BLK>(b0, t00Contig + k * 16U);
                    DataCopy<float, LoadDist::DIST_BLK>(b1, t00Contig + k * 16U + 8U);
                    AscendC::Reg::MulAddDst(z00, a0, b0, all);
                    AscendC::Reg::MulAddDst(z01, a0, b1, all);
                    AscendC::Reg::MulAddDst(z10, a1, b0, all);
                    AscendC::Reg::MulAddDst(z11, a1, b1, all);
                }
                DataCopy(zTiles + 0U,   z00, all);
                DataCopy(zTiles + 64U,  z01, all);
                DataCopy(zTiles + 128U, z10, all);
                DataCopy(zTiles + 192U, z11, all);
            }
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

            // 4c. T_10 = T_11 @ Z (4 x 8x8 tiles: exact 16 + 32 = 48 full-width MulAdd!)
            {
                RegTensor<float> c00, c01, c10, c11;
                Duplicate(c00, 0.0f); Duplicate(c01, 0.0f);
                Duplicate(c10, 0.0f); Duplicate(c11, 0.0f);
                // k = 0..7: both ib=0 and ib=1 of T11 are nonzero (Z row k lives in zTiles[0/64] + k*8)
                for (uint16_t k = 0U; k < 8U; ++k) {
                    RegTensor<float> a0, a1, b0, b1;
                    DataCopy<float, LoadDist::DIST_E2B_B32>(a0, t11T + k * 8U);
                    DataCopy<float, LoadDist::DIST_E2B_B32>(a1, t11T + 128U + k * 8U);
                    DataCopy<float, LoadDist::DIST_BLK>(b0, zTiles + k * 8U);
                    DataCopy<float, LoadDist::DIST_BLK>(b1, zTiles + 64U + k * 8U);
                    AscendC::Reg::MulAddDst(c00, a0, b0, all);
                    AscendC::Reg::MulAddDst(c01, a0, b1, all);
                    AscendC::Reg::MulAddDst(c10, a1, b0, all);
                    AscendC::Reg::MulAddDst(c11, a1, b1, all);
                }
                // k = 8..15: only ib=1 of T11 is nonzero (T11 is lower triangular!)
                for (uint16_t k = 8U; k < 16U; ++k) {
                    RegTensor<float> a1, b0, b1;
                    DataCopy<float, LoadDist::DIST_E2B_B32>(a1, t11T + 128U + k * 8U);
                    DataCopy<float, LoadDist::DIST_BLK>(b0, zTiles + 128U + (k - 8U) * 8U);
                    DataCopy<float, LoadDist::DIST_BLK>(b1, zTiles + 192U + (k - 8U) * 8U);
                    AscendC::Reg::MulAddDst(c10, a1, b0, all);
                    AscendC::Reg::MulAddDst(c11, a1, b1, all);
                }
                // Stitch 4 x 8x8 tiles into row-major [16, 16] FP32 at t10Row in 4 instructions!
                DataCopy<float, DataCopyMode::DATA_BLOCK_COPY>(t10Row + 0U,   c00, 2U, all);
                DataCopy<float, DataCopyMode::DATA_BLOCK_COPY>(t10Row + 8U,   c01, 2U, all);
                DataCopy<float, DataCopyMode::DATA_BLOCK_COPY>(t10Row + 128U, c10, 2U, all);
                DataCopy<float, DataCopyMode::DATA_BLOCK_COPY>(t10Row + 136U, c11, 2U, all);
            }
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

            // 4d. Cast T_00, T_10, 0, T_11 -> [32, 32] BF16 NZ at tNzDst!
            //     Col 0 (0..511 BF16):   T_00 [0..255], T_10 [256..511]
            //     Col 1 (512..1023 BF16): 0   [512..767], T_11 [768..1023]
            RegTensor<uint16_t> zeroBf;
            Duplicate(zeroBf, static_cast<uint16_t>(0));
            DataCopy(reinterpret_cast<__ubuf__ uint16_t*>(tNzDst) + 512U, zeroBf, bf16All);
            DataCopy(reinterpret_cast<__ubuf__ uint16_t*>(tNzDst) + 640U, zeroBf, bf16All);
            for (uint16_t k = 0U; k < 4U; ++k) {
                RegTensor<float> f0, f1, f2;
                RegTensor<bfloat16_t> b0, b1, b2;
                DataCopy(f0, t00Contig + k * 64U);
                DataCopy(f1, t10Row    + k * 64U);
                DataCopy(f2, t11Contig + k * 64U);
                Cast<bfloat16_t, float, kF2bfZero>(b0, f0, all);
                Cast<bfloat16_t, float, kF2bfZero>(b1, f1, all);
                Cast<bfloat16_t, float, kF2bfZero>(b2, f2, all);
                DataCopy<uint32_t, StoreDist::DIST_PACK_B32>(
                    reinterpret_cast<__ubuf__ uint32_t*>(tNzDst + k * 64U),
                    reinterpret_cast<RegTensor<uint32_t>&>(b0), all);
                DataCopy<uint32_t, StoreDist::DIST_PACK_B32>(
                    reinterpret_cast<__ubuf__ uint32_t*>(tNzDst + 256U + k * 64U),
                    reinterpret_cast<RegTensor<uint32_t>&>(b1), all);
                DataCopy<uint32_t, StoreDist::DIST_PACK_B32>(
                    reinterpret_cast<__ubuf__ uint32_t*>(tNzDst + 768U + k * 64U),
                    reinterpret_cast<RegTensor<uint32_t>&>(b2), all);
            }
        }
        }
        PipeBarrier<PIPE_V>();
    }
}

// Helper: Scale a [32, 128] BF16 compact NZ matrix in-place by a [128] FP32 column vector d!
__aicore__ inline __attribute__((always_inline)) void ScaleNz32x128InPlace(
    uint32_t nzUb, uint32_t dFp32Ub, uint32_t scratchUb)
{
    __ubuf__ float* dPtr = UbPtr<float>(dFp32Ub);
    __ubuf__ float* dtPtr = UbPtr<float>(scratchUb);
    __ubuf__ bfloat16_t* mat = UbPtr<bfloat16_t>(nzUb);
    __VEC_SCOPE__ {
        MaskReg fp32All = CreateMask<float, MaskPattern::ALL>();
        MaskReg bf16All = CreateMask<bfloat16_t, MaskPattern::ALL>();
        RegTensor<float> dEven, dOdd;
        DataCopy<float, LoadDist::DIST_DINTLV_B32>(dEven, dOdd, dPtr);
        DataCopy(dtPtr, dEven, fp32All);
        DataCopy(dtPtr + 64U, dOdd, fp32All);
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

        for (uint16_t s = 0U; s < 8U; ++s) {
            RegTensor<float> scEven, scOdd;
            DataCopy<float, LoadDist::DIST_BLK>(scEven, dtPtr + s * 8U);
            DataCopy<float, LoadDist::DIST_BLK>(scOdd,  dtPtr + 64U + s * 8U);
            const uint32_t sBase = s * 32U * 16U;
            for (uint16_t blk = 0U; blk < 4U; ++blk) {
                RegTensor<bfloat16_t> x, lo, hi;
                RegTensor<float> ev, od;
                const uint32_t off = sBase + blk * 128U;
                DataCopy(x, mat + off);
                Cast<float, bfloat16_t, kBf2fZero>(ev, x, bf16All);
                Cast<float, bfloat16_t, kBf2fOne>(od, x, bf16All);
                Mul(ev, ev, scEven, fp32All);
                Mul(od, od, scOdd,  fp32All);
                Cast<bfloat16_t, float, kF2bfZero>(lo, ev, bf16All);
                Cast<bfloat16_t, float, kF2bfOne>(hi, od, bf16All);
                Or(reinterpret_cast<RegTensor<uint16_t>&>(lo),
                   reinterpret_cast<RegTensor<uint16_t>&>(lo),
                   reinterpret_cast<RegTensor<uint16_t>&>(hi), bf16All);
                DataCopy(mat + off, lo, bf16All);
            }
        }
    }
}

// Post-kInvReady Asynchronous Writeback (V2.1 Key-Path Unload!):
//   - Mask A_qk (and flip sign on lane 1, patch exact diagonal for Key 6/8) -> GM Zone C-Fwd
//   - Lane 0: compute d_64 = d_0 * d_1 -> GM Zone H-AIV d_pack, and Kbar_0' = Kbar_0 * d_1 -> GM Zone H-Cube
//   - Lane 1: compute Qbar_1' = Qbar_1 * d_0 -> GM Zone C-Fwd
template <uint32_t KeyId, bool BypassColdZoneL2, bool WriteTrainAux = false>
__aicore__ inline __attribute__((always_inline)) void RunAsyncPostInvWriteback(
    const __gm__ PrepTileArgs* args, uint64_t cacheBasePair,
    uint32_t lane, uint32_t head, uint32_t seqLen, uint32_t basePair, uint32_t batchCount,
    uint32_t slot, uint32_t totalChunks, uint32_t diagSaveBaseUb, uint32_t repairedMask)
{
    using Traits = PrepKeyTraits<KeyId>;
    __ubuf__ uint16_t* causalMask = UbPtr<uint16_t>(PrepUbMap::kP2CausalMaskU16);

    for (uint32_t b = 0U; b < batchCount; ++b) {
        const uint32_t pair = basePair + b;
        const bool validChunk = (pair * 2U + lane) < totalChunks;
        const bool mergePair  = (pair * 2U + 1U) < totalChunks;
        if (!validChunk) {
            continue;
        }
        const bool isRepaired = Traits::kGuard && ((repairedMask & (1U << (slot * 2U + b))) != 0U);
        const uint32_t rowB = pair * kPairRows + lane * kChunkRows;
        const uint32_t validRows = (rowB >= seqLen) ? 0U :
            ((seqLen - rowB < kChunkRows) ? (seqLen - rowB) : kChunkRows);

        // 1. Causal mask A_qk (+ 1-cycle bit-exact BF16 Xor sign flip on lane 1!)
        const uint32_t aqkUb = PrepUbMap::kAqkRecv + slot * PrepUbMap::kAqkSlotBytes + b * 2U * 1024U;
        // Dead kP2Work regions (0 overlap with kWorkHsTmp, kP2TNzOut, or b^1; drained by async MTE3_V(2)!):
        //   trainAqk[b]: kP2BcastL + b * 2048U ([167..171 KiB))
        //   trainAkk[b]: kP2TDiag  + b * 2048U ([175..179 KiB))
        const uint32_t aqkStageUb = PrepUbMap::kP2BcastL + b * 2048U;
        const uint32_t akkStageUb = PrepUbMap::kP2TDiag  + b * 2048U;
        if (!isRepaired) {
        __ubuf__ uint16_t* aqk = UbPtr<uint16_t>(aqkUb);
        __ubuf__ uint16_t* aqkNd = UbPtr<uint16_t>(aqkStageUb);
        __VEC_SCOPE__ {
            MaskReg all16 = CreateMask<uint16_t, MaskPattern::ALL>();
            RegTensor<uint16_t> m0, m1, v0, v1, zero, signMask;
            Duplicate(zero, static_cast<uint16_t>(0));
            Duplicate(signMask, static_cast<uint16_t>(0x8000U));
            DataCopy(m0, causalMask);
            DataCopy(m1, causalMask + 128U);

            // Block (0,0) [0..255]: causal mask (+ sign flip on lane 1) + fused 256B ND pack!
            DataCopy(v0, aqk + 0U);
            DataCopy(v1, aqk + 128U);
            if (lane == 1U) {
                Xor(v0, v0, signMask, all16);
                Xor(v1, v1, signMask, all16);
            }
            And(v0, v0, m0, all16);
            And(v1, v1, m1, all16);
            DataCopy(aqk + 0U,   v0, all16);
            DataCopy(aqk + 128U, v1, all16);
            if constexpr (WriteTrainAux) {
                DataCopy<uint16_t, DataCopyMode::DATA_BLOCK_COPY>(aqkNd + 0U,   v0,   2U, all16);
                DataCopy<uint16_t, DataCopyMode::DATA_BLOCK_COPY>(aqkNd + 16U,  zero, 2U, all16);
                DataCopy<uint16_t, DataCopyMode::DATA_BLOCK_COPY>(aqkNd + 256U, v1,   2U, all16);
                DataCopy<uint16_t, DataCopyMode::DATA_BLOCK_COPY>(aqkNd + 272U, zero, 2U, all16);
            }

            // Block (1,0) [256..511]: strictly below diag (sign flip on lane 1 only) + fused 256B ND pack!
            if constexpr (WriteTrainAux) {
                DataCopy(v0, aqk + 256U);
                DataCopy(v1, aqk + 384U);
                if (lane == 1U) {
                    Xor(v0, v0, signMask, all16);
                    Xor(v1, v1, signMask, all16);
                    DataCopy(aqk + 256U, v0, all16);
                    DataCopy(aqk + 384U, v1, all16);
                }
                DataCopy<uint16_t, DataCopyMode::DATA_BLOCK_COPY>(aqkNd + 512U, v0, 2U, all16);
                DataCopy<uint16_t, DataCopyMode::DATA_BLOCK_COPY>(aqkNd + 768U, v1, 2U, all16);
            } else if (lane == 1U) {
                DataCopy(v0, aqk + 256U);
                DataCopy(v1, aqk + 384U);
                Xor(v0, v0, signMask, all16);
                Xor(v1, v1, signMask, all16);
                DataCopy(aqk + 256U, v0, all16);
                DataCopy(aqk + 384U, v1, all16);
            }

            // Block (0,1) [512..767]: strictly upper triangle -> 0
            DataCopy(aqk + 512U, zero, all16);
            DataCopy(aqk + 640U, zero, all16);

            // Block (1,1) [768..1023]: causal mask (+ sign flip on lane 1) + fused 256B ND pack!
            DataCopy(v0, aqk + 768U);
            DataCopy(v1, aqk + 896U);
            if (lane == 1U) {
                Xor(v0, v0, signMask, all16);
                Xor(v1, v1, signMask, all16);
            }
            And(v0, v0, m0, all16);
            And(v1, v1, m1, all16);
            DataCopy(aqk + 768U, v0, all16);
            DataCopy(aqk + 896U, v1, all16);
            if constexpr (WriteTrainAux) {
                DataCopy<uint16_t, DataCopyMode::DATA_BLOCK_COPY>(aqkNd + 528U, v0, 2U, all16);
                DataCopy<uint16_t, DataCopyMode::DATA_BLOCK_COPY>(aqkNd + 784U, v1, 2U, all16);
            }
        }
        (void)aqkNd;
        // Optional exact diagonal patch for Key 6/8/14/20 (mirrors into ndAqkU16 when WriteTrainAux!)
        if constexpr (Traits::kCaptureDiag) {
            SetFlag<HardEvent::V_S>(1);
            WaitFlag<HardEvent::V_S>(1);
            __ubuf__ uint32_t* diagU32  = UbPtr<uint32_t>(diagSaveBaseUb + b * 128U);
            __ubuf__ uint16_t* aqkU16   = UbPtr<uint16_t>(aqkUb);
            __ubuf__ uint16_t* ndAqkU16 = UbPtr<uint16_t>(aqkStageUb);
            for (uint32_t i = 0U; i < 16U; ++i) {
                const uint32_t u0 = diagU32[i];
                const uint32_t u1 = diagU32[16U + i];
                const uint16_t d0 = static_cast<uint16_t>((u0 + 0x7FFFU + ((u0 >> 16U) & 1U)) >> 16U);
                const uint16_t d1 = static_cast<uint16_t>((u1 + 0x7FFFU + ((u1 >> 16U) & 1U)) >> 16U);
                aqkU16[i * 16U + i]        = d0;
                aqkU16[768U + i * 16U + i] = d1;
                if constexpr (WriteTrainAux) {
                    if (args->trainAqk != 0ULL) {
                        ndAqkU16[i * 32U + i]               = d0;
                        ndAqkU16[(16U + i) * 32U + 16U + i] = d1;
                    }
                }
            }
            (void)ndAqkU16;
            SetFlag<HardEvent::S_MTE3>(1);
            WaitFlag<HardEvent::S_MTE3>(1);
        }

        } // end if (!isRepaired)
        // Full-width 256B NZ->ND pack for pure-FP32 trainAkk into dead kP2TDiag + b*2048U (0 narrow mask=16 VF!)
        if constexpr (WriteTrainAux) {
            if (validRows > 0U && args->trainAkk != 0ULL) {
                __ubuf__ uint16_t* akkNz = UbPtr<uint16_t>(PrepUbMap::kP2TNzOut + b * 2U * 1024U);
                __ubuf__ uint16_t* akkNd = UbPtr<uint16_t>(akkStageUb);
                __VEC_SCOPE__ {
                    MaskReg all16 = CreateMask<uint16_t, MaskPattern::ALL>();
                    for (uint16_t g = 0U; g < 4U; ++g) {
                        RegTensor<uint16_t> c0, c1;
                        DataCopy(c0, akkNz + g * 128U);
                        DataCopy(c1, akkNz + 512U + g * 128U);
                        DataCopy<uint16_t, DataCopyMode::DATA_BLOCK_COPY>(akkNd + g * 256U + 0U,  c0, 2U, all16);
                        DataCopy<uint16_t, DataCopyMode::DATA_BLOCK_COPY>(akkNd + g * 256U + 16U, c1, 2U, all16);
                    }
                }
            }
        }
        (void)akkStageUb;
        // Write A_qk -> Zone C-Fwd GM (+ optional RECOMPUTE trainAqk & trainAkk ND with CACHE_MODE_DISABLE)
        SetFlag<HardEvent::V_MTE3>(3);
        WaitFlag<HardEvent::V_MTE3>(3);
        const uint64_t pLin = cacheBasePair + b;
        if (!isRepaired) {
            GM_ADDR aqkAddr = ToGmAddr(args->zoneCFwdBase + pLin * kCFwdPairBytes +
                                       (lane == 0U ? kCFwdOffAqk0 : kCFwdOffAqk1));
            CopyUbCompactToGm<BypassColdZoneL2>(aqkAddr, aqkUb, kChunkRows * kChunkRows);
        }
        if constexpr (WriteTrainAux) {
            if (validRows > 0U) {
                const uint64_t hRow = static_cast<uint64_t>(head) * seqLen + rowB;
                if (!isRepaired && args->trainAqk != 0ULL) {
                    GlobalTensor<bfloat16_t> g;
                    g.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->trainAqk) + hRow * kChunkRows);
                    g.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
                    DataCopy(g, UbT<bfloat16_t>(aqkStageUb, kChunkRows * kChunkRows), validRows * kChunkRows);
                }
                if (args->trainAkk != 0ULL) {
                    GlobalTensor<bfloat16_t> g;
                    g.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(args->trainAkk) + hRow * kChunkRows);
                    g.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
                    DataCopy(g, UbT<bfloat16_t>(akkStageUb, kChunkRows * kChunkRows), validRows * kChunkRows);
                }
            }
        }

        // 2. Scale Kbar_0' = Kbar_0 * d_1 (lane 0) & d_64 = d_0 * d_1, OR Qbar_1' = Qbar_1 * d_0 (lane 1)
        if (mergePair) {
            const uint32_t savedKqUb = PrepUbMap::SavedKq(slot, b);
            const uint32_t dLocUb    = PrepUbMap::SavedDLocal(slot, b);
            const uint32_t dPeerUb   = PrepUbMap::kSavedDPeer + b * 512U;
            ScaleNz32x128InPlace(savedKqUb, dPeerUb, PrepUbMap::kWorkHsTmp);
            if (lane == 0U) {
                // d_64 = d_0 * d_1 -> store in dLocUb, then DMA to Zone H-AIV d_pack!
                __VEC_SCOPE__ {
                    MaskReg fp32All = CreateMask<float, MaskPattern::ALL>();
                    RegTensor<float> a0, a1, p0, p1;
                    DataCopy(a0, UbPtr<float>(dLocUb));
                    DataCopy(a1, UbPtr<float>(dLocUb) + 64U);
                    DataCopy(p0, UbPtr<float>(dPeerUb));
                    DataCopy(p1, UbPtr<float>(dPeerUb) + 64U);
                    Mul(a0, a0, p0, fp32All);
                    Mul(a1, a1, p1, fp32All);
                    DataCopy(UbPtr<float>(dLocUb), a0, fp32All);
                    DataCopy(UbPtr<float>(dLocUb) + 64U, a1, fp32All);
                }
            }
            SetFlag<HardEvent::V_MTE3>(4);
            WaitFlag<HardEvent::V_MTE3>(4);
            if (lane == 0U) {
                GlobalTensor<float> d64Gm;
                d64Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args->zoneHAivDBase + pLin * kHAivDPairBytes));
                DataCopy(d64Gm, UbT<float>(dLocUb, kDim), kDim);
                CopyUbCompactToGm<false>(ToGmAddr(args->zoneHCubeBase + pLin * kHCubePairBytes + kHCubeOffKbar0),
                                         savedKqUb, kChunkRows * kDim);
            } else {
                CopyUbCompactToGm<BypassColdZoneL2>(ToGmAddr(args->zoneCFwdBase + pLin * kCFwdPairBytes + kCFwdOffQbar1),
                                                    savedKqUb, kChunkRows * kDim);
            }
        }
    }
}

template <uint32_t KeyId, bool GateFp32, bool BetaFp32, bool SingleQuantFuse, bool BypassRawL2, bool BypassColdZoneL2, bool WriteTrainAux = false>
__aicore__ inline __attribute__((always_inline)) void RunAivP0Batch(
    const __gm__ PrepTileArgs* args, uint64_t cacheBasePair,
    uint32_t coreId, uint32_t lane, uint32_t head, uint32_t qkHead,
    uint32_t seqLen, uint32_t totalChunks, float alpha,
    uint32_t slot, uint32_t basePair, uint32_t batchCount,
    bool hasPrevP0, bool needSlotFree, bool waitPrevPost, bool alreadyPrefetched,
    uint32_t& repairedMask)
{
    using Traits = PrepKeyTraits<KeyId>;
    if constexpr (Traits::kGuard) {
        repairedMask &= ~(3U << (slot * 2U));
    }
    if (!alreadyPrefetched) {
        if (hasPrevP0) {
            WaitFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::MTE3_MTE2>(0);
        }
        const uint32_t row0 = basePair * kPairRows + lane * kChunkRows;
        const uint32_t v0   = (row0 >= seqLen) ? 0U :
            ((seqLen - row0 < kChunkRows) ? (seqLen - row0) : kChunkRows);
        IssueChunkPrefetch<GateFp32, BetaFp32, BypassRawL2>(args, head, qkHead, row0, v0, 0U);
        SetFlag<HardEvent::MTE2_V>(0);
        if (batchCount == 2U) {
            const uint32_t row1 = (basePair + 1U) * kPairRows + lane * kChunkRows;
            const uint32_t v1   = (row1 >= seqLen) ? 0U :
                ((seqLen - row1 < kChunkRows) ? (seqLen - row1) : kChunkRows);
            IssueChunkPrefetch<GateFp32, BetaFp32, BypassRawL2>(args, head, qkHead, row1, v1, 1U);
            SetFlag<HardEvent::MTE2_V>(1);
        }
    }
    for (uint32_t b = 0U; b < batchCount; ++b) {
        const uint32_t pair = basePair + b;
        const uint32_t rowB = pair * kPairRows + lane * kChunkRows;
        const uint32_t validRows = (rowB >= seqLen) ? 0U :
            ((seqLen - rowB < kChunkRows) ? (seqLen - rowB) : kChunkRows);
        const bool validChunk = (pair * 2U + lane) < totalChunks;
        const bool mergePair  = (pair * 2U + 1U) < totalChunks;

        if (b == 0U) {
            WaitFlag<HardEvent::MTE2_V>(0);
        } else {
            WaitFlag<HardEvent::MTE2_V>(1);
        }
        // Overlap Gate+4-Chain-Cumsum+Norm1 with Cube WU(k-2), Post(k-2) & prior P0 GM MTE3!
        // InvQUb/InvKUb are double-buffered by inBank for WriteTrainAux so b=1 Norm1 never races b=0 MTE3.
        const bool needRepair = RunP0GateNormTreeCumsum<KeyId, GateFp32, BetaFp32, WriteTrainAux>(
            b, validRows, alpha, args->lowerBound, args->queryScale, args->epsilon, args->mathMode,
            PrepUbMap::SavedBetaF32(slot, b), PrepUbMap::SavedDiag(slot, b));
        if (b == 0U) {
            if (waitPrevPost) {
                WaitFlag<HardEvent::MTE3_V>(2);
            }
            if (hasPrevP0) {
                WaitFlag<HardEvent::MTE3_V>(0);
            }
        } else {
            WaitFlag<HardEvent::MTE3_V>(0);
        }
        if constexpr (Traits::kGuard) {
            if (__builtin_expect(needRepair, 0)) {
                repairedMask |= (1U << (slot * 2U + b));
                RunP0RepairChunk<KeyId, SingleQuantFuse, BypassColdZoneL2, WriteTrainAux>(
                    args, cacheBasePair + b, coreId, lane, head, qkHead, rowB, validRows,
                    slot, b, b, mergePair, validChunk, PrepUbMap::SavedBetaF32(slot, b),
                    (b == 0U && needSlotFree), (b + 1U == batchCount));
            } else {
                RunP0BuildAndExportChunk<KeyId, SingleQuantFuse, BypassColdZoneL2, WriteTrainAux>(
                    args, cacheBasePair + b, coreId, lane, head, qkHead, rowB, validRows, pair, slot, b, b, mergePair, validChunk,
                    PrepUbMap::SavedBetaF32(slot, b), PrepUbMap::SavedDiag(slot, b),
                    (b == 0U && needSlotFree), (b + 1U == batchCount));
            }
        } else {
            (void)needRepair;
            RunP0BuildAndExportChunk<KeyId, SingleQuantFuse, BypassColdZoneL2, WriteTrainAux>(
                args, cacheBasePair + b, coreId, lane, head, qkHead, rowB, validRows, pair, slot, b, b, mergePair, validChunk,
                PrepUbMap::SavedBetaF32(slot, b), PrepUbMap::SavedDiag(slot, b),
                (b == 0U && needSlotFree), (b + 1U == batchCount));
        }
        SetFlag<HardEvent::MTE3_V>(0);
    }
    SetFlag<HardEvent::V_MTE2>(0);
    SetFlag<HardEvent::MTE3_MTE2>(0);
}

template <uint32_t KeyId, bool GateFp32, bool BetaFp32, bool SingleQuantFuse, bool BypassRawL2, bool BypassColdZoneL2, bool WriteTrainAux = false>
__aicore__ inline __attribute__((always_inline)) void RunAivP2PostBatch(
    const __gm__ PrepTileArgs* args, uint64_t cacheBasePair,
    uint32_t coreId, uint32_t lane, uint32_t pHead, uint32_t nextHead, uint32_t nextQkHead,
    uint32_t seqLen, uint32_t totalChunks,
    uint32_t slot, uint32_t basePair, uint32_t batchCount, bool waitPrevPost,
    bool prefetchNext, uint32_t nextBasePair, uint32_t nextBatchCount,
    uint32_t repairedMask)
{
    using Traits = PrepKeyTraits<KeyId>;
    using L1M = PrepL1Map<SingleQuantFuse>;
    if (waitPrevPost) {
        WaitFlag<HardEvent::MTE3_V>(2);
    }
    WaitCubeV(PrepFlags::ScoresReady(slot));

    // Order MTE2(dPeer) strictly AFTER WaitCubeV(ScoresReady) (and prior Post V!)
    SetFlag<HardEvent::V_MTE2>(3);
    WaitFlag<HardEvent::V_MTE2>(3);
    {
        const uint32_t peerLane = 1U - lane;
        for (uint32_t b = 0U; b < batchCount; ++b) {
            if ((basePair + b) * 2U + 1U < totalChunks) {
                GlobalTensor<float> dPeerGm;
                dPeerGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(
                    DecayExchangeAddr(args->scratchBase, coreId, slot, b, peerLane)));
                DataCopy(UbT<float>(PrepUbMap::kSavedDPeer + b * 512U, kDim), dPeerGm, kDim);
            }
        }
        SetFlag<HardEvent::MTE2_V>(2);
    }

    // Background HBM prefetch of next batch (k+1) overlapped 100% with P2(k-1) + Post(k-1)!
    // WaitFlag<V_MTE2/MTE3_MTE2> stalls ONLY PIPE_MTE2 (0 stall on PIPE_V!).
    if (prefetchNext) {
        WaitFlag<HardEvent::V_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(0);
        const uint32_t row0 = nextBasePair * kPairRows + lane * kChunkRows;
        const uint32_t v0   = (row0 >= seqLen) ? 0U :
            ((seqLen - row0 < kChunkRows) ? (seqLen - row0) : kChunkRows);
        IssueChunkPrefetch<GateFp32, BetaFp32, BypassRawL2>(args, nextHead, nextQkHead, row0, v0, 0U);
        SetFlag<HardEvent::MTE2_V>(0);
        if (nextBatchCount == 2U) {
            const uint32_t row1 = (nextBasePair + 1U) * kPairRows + lane * kChunkRows;
            const uint32_t v1   = (row1 >= seqLen) ? 0U :
                ((seqLen - row1 < kChunkRows) ? (seqLen - row1) : kChunkRows);
            IssueChunkPrefetch<GateFp32, BetaFp32, BypassRawL2>(args, nextHead, nextQkHead, row1, v1, 1U);
            SetFlag<HardEvent::MTE2_V>(1);
        }
    }

    if constexpr (Traits::kGuard) {
        if (__builtin_expect((repairedMask & (3U << (slot * 2U))) != 0U, 0)) {
            for (uint32_t b = 0U; b < batchCount; ++b) {
                if ((repairedMask & (1U << (slot * 2U + b))) != 0U && args->repairBase != 0ULL) {
                    const uint32_t dstOff = PrepUbMap::kAkkRecv + slot * PrepUbMap::kAkkSlotBytes + b * 4U * 1024U;
                    GlobalTensor<float> repGm;
                    repGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(RepairAkkAddr(args->repairBase, coreId, lane, slot, b)));
                    DataCopy(UbT<float>(dstOff, kChunkRows * kChunkRows), repGm, kChunkRows * kChunkRows);
                }
            }
            SetFlag<HardEvent::MTE2_V>(3);
            WaitFlag<HardEvent::MTE2_V>(3);
        }
    }

    // WriteTrainAux (Keys 13/19 RECOMPUTE) exports full inverse T = [T_00, T_10; 0, T_11] from UB to trainAkk,
    // so Cube Schur offload (which computes T_10 in Cube L1 only) is strictly gated to !WriteTrainAux.
    constexpr bool kUseCubeSchur = Traits::kCubeSchurT10 && !WriteTrainAux;
    RunP2BatchInverse<kUseCubeSchur>(slot, batchCount, PrepUbMap::SavedBetaF32(slot, 0U));

    SetFlag<HardEvent::V_MTE3>(5);
    WaitFlag<HardEvent::V_MTE3>(5);
    for (uint32_t b = 0U; b < batchCount; ++b) {
        CopyUbCompactToL1(L1M::TMat(slot, b, lane),
                          PrepUbMap::kP2TNzOut + b * 2U * 1024U, kChunkRows * kChunkRows);
    }
    SignalCubeMte3(PrepFlags::InvReady(slot));

    WaitFlag<HardEvent::MTE2_V>(2);

    if (lane == 1U) {
        for (uint32_t b = 0U; b < batchCount; ++b) {
            if ((basePair + b) * 2U + 1U < totalChunks) {
                const uint32_t kb1Ub = PrepUbMap::SavedKb1(slot, b);
                ScaleNz32x128InPlace(kb1Ub, PrepUbMap::kSavedDPeer + b * 512U, PrepUbMap::kWorkHsTmp);
                SetFlag<HardEvent::V_MTE3>(6);
                WaitFlag<HardEvent::V_MTE3>(6);
                CopyUbCompactToL1(L1M::Rhs(slot, b, 1U), kb1Ub, kChunkRows * kDim);
            }
        }
    } else {
        // Order MTE2(dPeer) -> V -> MTE3 before SignalCubeMte3(Kb1Ready), eliminating DecayExchange GM WAR!
        SetFlag<HardEvent::V_MTE3>(6);
        WaitFlag<HardEvent::V_MTE3>(6);
    }

    SignalCubeMte3(PrepFlags::Kb1Ready(slot));

    RunAsyncPostInvWriteback<KeyId, BypassColdZoneL2, WriteTrainAux>(
        args, cacheBasePair, lane, pHead, seqLen, basePair, batchCount, slot, totalChunks,
        PrepUbMap::SavedDiag(slot, 0U), repairedMask);
    SetFlag<HardEvent::MTE3_V>(2);
}

} // namespace DetailVec

#endif // __DAV_C310_VEC__

// ============================================================================
// Unified PrepTileV2 Entry Point (MIX AIC + 2x AIV)
// ============================================================================
template <uint32_t KeyId,
          bool GateFp32 = false,
          bool BetaFp32 = false,
          bool SingleQuantFuse = (KCP_V2_SINGLE_QUANT_FUSE != 0),
          bool BypassRawL2 = true,
          bool BypassColdZoneL2 = (KCP_V2_BYPASS_COLD_L2 != 0),
          bool WriteTrainAux = false>
__aicore__ inline __attribute__((always_inline)) void RunPrepTileV2(const __gm__ PrepTileArgs* args)
{
    const uint32_t totalChunks = args->totalChunks;
    const uint32_t totalPairs  = args->totalPairs;

#if defined(__DAV_C310_CUBE__)
    const uint32_t coreId = AscendC::GetBlockIdx();
    if (coreId >= args->numCores) {
        return;
    }
    DetailCube::InitCubeSpr();
    int64_t tStartCube = 0;
    if (args->laneCycles != 0ULL) {
        tStartCube = AscendC::GetSystemCycle();
    }

    bool initUpper0 = true;
    bool initUpper1 = true;
    const uint32_t totalWork = args->heads * totalPairs;
    const uint32_t workStart = (totalWork * coreId) / args->numCores;
    const uint32_t workEnd   = (totalWork * (coreId + 1U)) / args->numCores;
    uint32_t wCur = workStart;
    while (wCur < workEnd) {
        const uint32_t head      = wCur / totalPairs;
        const uint32_t pStart    = wCur - head * totalPairs;
        const uint32_t remInHead = totalPairs - pStart;
        const uint32_t segPairs  = (workEnd - wCur < remInHead) ? (workEnd - wCur) : remInHead;
        wCur += segPairs;

        const uint64_t headPairBase = static_cast<uint64_t>(head) * args->maxPairs;
        const uint32_t numBatches   = (segPairs + 1U) / 2U;
        // Single unified zero-bubble loop: WU(k-1) FIRST (releases SlotFree early!), Scores(k) SECOND (overlaps P0(k+1))!
        for (uint32_t k = 0U; k <= numBatches; ++k) {
            if (k > 0U) {
                const uint32_t prevBase = pStart + (k - 1U) * 2U;
                const uint32_t prevCnt  = ((k - 1U) * 2U + 2U <= segPairs) ? 2U : 1U;
                constexpr bool kUseCubeSchur = PrepKeyTraits<KeyId>::kCubeSchurT10 && !WriteTrainAux;
                DetailCube::CubeFormWuPreMergeBatch<SingleQuantFuse, kUseCubeSchur, BypassColdZoneL2>(
                    args, headPairBase + prevBase, prevBase, prevCnt, (k - 1U) & 1U, totalChunks,
                    (k > 1U));
            }
            if (k < numBatches) {
                const uint32_t curBase = pStart + k * 2U;
                const uint32_t curCnt  = (k * 2U + 2U <= segPairs) ? 2U : 1U;
                DetailCube::CubeFormScoresBatch<SingleQuantFuse, BypassColdZoneL2>(
                    args, headPairBase + curBase, curBase, curCnt, k & 1U, totalChunks,
                    (k > 0U), initUpper0, initUpper1);
            }
        }
        if (numBatches > 0U) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(1);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    if (args->laneCycles != 0ULL) {
        AscendC::PipeBarrier<PIPE_ALL>();
        __gm__ int64_t* cyc = reinterpret_cast<__gm__ int64_t*>(args->laneCycles) + coreId * 4U;
        cyc[0] = AscendC::GetSystemCycle() - tStartCube;
    }

#elif defined(__DAV_C310_VEC__)
    // dav_3510 MIX_AIC_1_2: AIV GetBlockIdx() returns 0..2*N-1 (worker = idx>>1, lane = idx&1)
    const uint32_t rawBlk = AscendC::GetBlockIdx();
    const uint32_t coreId = rawBlk >> 1U;
    const uint32_t lane   = rawBlk & 1U;
    if (coreId >= args->numCores) {
        return;
    }

    using Traits = PrepKeyTraits<KeyId>;
    DetailVec::InitPersistentTables();

    int64_t tStartVec = 0;
    if (args->laneCycles != 0ULL) {
        tStartVec = AscendC::GetSystemCycle();
    }

    const uint32_t seqLen = args->seqLen;
    const uint32_t dtBiasUb = PrepUbMap::kInput + PrepUbMap::kInOffAux + PrepUbMap::kAuxOffDtBias;
    const uint32_t totalWork = args->heads * totalPairs;
    const uint32_t workStart = (totalWork * coreId) / args->numCores;
    const uint32_t workEnd   = (totalWork * (coreId + 1U)) / args->numCores;
    uint32_t wCur = workStart;

    while (wCur < workEnd) {
        const uint32_t head      = wCur / totalPairs;
        const uint32_t pStart    = wCur - head * totalPairs;
        const uint32_t remInHead = totalPairs - pStart;
        const uint32_t segPairs  = (workEnd - wCur < remInHead) ? (workEnd - wCur) : remInHead;
        wCur += segPairs;

        const uint64_t headPairBase = static_cast<uint64_t>(head) * args->maxPairs;
        const uint32_t numBatches   = (segPairs + 1U) / 2U;
        const uint32_t qkHead = head / args->qkGroup;
        // V1 LogAlpha contract: Key 0 BoundedSigmoid takes pre-exp alpha > 0 (default 1.0);
        // Key 8 Softplus takes log-space A_log (default 0.0, exp computed in RunP0GateNormTreeCumsum).
        float alpha = (Traits::kGate == GateKindV2::BoundedSigmoid) ? 1.0f : 0.0f;
        if constexpr (Traits::kGate != GateKindV2::DirectLog) {
            if (args->aLog != 0ULL) {
                alpha = reinterpret_cast<__gm__ const float*>(args->aLog)[head];
            }
            if (args->dtBias != 0ULL) {
                AscendC::GlobalTensor<float> dtGm;
                dtGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args->dtBias) + static_cast<uint64_t>(head) * kDim);
                AscendC::DataCopy(DetailVec::UbT<float>(dtBiasUb, kDim), dtGm, kDim);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(5);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(5);
            } else {
                AscendC::Duplicate(DetailVec::UbT<float>(dtBiasUb, kDim), 0.0f, kDim);
                AscendC::PipeBarrier<PIPE_V>();
            }
        }

        if (numBatches > 0U) {
            // Single unified zero-bubble loop across balanced (head, pStart..pStart+segPairs) segment!
            uint32_t repairedMask = 0U;
            for (uint32_t k = 0U; k <= numBatches; ++k) {
                if (k < numBatches) {
                    const uint32_t curBase = pStart + k * 2U;
                    const uint32_t curCnt  = (k * 2U + 2U <= segPairs) ? 2U : 1U;
                    DetailVec::RunAivP0Batch<KeyId, GateFp32, BetaFp32, SingleQuantFuse, BypassRawL2, BypassColdZoneL2, WriteTrainAux>(
                        args, headPairBase + curBase, coreId, lane, head, qkHead, seqLen, totalChunks, alpha,
                        k & 1U, curBase, curCnt, (k > 0U), (k >= 2U), (k >= 2U), (k >= 2U), repairedMask);
                }
                if (k > 0U) {
                    const uint32_t prevBase = pStart + (k - 1U) * 2U;
                    const uint32_t prevCnt  = ((k - 1U) * 2U + 2U <= segPairs) ? 2U : 1U;
                    const bool prefNext     = (k + 1U < numBatches);
                    const uint32_t nextBase = pStart + (k + 1U) * 2U;
                    const uint32_t nextCnt  = ((k + 1U) * 2U + 2U <= segPairs) ? 2U : 1U;
                    DetailVec::RunAivP2PostBatch<KeyId, GateFp32, BetaFp32, SingleQuantFuse, BypassRawL2, BypassColdZoneL2, WriteTrainAux>(
                        args, headPairBase + prevBase, coreId, lane, head, head, qkHead, seqLen, totalChunks,
                        (k - 1U) & 1U, prevBase, prevCnt, (k == numBatches && numBatches >= 2U),
                        prefNext, nextBase, nextCnt, repairedMask);
                }
            }
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(2);
            if (numBatches >= 2U) {
                DetailVec::WaitCubeMte3(PrepFlags::SlotFree((numBatches - 2U) & 1U));
            }
            DetailVec::WaitCubeMte3(PrepFlags::SlotFree((numBatches - 1U) & 1U));
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }

    if (args->laneCycles != 0ULL) {
        AscendC::PipeBarrier<PIPE_ALL>();
        __gm__ int64_t* cyc = reinterpret_cast<__gm__ int64_t*>(args->laneCycles) + coreId * 4U + 1U + lane;
        *cyc = AscendC::GetSystemCycle() - tStartVec;
    }
#else
    (void)args;
    (void)totalChunks;
    (void)totalPairs;
#endif
}

// ============================================================================
// Contract #1: Contiguous Pair-Range PrepTile Entry for Super-Tile & r0 L2 Ring
//   - template <bool kBypassColdL2>:
//       * Mid mode:      kBypassColdL2 = true  (Zone C-Fwd bypasses L2 -> -4.6%)
//       * r0 L2 Ring:    kBypassColdL2 = false (Zone H + Zone C-Fwd all hot in L2 Ring!)
//   - Decoupled cachePairBase allows writing either directly into global 3-Zone
//     cache [head * maxPairs + pairBegin] OR core-private L2 Ring [coreId * stride].
//   - Ends with IntraCoreFenceV2() so subsequent Sum64/FwdTile on the same core
//     sees all Cube FIX and AIV MTE3 writes with zero SyncAll and zero races.
// ============================================================================
// Dual-Segment Continuous PrepTile Range (zero drain & zero PipeBarrier between seg A and seg B!)
// When pairCountB == 0, executes seg A only via the exact same single call site!
template <uint32_t KeyId,
          bool kBypassColdL2,
          bool GateFp32 = false,
          bool BetaFp32 = false,
          bool SingleQuantFuse = (KCP_V2_SINGLE_QUANT_FUSE != 0),
          bool BypassRawL2 = true,
          bool WriteTrainAux = false>
__aicore__ inline __attribute__((always_inline)) void RunPrepTileDualRangeV2(
    const __gm__ PrepTileArgs* args,
    uint32_t coreId,
    uint32_t lane,
    uint32_t headA,
    uint32_t pairBeginA,
    uint32_t pairCountA,
    uint64_t cachePairBaseA,
    uint32_t headB,
    uint32_t pairBeginB,
    uint32_t pairCountB,
    uint64_t cachePairBaseB,
    bool initTables = true,
    bool doFence = true)
{
    const uint32_t nbA = (pairCountA + 1U) / 2U;
    const uint32_t nbB = (pairCountB + 1U) / 2U;
    const uint32_t totalBatches = nbA + nbB;
    if (totalBatches == 0U) {
        return;
    }
    const uint32_t totalChunks = args->totalChunks;

#if defined(__DAV_C310_CUBE__)
    (void)coreId; (void)lane; (void)headA; (void)headB; (void)initTables;
    DetailCube::InitCubeSpr();
    bool initUpper0 = true;
    bool initUpper1 = true;
    for (uint32_t k = 0U; k <= totalBatches; ++k) {
        if (k > 0U) {
            const uint32_t pb = k - 1U;
            const bool isB    = (pb >= nbA);
            const uint32_t si = isB ? (pb - nbA) : pb;
            const uint32_t pCnt = isB ? pairCountB : pairCountA;
            const uint32_t off  = si * 2U;
            const uint32_t base = (isB ? pairBeginB : pairBeginA) + off;
            const uint32_t cnt  = (off + 2U <= pCnt) ? 2U : 1U;
            const uint64_t cBase = (isB ? cachePairBaseB : cachePairBaseA) + off;
            constexpr bool kUseCubeSchur = PrepKeyTraits<KeyId>::kCubeSchurT10 && !WriteTrainAux;
            DetailCube::CubeFormWuPreMergeBatch<SingleQuantFuse, kUseCubeSchur, kBypassColdL2>(
                args, cBase, base, cnt, pb & 1U, totalChunks, (k > 1U));
        }
        if (k < totalBatches) {
            const bool isB    = (k >= nbA);
            const uint32_t si = isB ? (k - nbA) : k;
            const uint32_t pCnt = isB ? pairCountB : pairCountA;
            const uint32_t off  = si * 2U;
            const uint32_t base = (isB ? pairBeginB : pairBeginA) + off;
            const uint32_t cnt  = (off + 2U <= pCnt) ? 2U : 1U;
            const uint64_t cBase = (isB ? cachePairBaseB : cachePairBaseA) + off;
            DetailCube::CubeFormScoresBatch<SingleQuantFuse, kBypassColdL2>(
                args, cBase, base, cnt, k & 1U, totalChunks, (k > 0U), initUpper0, initUpper1);
        }
    }
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(1);
    if (doFence) {
        IntraCoreFenceV2();
    } else {
        AscendC::PipeBarrier<PIPE_ALL>();
    }

#elif defined(__DAV_C310_VEC__)
    using Traits = PrepKeyTraits<KeyId>;
    if (initTables) {
        DetailVec::InitPersistentTables();
    }

    const uint32_t seqLen   = args->seqLen;
    const uint32_t dtBiasUb = PrepUbMap::kInput + PrepUbMap::kInOffAux + PrepUbMap::kAuxOffDtBias;
    const uint32_t qkHeadA  = headA / args->qkGroup;
    const uint32_t qkHeadB  = headB / args->qkGroup;
    const GateKindV2 gateKind = ResolveGateKindV2<KeyId>(args->mathMode);
    const float defaultAlpha = (gateKind == GateKindV2::BoundedSigmoid)
        ? ((args->logAlpha != 0U) ? -1.0f : 1.0f) : 0.0f;
    float alphaA = defaultAlpha;
    float alphaB = defaultAlpha;
    if (gateKind != GateKindV2::DirectLog) {
        if (args->aLog != 0ULL) {
            const __gm__ float* aPtr = reinterpret_cast<__gm__ const float*>(args->aLog);
            if (gateKind == GateKindV2::BoundedSigmoid) {
                if (args->logAlpha != 0U) {
                    auto tmp = DetailVec::UbT<float>(dtBiasUb, 8U);
                    const float rawA = aPtr[headA];
                    AscendC::Duplicate(tmp, rawA, 8);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Exp(tmp, tmp, 8);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    alphaA = -tmp.GetValue(0U);
                    if (alphaA == 0.0f) { alphaA = -1.17549435e-38f; }
                    if (nbB > 0U) {
                        if (headB == headA) {
                            alphaB = alphaA;
                        } else {
                            const float rawB = aPtr[headB];
                            AscendC::Duplicate(tmp, rawB, 8);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Exp(tmp, tmp, 8);
                            AscendC::PipeBarrier<PIPE_ALL>();
                            alphaB = -tmp.GetValue(0U);
                            if (alphaB == 0.0f) { alphaB = -1.17549435e-38f; }
                        }
                    }
                } else {
                    alphaA = aPtr[headA];
                    if (nbB > 0U) {
                        alphaB = aPtr[headB];
                    }
                }
            } else {
                alphaA = aPtr[headA];
                if (nbB > 0U) {
                    alphaB = aPtr[headB];
                }
            }
        }
        if (args->dtBias != 0ULL) {
            const uint32_t initH = (nbA > 0U) ? headA : headB;
            AscendC::GlobalTensor<float> dtGm;
            dtGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args->dtBias) + static_cast<uint64_t>(initH) * kDim);
            AscendC::DataCopy(DetailVec::UbT<float>(dtBiasUb, kDim), dtGm, kDim);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(5);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(5);
        } else {
            AscendC::Duplicate(DetailVec::UbT<float>(dtBiasUb, kDim), 0.0f, kDim);
            AscendC::PipeBarrier<PIPE_V>();
        }
    }

    uint32_t repairedMask = 0U;
    for (uint32_t k = 0U; k <= totalBatches; ++k) {
        if (k < totalBatches) {
            const bool isB      = (k >= nbA);
            const uint32_t si   = isB ? (k - nbA) : k;
            const uint32_t pCnt = isB ? pairCountB : pairCountA;
            const uint32_t off  = si * 2U;
            const uint32_t base = (isB ? pairBeginB : pairBeginA) + off;
            const uint32_t cnt  = (off + 2U <= pCnt) ? 2U : 1U;
            const uint64_t cBase = (isB ? cachePairBaseB : cachePairBaseA) + off;
            const uint32_t curH  = isB ? headB : headA;
            const uint32_t curQk = isB ? qkHeadB : qkHeadA;
            const float curAlpha = isB ? alphaB : alphaA;

            // Reload dtBias ONLY when transitioning from seg A -> seg B with different head!
            if (gateKind != GateKindV2::DirectLog) {
                if (k == nbA && nbA > 0U && headB != headA && args->dtBias != 0ULL) {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(5);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(5);
                    AscendC::GlobalTensor<float> dtGm;
                    dtGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args->dtBias) + static_cast<uint64_t>(headB) * kDim);
                    AscendC::DataCopy(DetailVec::UbT<float>(dtBiasUb, kDim), dtGm, kDim);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(5);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(5);
                }
            }

            DetailVec::RunAivP0Batch<KeyId, GateFp32, BetaFp32, SingleQuantFuse, BypassRawL2, kBypassColdL2, WriteTrainAux>(
                args, cBase, coreId, lane, curH, curQk, seqLen, totalChunks, curAlpha,
                k & 1U, base, cnt, (k > 0U), (k >= 2U), (k >= 2U), (k >= 2U), repairedMask);
        }
        if (k > 0U) {
            const uint32_t pb    = k - 1U;
            const bool isB       = (pb >= nbA);
            const uint32_t si    = isB ? (pb - nbA) : pb;
            const uint32_t pCnt  = isB ? pairCountB : pairCountA;
            const uint32_t off   = si * 2U;
            const uint32_t base  = (isB ? pairBeginB : pairBeginA) + off;
            const uint32_t cnt   = (off + 2U <= pCnt) ? 2U : 1U;
            const uint64_t cBase = (isB ? cachePairBaseB : cachePairBaseA) + off;
            const uint32_t pH    = isB ? headB : headA;

            const bool prefNext  = (k + 1U < totalBatches);
            const uint32_t nb    = k + 1U;
            const bool nIsB      = (nb >= nbA);
            const uint32_t nSi   = nIsB ? (nb - nbA) : nb;
            const uint32_t nPCnt = nIsB ? pairCountB : pairCountA;
            const uint32_t nOff  = nSi * 2U;
            const uint32_t nBase = (nIsB ? pairBeginB : pairBeginA) + nOff;
            const uint32_t nCnt  = (nOff + 2U <= nPCnt) ? 2U : 1U;
            const uint32_t nH    = nIsB ? headB : headA;
            const uint32_t nQk   = nIsB ? qkHeadB : qkHeadA;

            DetailVec::RunAivP2PostBatch<KeyId, GateFp32, BetaFp32, SingleQuantFuse, BypassRawL2, kBypassColdL2, WriteTrainAux>(
                args, cBase, coreId, lane, pH, nH, nQk, seqLen, totalChunks,
                pb & 1U, base, cnt, (k == totalBatches && totalBatches >= 2U),
                prefNext, nBase, nCnt, repairedMask);
        }
    }
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(2);
    if (totalBatches >= 2U) {
        DetailVec::WaitCubeMte3(PrepFlags::SlotFree((totalBatches - 2U) & 1U));
    }
    DetailVec::WaitCubeMte3(PrepFlags::SlotFree((totalBatches - 1U) & 1U));
    if (doFence) {
        IntraCoreFenceV2();
    } else {
        AscendC::PipeBarrier<PIPE_ALL>();
    }
#else
    (void)args; (void)coreId; (void)lane; (void)headA; (void)pairBeginA; (void)pairCountA; (void)cachePairBaseA;
    (void)headB; (void)pairBeginB; (void)pairCountB; (void)cachePairBaseB; (void)initTables; (void)doFence;
    (void)totalChunks;
#endif
}

template <uint32_t KeyId,
          bool kBypassColdL2,
          bool GateFp32 = false,
          bool BetaFp32 = false,
          bool SingleQuantFuse = (KCP_V2_SINGLE_QUANT_FUSE != 0),
          bool BypassRawL2 = true,
          bool WriteTrainAux = false>
__aicore__ inline __attribute__((always_inline)) void RunPrepTileRangeV2(
    const __gm__ PrepTileArgs* args,
    uint32_t coreId,
    uint32_t lane,
    uint32_t head,
    uint32_t pairBegin,
    uint32_t pairCount,
    uint64_t cachePairBase,
    bool initTables = true,
    bool doFence = true)
{
    RunPrepTileDualRangeV2<KeyId, kBypassColdL2, GateFp32, BetaFp32, SingleQuantFuse, BypassRawL2, WriteTrainAux>(
        args, coreId, lane, head, pairBegin, pairCount, cachePairBase, head, 0U, 0U, 0ULL, initTables, doFence);
}

} // namespace KcpV2
