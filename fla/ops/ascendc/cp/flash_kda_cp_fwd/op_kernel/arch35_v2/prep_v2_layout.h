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
    static constexpr uint32_t kKb1RawBase     = kBatchBase + 2U * kBatchSlotBytes; // 448 KiB (Case A) / 472 KiB (Fuse)
    static constexpr uint32_t kKb1RawBytes    = SingleQuantFuse ? 0U : (2U * 2U * 8U * kKiB); // 32 KiB disjoint unscaled K_beta1 (Case A)
    static constexpr uint32_t kEnd            = kKb1RawBase + kKb1RawBytes;        // 480 KiB (Case A) / 472 KiB (Fuse)

    static_assert(!SingleQuantFuse || kEnd == 472U * 1024U, "Full-duplex Fuse L1 must be 472 KiB");
    static_assert(SingleQuantFuse || kEnd == 480U * 1024U, "Full-duplex Case A L1 must be 480 KiB");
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

} // namespace KcpV2
