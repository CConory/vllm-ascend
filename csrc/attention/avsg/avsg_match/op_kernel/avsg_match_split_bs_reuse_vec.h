/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details.
 */

/*!
 * \file avsg_match_split_bs_reuse_vec.h
 * \brief
 */
#ifndef AVSG_MATCH_SPLIT_BS_REUSE_VEC_H
#define AVSG_MATCH_SPLIT_BS_REUSE_VEC_H

#include "kernel_operator.h"
#include <cstdint>

namespace AvsgMatchNs {
using namespace AscendC;

constexpr int32_t SORT_ELEMENTS_PER_REPEAT = 32;
constexpr int32_t BITMAP_WORD_SHIFT = 5;
constexpr uint32_t BITMAP_WORD_BITS = 1U << BITMAP_WORD_SHIFT;
constexpr int32_t INVALID_SLOT = -1;
constexpr int32_t UB_BLOCK_ALIGN_BYTES = 32;

template <typename U>
__aicore__ inline U CeilAlign(U a, U b)
{
    return (a + b - 1) / b * b;
}

// ============================================================
// TempBufferCursor: UB ��ʱ������������
// ============================================================
struct TempBufferCursor {
    LocalTensor<int32_t> buf;
    int64_t remainingBytes;

    __aicore__ inline TempBufferCursor(LocalTensor<int32_t> buffer, int64_t bytes)
        : buf(buffer), remainingBytes(bytes) {}

    // Allocate count elements with 32-byte UB alignment.
    template<typename T>
    __aicore__ inline LocalTensor<T> Alloc(int64_t count) {
        int64_t bytes = count * sizeof(T);
        bytes = CeilAlign(bytes, static_cast<int64_t>(UB_BLOCK_ALIGN_BYTES));
        ASSERT_MSG(bytes <= remainingBytes,
                   "TempBufferCursor: insufficient bytes, need %ld, have %ld \n",
                   bytes, remainingBytes);
        auto allocated = buf.template ReinterpretCast<T>();
        Advance(bytes);
        return allocated;
    }

    // �������գ��Ӻ����ɰ�ȫ�޸ģ���Ӱ��ԭ cursor
    __aicore__ inline TempBufferCursor Fork() const {
        return TempBufferCursor(buf, remainingBytes);
    }

    // Reuse scratch at the current cursor without advancing it.
    __aicore__ inline LocalTensor<int32_t>& Current() { return buf; }
    __aicore__ inline const LocalTensor<int32_t>& Current() const { return buf; }

private:
    __aicore__ inline void Advance(int64_t bytes) {
        // ���϶��뵽 int32 �߽磬��֤���������ַ����
        int64_t alignedBytes = (bytes + sizeof(int32_t) - 1) / sizeof(int32_t) * sizeof(int32_t);
        buf = buf[alignedBytes / sizeof(int32_t)];
        remainingBytes -= alignedBytes;
    }
};

class AvsgMatchSplitBsReuseVec
{
public:
    __aicore__ inline AvsgMatchSplitBsReuseVec(TPipe* pipe, const AvsgMatchTilingData* tiling)
        : pipe_(pipe), tiling_(tiling)
    {}

    __aicore__ inline void Init(
        GM_ADDR selection_kv_block_table, GM_ADDR selection_kv_block_status, GM_ADDR selection_topk_indices,
        GM_ADDR full_kv_block_table, GM_ADDR full_kv_actual_seq, GM_ADDR full_q_actual_seq,
        GM_ADDR selection_kv_actual_seq, GM_ADDR stage_two_copy_mapping, GM_ADDR stage_two_copy_count, GM_ADDR resident_table)
    {

        blkIdx_ = GetBlockIdx();
        if (sharded_) blkIdx_ /= lanes_;
        if (blkIdx_ >= tiling_->stageOneUsedCoreNum) {
            return;
        }

        if (useResident_) {
            residentGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(resident_table));
        }
        // stage1
        stageOneLoopNum_ = (blkIdx_ == tiling_->stageOneUsedCoreNum - 1) ? tiling_->stageOneTailCoreBsLoopNum : tiling_->stageOneMainCoreBsLoopNum;

        // Apply Local Buff
        selTopKIdxUb_ = CeilAlign(
            static_cast<int64_t>(tiling_->topk * sizeof(int32_t)),
            static_cast<int64_t>(UB_BLOCK_ALIGN_BYTES));
        pipe_->InitBuffer(selTopKIdxQue_, 1, selTopKIdxUb_);

        selKvActSeqUb_ = CeilAlign(static_cast<int64_t>(stageOneLoopNum_ * sizeof(int32_t)), static_cast<int64_t>(UB_BLOCK_ALIGN_BYTES));
        // One batch of status: [statesize, 2] int32 words.
        selBlockStatUb_ = CeilAlign(
            static_cast<int64_t>(tiling_->statesize * sizeof(uint64_t)),
            static_cast<int64_t>(UB_BLOCK_ALIGN_BYTES));
        offsetOutputUb_ = CeilAlign(
            static_cast<int64_t>(tiling_->topk  * sizeof(uint64_t)),
            static_cast<int64_t>(UB_BLOCK_ALIGN_BYTES));

        int64_t totalUb = CeilAlign(static_cast<int64_t> (tiling_->ubSize - UB_BLOCK_ALIGN_BYTES), static_cast<int64_t>(UB_BLOCK_ALIGN_BYTES));
        tmpbuffUb_ = CeilAlign(static_cast<int64_t>(totalUb - selTopKIdxUb_ - selKvActSeqUb_), static_cast<int64_t>(UB_BLOCK_ALIGN_BYTES)); // Bytes

        pipe_->InitBuffer(workBuf_, selKvActSeqUb_ + tmpbuffUb_); // Per-core sequence output followed by reusable status and scratch buffers.

        // For GM_Address
        // [batchsize, statesize * 2], initialized to -1 for an empty cache.
        selKvBlockStatusGm_.SetGlobalBuffer(
            (__gm__ int32_t*)selection_kv_block_status + blkIdx_ * tiling_->stageOneMainCoreBsLoopNum * tiling_->statesize * HASH_ENTRY_FIELDS);
        // [batchsize, seq, headnum, topk] token����=groupid * selection_topk_block_size
        selTopKIndicesGm_.SetGlobalBuffer((__gm__ int32_t*)selection_topk_indices);

        // [batchsize] ÿ��batchʵ�ʵ�seq����
        fullKvActualSeqGm_.SetGlobalBuffer((__gm__ int32_t*)full_kv_actual_seq + blkIdx_ * tiling_->stageOneMainCoreBsLoopNum);
        // [batchsize] Cumulative query lengths (TND batch boundaries).
        fullQActualSeqGm_.SetGlobalBuffer((__gm__ int32_t*)full_q_actual_seq);

        // [batchsize] Reused token counts accumulated across queries.
        selKvActualSeqGm_.SetGlobalBuffer((__gm__ int32_t*)selection_kv_actual_seq + blkIdx_ * tiling_->stageOneMainCoreBsLoopNum);
        // [query_token, head, aligned_topk, 2], each valid entry is {src_token, dst_token}.
        stageOneCopyMappingGM_.SetGlobalBuffer((__gm__ int32_t*)stage_two_copy_mapping);
        // [query_token, head], only the active prefix selected by full_q_actual_seq is consumed.
        mismatchNumArrayGm_.SetGlobalBuffer((__gm__ int32_t*)stage_two_copy_count);

        selKvBlockTableGm_.SetGlobalBuffer((__gm__ int32_t*)selection_kv_block_table);
        fullKvBlockTableGm_.SetGlobalBuffer((__gm__ int32_t*)full_kv_block_table);
    }

    __aicore__ inline void Process()
    {
        if (blkIdx_ >= tiling_->stageOneUsedCoreNum) {
            return;
        }

        StageOne();
    }

private:
    // A slot holds a tagged token and two 16-bit links. Bucket zero stores the eviction cursor.
    static constexpr int POOL = 8192, PIN_NEXT = 0x2000, POOLED = 0x4000, HOT_HIT = 1 << 24;
    static constexpr uint32_t MIX = 0x85ebca77U;

    // Resolve vector hits in place. Return only this shard's remaining positions and token IDs.
    __aicore__ inline uint64_t ProbeShard(TempBufferCursor work, LocalTensor<int32_t> state, LocalTensor<int32_t> ids,
        LocalTensor<int32_t> out, LocalTensor<uint8_t> mask, LocalTensor<int32_t> positions, LocalTensor<int32_t> keys,
        int shard, int size)
    {
        const int k = tiling_->topk, offset = Std::max(0, shard) * size;
        const bool multi = parts_ > 1 && shard >= 0;
        auto owned = work.Alloc<uint8_t>(k / 8), other = work.Alloc<uint8_t>(k / 8), hit = work.Alloc<uint8_t>(k / 8);
        auto selected = out.ReinterpretCast<float>();
        auto tmp = other.ReinterpretCast<uint16_t>(), hits = hit.ReinterpretCast<uint16_t>();
        AscendC::Muls(keys, ids, int32_t(MIX), k);
        PipeBarrier<PIPE_V>();
        auto bits = keys.ReinterpretCast<uint32_t>();
        if (multi) {
            auto part = positions.ReinterpretCast<uint32_t>();
            AscendC::ShiftRight(part, bits, uint32_t(__builtin_clz(parts_ - 1)), k);
            CompareEq(owned, positions, shard, k);
            KeepHot(owned, mask);
        }
        AscendC::ShiftRight(bits, bits, 17U, k);
        BitwiseModPowerOfTwo(keys, size, TempBufferCursor(out, selTopKIdxUb_), k);
        AscendC::Maxs(keys, keys, 1, k);
        PipeBarrier<PIPE_V>();
        for (int depth = 0; depth < MAX_PROBE_RETRIES; ++depth) {
            GatherRecordIndexFromHash(positions, depth ? out : keys, state,
                TempBufferCursor(depth ? keys : out, selTopKIdxUb_), k);
            if (depth) {
                AscendC::ShiftRight(positions, positions, 16, k);
                PipeBarrier<PIPE_V>();
                AscendC::Select(selected, hit, selected, positions.ReinterpretCast<float>(),
                    SELMODE::VSEL_TENSOR_TENSOR_MODE, k);
            } else AscendC::Adds(out, positions, 0, k);
            BitwiseModPowerOfTwo(out, size, TempBufferCursor(keys, selTopKIdxUb_), k);
            GatherPackedTokenFromHash(keys, out, state, TempBufferCursor(positions, selTopKIdxUb_), k);
            StripRecord(positions, keys, k);
            CompareEq(hit, positions, ids, k);
        }
        KeepHot(hit, mask);
        AscendC::Not(tmp, hits, k / 16);
        PipeBarrier<PIPE_V>();
        auto candidates = multi ? owned : mask[maskStride_];
        AscendC::And(owned.ReinterpretCast<uint16_t>(), tmp, candidates.ReinterpretCast<uint16_t>(), k / 16);
        PipeBarrier<PIPE_V>();
        ExtractRecord(positions, keys, k);
        CompareNe(other, positions, 2, k);
        AscendC::And(tmp, tmp, hits, k / 16);
        PipeBarrier<PIPE_V>();
        uint64_t count = 0;
        GatherByBitMask(positions, other, out, count, k);
        AscendC::Muls(positions, positions, int32_t(HASH_ENTRY_FIELDS), k);
        GatherByBitMask(keys, other, ids, count, k);
        AscendC::Adds(keys, keys, 2 << RECORD_SHIFT_BITS, k);
        Scatter(keys, positions, state, count);
        AscendC::Adds(out, out, offset + HOT_HIT, k);
        PipeBarrier<PIPE_V>();
        AscendC::Select(selected, hit, selected, __builtin_bit_cast(float, INVALID_SLOT),
            SELMODE::VSEL_TENSOR_SCALAR_MODE, k);
        PipeBarrier<PIPE_V>();
        AscendC::CreateVecIndex(keys, 0, k);
        PipeBarrier<PIPE_V>();
        GatherByBitMask(positions, owned, keys, count, k);
        GatherByBitMask(keys, owned, ids, count, k);
        return count;
    }

    // Try cold slots first. Under pressure pin all query hits before reuse. A full shard requests a pooled retry.
    __aicore__ inline void MatchShard(TempBufferCursor work, int64_t row, int shard, int begin, int n,
        int first, LocalTensor<uint8_t> masks, LocalTensor<int32_t> hotCounts)
    {
        const int k = tiling_->topk, size = shard < 0 ? POOL : tiling_->statesize, offset = Std::max(0, shard) * size;
        const bool multi = parts_ > 1 && shard >= 0;
        auto base = selKvBlockStatusGm_[2 * (row + offset)];
        auto input = work.Alloc<int32_t>(n * pageRowStride_);
        auto state = work.Alloc<int32_t>(2 * size);
        auto* tags = reinterpret_cast<__ubuf__ int32_t*>(state.GetPhyAddr());
        auto* links = reinterpret_cast<__ubuf__ int16_t*>(tags + 1);
        auto bucket = [=](int token) __aicore__ { return 4 * Std::max(1, int(((token * MIX) >> 17) & (size - 1))); };
        auto find = [=](int token) __aicore__ {
            int p = bucket(token);
            while (links[p] >= 0 && (tags[2 * links[p]] & HASH_INDEX_MASK) != token) p = 4 * links[p] + 1;
            return p;
        };
        auto decay = work.Fork();  // State decay and probing reuse the same scratch.
        auto rows = work.Alloc<int32_t>(n * k), positions = work.Alloc<int32_t>(k), keys = work.Alloc<int32_t>(k);
        bool hasHot = false;
        for (int pin = 0; pin <= 1; ++pin) {
            if (shard == -2) AscendC::Duplicate(state, INVALID_SLOT, 2 * size);
            else DataCopy(state, base, 2 * size);
            PipeBarrier<PIPE_ALL>();
            int cursor = links[0] & (size - 1), limit = cursor + size;
            pin |= links[0] >= 0 && (links[0] & PIN_NEXT);
            SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
            DecrementRecordCounters(state, decay, 1, size);
            for (int r = -pin * n; r < n; ++r) {
                int q = r < 0 ? r + n : r;
                auto out = rows[q * k];
                if (!hotCounts.GetValue(q)) {
                    AscendC::Duplicate(out, INVALID_SLOT, k);
                    continue;
                }
                hasHot = true;
                if (!pageRowStride_) CopyInTopKIndices(begin + q);
                auto ids = pageRowStride_ ? input[(n - q - 1) * k] : selTopKIdxQue_.DeQue<int32_t>();
                auto mask = masks[q * 2 * maskStride_];
                auto count = ProbeShard(work, state, ids, out, mask, positions, keys, shard, size);
                if (!pageRowStride_) selTopKIdxQue_.FreeTensor(ids);
                SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
                for (int j = 0; j < int(count); ++j) {
                    const int index = positions.GetValue(j), token = keys.GetValue(j);
                    int slot = links[find(token)], flag = slot < 0 ? 0 : HOT_HIT;
                    if (slot < 0) {
                        if (r < 0) continue;
                        while (cursor < limit && (tags[2 * (cursor & (size - 1))] >> RECORD_SHIFT_BITS) > pin) ++cursor;
                        if (cursor >= limit) { ++cursor; break; }
                        slot = cursor++ & (size - 1);
                        int old = tags[2 * slot] & HASH_INDEX_MASK;
                        if (old != HASH_INDEX_MASK) links[find(old)] = links[4 * slot + 1];
                        int head = bucket(token);
                        links[4 * slot + 1] = links[head];
                        links[head] = slot;
                    }
                    tags[2 * slot] = token | (2 << RECORD_SHIFT_BITS);
                    out.SetValue(index, slot + offset + flag);
                }
                PipeBarrier<PIPE_ALL>();
            }
            if (cursor > limit && !pin) continue;
            if (cursor > limit) { rows.SetValue(0, INT32_MAX); break; }
            SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
            links[0] = (cursor & (size - 1)) | (shard < 0 ? POOLED : 0)
                | (pin && cursor > limit - size / 2 ? PIN_NEXT : 0);
            for (int t = first + 1; t < first + n; ++t) {
                int p = find(t), slot = links[p];
                if (slot < 0) continue;
                tags[2 * slot] = INVALID_SLOT;
                links[p] = links[4 * slot + 1];
            }
            PipeBarrier<PIPE_ALL>();
            DataCopy(base, state, 2 * size);
            break;
        }
        PipeBarrier<PIPE_ALL>();
        if (!hasHot) return;  // Tail invalidation above still runs for a fully Resident step.
        if (multi) SetAtomicMax<int32_t>();
        const uint16_t blocks = k * sizeof(int32_t) / UB_BLOCK_ALIGN_BYTES;
        DataCopy(stageOneCopyMappingGM_[2LL * begin * k], rows, DataCopyParams{uint16_t(n), blocks, 0, blocks});
        if (multi) SetAtomicNone();
        PipeBarrier<PIPE_ALL>();
    }

    template <HardEvent event>
    __aicore__ inline void SetWaitFlag(HardEvent evt)
    {
        event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(evt));
        SetFlag<event>(eventId);
        WaitFlag<event>(eventId);
    }

    // ============================================================
    // ��ϣ���ֶη�����
    // ============================================================
    // word0: signed record[31:24] | unsigned tokenId[23:0].
    // word1: fingerprint | cacheSlot; independent of the cache record.
    // Token 0xFFFFFF is the invalid sentinel; decode it back to -1.
    __aicore__ inline void ExtractRecord(LocalTensor<int32_t>& dst,
        LocalTensor<int32_t>& packedIdx, int32_t nums)
    {
        AscendC::ShiftRight(dst, packedIdx, RECORD_SHIFT_BITS, nums);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void StripRecord(LocalTensor<int32_t>& dst,
        LocalTensor<int32_t>& packedIdx, int32_t nums)
    {
        AscendC::ShiftLeft(dst, packedIdx, RECORD_BIT_WIDTH, nums);
        AscendC::PipeBarrier<PIPE_V>();
        LocalTensor<uint32_t> tmp = dst.template ReinterpretCast<uint32_t>();
        AscendC::ShiftRight(tmp, tmp, static_cast<uint32_t>(RECORD_BIT_WIDTH), nums);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void PackEntry(LocalTensor<int32_t>& index,
        LocalTensor<int32_t>& record, int32_t nums)
    {
        AscendC::ShiftLeft(record, record, RECORD_SHIFT_BITS, nums);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Or(index.template ReinterpretCast<uint16_t>(),
            index.template ReinterpretCast<uint16_t>(),
            record.template ReinterpretCast<uint16_t>(),
            nums * sizeof(int32_t) / sizeof(uint16_t));
        AscendC::PipeBarrier<PIPE_V>();
    }

    // ============================================================
    // ģ����
    // ============================================================

    // ʸ������ �� TempBufferCursor ��� �� PIPE_V
    __aicore__ inline void BitwiseModPowerOfTwo(LocalTensor<int32_t>& vector,
        int32_t modValue, TempBufferCursor cursor, int32_t nums)
    {
        LocalTensor<int32_t> modMaskLocal = cursor.Alloc<int32_t>(nums);
        AscendC::Duplicate(modMaskLocal, static_cast<int32_t>(modValue - 1), nums);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::And(vector.template ReinterpretCast<uint16_t>(),
            vector.template ReinterpretCast<uint16_t>(),
            modMaskLocal.template ReinterpretCast<uint16_t>(),
            nums * sizeof(int32_t) / sizeof(uint16_t));
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ExtractTopkIndex(LocalTensor<int32_t>& dst,
        LocalTensor<int32_t>& packedIdx, TempBufferCursor cursor, int32_t nums)
    {
        LocalTensor<int32_t> sign = cursor.Alloc<int32_t>(nums);
        LocalTensor<int32_t> stateMask = cursor.Alloc<int32_t>(nums);
        AscendC::Duplicate(
            stateMask, static_cast<int32_t>(tiling_->statesize - 1), nums);
        AscendC::PipeBarrier<PIPE_V>();
        StripRecord(dst, packedIdx, nums);
        AscendC::ShiftRight(sign, dst, 31, nums);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::And(dst.template ReinterpretCast<uint16_t>(),
            dst.template ReinterpretCast<uint16_t>(),
            stateMask.template ReinterpretCast<uint16_t>(),
            nums * sizeof(int32_t) / sizeof(uint16_t));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Or(dst.template ReinterpretCast<uint16_t>(),
            dst.template ReinterpretCast<uint16_t>(),
            sign.template ReinterpretCast<uint16_t>(),
            nums * sizeof(int32_t) / sizeof(uint16_t));
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ComputeFingerprintFromTopkId(
        LocalTensor<int32_t>& result, LocalTensor<int32_t>& topkId,
        TempBufferCursor cursor, bool copyInput, int32_t nums)
    {
        if (copyInput) {
            AscendC::Adds(result, topkId, 0, nums);
            AscendC::PipeBarrier<PIPE_V>();
        }
        int32_t fingerprintMod = HASH_INDEX_SIGN_BIT / tiling_->statesize;
        BitwiseModPowerOfTwo(result, fingerprintMod, cursor.Fork(), nums);
        AscendC::Muls(result, result,
            static_cast<int32_t>(tiling_->statesize), nums);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void EncodeFingerprintIntoPackedIndex(
        LocalTensor<int32_t>& packedIdx, LocalTensor<int32_t>& topkId,
        TempBufferCursor cursor, int32_t nums)
    {
        LocalTensor<int32_t> fingerprint = cursor.Alloc<int32_t>(nums);
        ComputeFingerprintFromTopkId(
            fingerprint, topkId, cursor.Fork(), true, nums);
        AscendC::Or(packedIdx.template ReinterpretCast<uint16_t>(),
            packedIdx.template ReinterpretCast<uint16_t>(),
            fingerprint.template ReinterpretCast<uint16_t>(),
            nums * sizeof(int32_t) / sizeof(uint16_t));
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ExtractStoredFingerprint(
        LocalTensor<int32_t>& fingerprint, LocalTensor<int32_t>& packedEntry,
        TempBufferCursor cursor, int32_t nums)
    {
        LocalTensor<int32_t> slotPart = cursor.Alloc<int32_t>(nums);
        StripRecord(fingerprint, packedEntry, nums);
        AscendC::Adds(slotPart, fingerprint, 0, nums);
        AscendC::PipeBarrier<PIPE_V>();
        BitwiseModPowerOfTwo(slotPart, tiling_->statesize, cursor.Fork(), nums);
        AscendC::Sub(fingerprint, fingerprint, slotPart, nums);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void GetOutdatedMask(LocalTensor<uint8_t>& outdatedMask,
        LocalTensor<int32_t>& packedEntry,
        LocalTensor<int32_t>& hashMapping, TempBufferCursor cursor, int32_t nums)
    {
        LocalTensor<int32_t> storedFingerprint = cursor.Alloc<int32_t>(nums);
        LocalTensor<int32_t> expectedFingerprint = cursor.Alloc<int32_t>(nums);

        ExtractStoredFingerprint(
            storedFingerprint, packedEntry, cursor.Fork(), nums);

        ExtractTopkIndex(
            expectedFingerprint, packedEntry, cursor.Fork(), nums);
        GatherRecordIdFromHash(expectedFingerprint, expectedFingerprint, hashMapping, cursor.Fork(), nums);
        ComputeFingerprintFromTopkId(expectedFingerprint, expectedFingerprint,
            cursor.Fork(), false, nums);
        CompareNe(outdatedMask, storedFingerprint, expectedFingerprint, nums);
    }

    // ============================================================
    // ��ϣλ�ü���
    // ============================================================

    __aicore__ inline void ComputeHashPosition(LocalTensor<int32_t>& hashId,
        LocalTensor<int32_t>& topkId, TempBufferCursor cursor, int32_t nums)
    {
        AscendC::Muls(hashId, topkId, HASH_PRIME_MULTIPLIER, nums);
        AscendC::PipeBarrier<PIPE_V>();
        BitwiseModPowerOfTwo(hashId, tiling_->statesize, cursor.Fork(), nums);
    }

    // ============================================================
    // ��ϣ��������
    // ============================================================

    __aicore__ inline void ComputeHashStride(LocalTensor<int32_t>& stride,
        LocalTensor<int32_t>& topkId, TempBufferCursor cursor, int32_t nums)
    {
        AscendC::Muls(stride, topkId, HASH_STRIDE_MULTIPLIER, nums);
        AscendC::PipeBarrier<PIPE_V>();
        BitwiseModPowerOfTwo(stride, tiling_->statesize, cursor.Fork(), nums);
        // Clear the lowest bit of the masked hash stride.
        AscendC::ShiftRight(stride.template ReinterpretCast<uint32_t>(),
            stride.template ReinterpretCast<uint32_t>(), static_cast<uint32_t>(1), nums);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ShiftLeft(stride.template ReinterpretCast<uint32_t>(),
            stride.template ReinterpretCast<uint32_t>(), static_cast<uint32_t>(1), nums);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(stride, stride, 1, nums);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline int64_t GetActualQSeqLen(int64_t bsIdx)
    {
        return fullQActualSeqGm_.GetValue(bsIdx);
    }

    __aicore__ inline void CopyInTopKIndices(int64_t globalOffset)
    {
        int64_t gmOffset = globalOffset * tiling_->topk;
        LocalTensor<int32_t> selTopKIdxLocal = selTopKIdxQue_.AllocTensor<int32_t>();
        DataCopyPadExtParams<int32_t> dataCopyPadParams{false, 0, 0, 0};
        DataCopyExtParams dataCopyParams{
            static_cast<uint16_t>(1), static_cast<uint32_t>(tiling_->topk * sizeof(int32_t)), 0, 0, 0};
        DataCopyPad(selTopKIdxLocal, selTopKIndicesGm_[gmOffset], dataCopyParams, dataCopyPadParams);
        selTopKIdxQue_.EnQue(selTopKIdxLocal);
    }

    __aicore__ inline void CopyInBlockStatus(int64_t loopIdx, LocalTensor<int32_t>& selBlockStatLocal)
    {
        SetWaitFlag<HardEvent::V_MTE2>(HardEvent::V_MTE2);
        DataCopyPadExtParams<int32_t> dataCopyPadParams{false, 0, 0, 0};
        DataCopyExtParams dataCopyParamsSt{
            static_cast<uint16_t>(1), static_cast<uint32_t>(selBlockStatUb_), 0, 0, 0};
        DataCopyPad(selBlockStatLocal, selKvBlockStatusGm_[loopIdx * selBlockStatUb_/sizeof(int32_t)], dataCopyParamsSt, dataCopyPadParams);
        SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);
    }

    __aicore__ inline void LoadBlockTables(TempBufferCursor& cursor, int32_t globalBatchId,
                                           LocalTensor<int32_t>& localFullBlkTable,
                                           LocalTensor<int32_t>& localSelBlkTable, int32_t kvLen)
    {
        int64_t fullBlkTableSize = CeilAlign(tiling_->fullMaxBlockNum, static_cast<int64_t>(UB_BLOCK_ALIGN_BYTES));
        int64_t selBlkTableSize = CeilAlign(tiling_->selMaxBlockNum, static_cast<int64_t>(UB_BLOCK_ALIGN_BYTES));
        localFullBlkTable = cursor.Alloc<int32_t>(fullBlkTableSize);
        if (useResident_) {
            residentCols_ = Std::min(tiling_->residentMaxBlockNum,
                (kvLen + tiling_->fullKvBlockSize - 1) >> tiling_->fullKvBlockSizeLog2);
            selBlkTableSize = residentBase_ + residentCols_ + 1;
        }
        localSelBlkTable = cursor.Alloc<int32_t>(selBlkTableSize);

        SetWaitFlag<HardEvent::V_MTE2>(HardEvent::V_MTE2);
        DataCopyPadExtParams<int32_t> padParams{false, 0, 0, 0};
        DataCopyExtParams fullCopyParams{
            static_cast<uint16_t>(1),
            static_cast<uint32_t>(tiling_->fullMaxBlockNum * sizeof(int32_t)),
            0, 0, 0};
        DataCopyPad(localFullBlkTable,
                    fullKvBlockTableGm_[globalBatchId * tiling_->fullMaxBlockNum],
                    fullCopyParams, padParams);
        DataCopyExtParams selCopyParams{
            static_cast<uint16_t>(1),
            static_cast<uint32_t>(tiling_->selMaxBlockNum * sizeof(int32_t)),
            0, 0, 0};
        DataCopyPad(localSelBlkTable,
                    selKvBlockTableGm_[globalBatchId * tiling_->selMaxBlockNum],
                    selCopyParams, padParams);
        if (useResident_) {
            selCopyParams.blockLen = residentCols_ * sizeof(int32_t);
            DataCopyPad(localSelBlkTable[residentBase_],
                residentGm_[globalBatchId * tiling_->residentMaxBlockNum], selCopyParams, padParams);
            SetWaitFlag<HardEvent::MTE2_S>(HardEvent::MTE2_S);
            localSelBlkTable.SetValue(residentBase_ + residentCols_, 0); // Absent page for a short Resident table.
            SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
            return;
        }
        SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);
    }

    __aicore__ inline void GatherRecordIndexFromHash(LocalTensor<int32_t>& hashRecordIdx, LocalTensor<int32_t>& hashIdx, LocalTensor<int32_t>& hashMapping, TempBufferCursor cursor, int32_t nums){

        // [idx* 2 + 1]
        LocalTensor<int32_t> topkidindices = cursor.Alloc<int32_t>(nums);

        // hashIdx: >0, byte offset = hashIdx * 8 + 4 (entry stride=8B, record_index at +4)
        AscendC::Maxs(topkidindices, hashIdx, 0, nums);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(topkidindices, topkidindices, static_cast<int32_t>(HASH_ENTRY_FIELDS * sizeof(int32_t)), nums);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(topkidindices, topkidindices, static_cast<int32_t>(sizeof(int32_t)), nums);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Gather(hashRecordIdx, hashMapping, topkidindices.template ReinterpretCast<uint32_t>(), (uint32_t)0, nums);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void GatherPackedTokenFromHash(LocalTensor<int32_t>& hashRecordId, LocalTensor<int32_t>& hashIdx, LocalTensor<int32_t>& hashMapping, TempBufferCursor cursor, int32_t nums){

        LocalTensor<int32_t> topkidindices = cursor.Alloc<int32_t>(nums);
        AscendC::Maxs(topkidindices, hashIdx, 0, nums);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(topkidindices, topkidindices, static_cast<int32_t> (HASH_ENTRY_FIELDS * sizeof(int32_t)), nums);
        AscendC::PipeBarrier<PIPE_V>(); // ƫ�Ƶĵ�λΪBytes, ÿ��Ԫ��ռ4��Byte,���ó�4
        AscendC::Gather(hashRecordId, hashMapping, topkidindices.template ReinterpretCast<uint32_t>(), (uint32_t)0, nums);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void DecodeTokenId(LocalTensor<int32_t>& dst,
        LocalTensor<int32_t>& packedToken, int32_t nums)
    {
        // ((low24 + 1) & 0xFFFFFF) - 1 preserves unsigned token IDs
        // and maps the reserved 0xFFFFFF code to -1 without scalar work.
        StripRecord(dst, packedToken, nums);
        AscendC::Adds(dst, dst, 1, nums);
        AscendC::PipeBarrier<PIPE_V>();
        StripRecord(dst, dst, nums);
        AscendC::Adds(dst, dst, -1, nums);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void GatherRecordIdFromHash(LocalTensor<int32_t>& tokenId,
        LocalTensor<int32_t>& slot, LocalTensor<int32_t>& table,
        TempBufferCursor cursor, int32_t nums)
    {
        GatherPackedTokenFromHash(tokenId, slot, table, cursor, nums);
        DecodeTokenId(tokenId, tokenId, nums);
    }

    __aicore__ inline void CompareEq(LocalTensor<uint8_t>& result, LocalTensor<int32_t>& hashRecordId, LocalTensor<int32_t>& selTopKIdxLocal, int32_t nums){
        AscendC::Duplicate(result.template ReinterpretCast<int32_t>(), 0, nums/AscendC::AscendCUtils::GetBitSize(sizeof(int32_t)));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Compare(result, hashRecordId, selTopKIdxLocal, AscendC::CMPMODE::EQ, nums);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CompareNe(LocalTensor<uint8_t>& result, LocalTensor<int32_t>& hashRecordId, LocalTensor<int32_t>& selTopKIdxLocal, int32_t nums){
        CompareEq(result, hashRecordId, selTopKIdxLocal, nums);
        AscendC::Not(result.template ReinterpretCast<uint16_t>(), result.template ReinterpretCast<uint16_t>(), nums/AscendC::AscendCUtils::GetBitSize(sizeof(uint16_t)));
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CompareEq(LocalTensor<uint8_t>& result, LocalTensor<int32_t>& hashRecordId, int32_t src1Scalar, int32_t nums){
        AscendC::Duplicate(result.template ReinterpretCast<int32_t>(), 0, nums/AscendC::AscendCUtils::GetBitSize(sizeof(int32_t)));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::CompareScalar(result, hashRecordId, src1Scalar, AscendC::CMPMODE::EQ, nums);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CompareNe(LocalTensor<uint8_t>& result, LocalTensor<int32_t>& hashRecordId, int32_t src1Scalar, int32_t nums){
        CompareEq(result, hashRecordId, src1Scalar, nums);
        AscendC::Not(result.template ReinterpretCast<uint16_t>(), result.template ReinterpretCast<uint16_t>(), nums/AscendC::AscendCUtils::GetBitSize(sizeof(uint16_t)));
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void isNegative(LocalTensor<uint8_t>& result, LocalTensor<int32_t>& value, TempBufferCursor cursor, bool reuseBuf, int32_t nums){
        LocalTensor<int32_t> vector = cursor.Alloc<int32_t>(nums);
        LocalTensor<int32_t> src = reuseBuf? value : cursor.Alloc<int32_t>(nums);
        AscendC::ShiftRight(src, value, (AscendC::AscendCUtils::GetBitSize(sizeof(int32_t)) - 1), nums);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Duplicate(vector, INVALID_SLOT, nums);
        AscendC::PipeBarrier<PIPE_V>();
        CompareEq(result, src, vector, nums);
        AscendC::PipeBarrier<PIPE_V>();
    }

    struct HashMaskType {
        bool match;
        bool empty;
    };

    __aicore__ inline void ComputeHashMatchMask(LocalTensor<uint8_t> result, LocalTensor<int32_t>& hashIdx, LocalTensor<int32_t>& hashMapping, LocalTensor<int32_t>& selTopKIdxLocal, TempBufferCursor cursor, int32_t nums){
        LocalTensor<int32_t> hashRecordId = cursor.Alloc<int32_t>(nums);
        LocalTensor<int32_t> gatherResult = cursor.Alloc<int32_t>(nums);
        AscendC::Duplicate(hashRecordId, INVALID_SLOT, nums);
        AscendC::Duplicate(gatherResult, INVALID_SLOT, nums);
        AscendC::PipeBarrier<PIPE_V>();

        GatherRecordIndexFromHash(hashRecordId, hashIdx, hashMapping, cursor.Fork(), nums);
        ExtractTopkIndex(
            hashRecordId, hashRecordId, cursor.Fork(), nums);
        CompareNe(result, hashRecordId, gatherResult, nums);

        LocalTensor<uint8_t> mask = cursor.Alloc<uint8_t>(nums);
        GatherRecordIdFromHash(hashRecordId, hashRecordId, hashMapping, cursor.Fork(), nums);
        CompareEq(mask, hashRecordId, selTopKIdxLocal, nums);

        // Combine the valid-slot mask with the token-match mask.
        AscendC::And(result.template ReinterpretCast<uint16_t>(), result.template ReinterpretCast<uint16_t>(), mask.template ReinterpretCast<uint16_t>(), nums / AscendC::AscendCUtils::GetBitSize(sizeof(uint16_t)));
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ComputeHashEmptyMask(LocalTensor<uint8_t> result, LocalTensor<int32_t>& hashIdx, LocalTensor<int32_t>& hashMapping, TempBufferCursor cursor, int32_t nums){
        LocalTensor<int32_t> recordLocal = cursor.Alloc<int32_t>(nums);
        GatherRecordIndexFromHash(recordLocal, hashIdx, hashMapping, cursor.Fork(), nums);

        LocalTensor<uint8_t> mask = cursor.Alloc<uint8_t>(nums);

        GetOutdatedMask(result, recordLocal, hashMapping, cursor.Fork(), nums);

        ExtractTopkIndex(recordLocal, recordLocal, cursor.Fork(), nums);
        isNegative(mask, recordLocal, cursor.Fork(), false, nums); // Index �Ƿ�С��0�� С��0ҲΪ�գ�
        AscendC::Or(result.template ReinterpretCast<uint16_t>(), result.template ReinterpretCast<uint16_t>(), mask.template ReinterpretCast<uint16_t>(), nums / AscendC::AscendCUtils::GetBitSize(sizeof(uint16_t)));
        AscendC::PipeBarrier<PIPE_V>();

        GatherPackedTokenFromHash(recordLocal, recordLocal, hashMapping, cursor.Fork(), nums); // Cache lifetime is in word0.
        ExtractRecord(recordLocal, recordLocal, nums);
        isNegative(mask, recordLocal, cursor.Fork(), false, nums);
        AscendC::Or(result.template ReinterpretCast<uint16_t>(), result.template ReinterpretCast<uint16_t>(), mask.template ReinterpretCast<uint16_t>(), nums / AscendC::AscendCUtils::GetBitSize(sizeof(uint16_t)));
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void IgnoreInvalidTopk(LocalTensor<uint8_t> result, LocalTensor<int32_t>& selTopKIdxLocal, TempBufferCursor cursor, int32_t nums){
        LocalTensor<uint8_t> validMask = cursor.Alloc<uint8_t>(nums);
        CompareNe(validMask, selTopKIdxLocal, INVALID_SLOT, nums);
        AscendC::And(result.template ReinterpretCast<uint16_t>(), result.template ReinterpretCast<uint16_t>(), validMask.template ReinterpretCast<uint16_t>(), nums / AscendC::AscendCUtils::GetBitSize(sizeof(uint16_t)));
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ComputeHashMask(LocalTensor<uint8_t> result, LocalTensor<int32_t>& hashIdx, LocalTensor<int32_t>& hashMapping, LocalTensor<int32_t>& selTopKIdxLocal, TempBufferCursor cursor, int32_t nums, HashMaskType maskType){
        if (maskType.match) {
            ComputeHashMatchMask(result, hashIdx, hashMapping, selTopKIdxLocal, cursor, nums);
        } else if (maskType.empty) {
            ComputeHashEmptyMask(result, hashIdx, hashMapping, cursor, nums);
        }
    }

    __aicore__ inline void AdvanceHashProbe(LocalTensor<int32_t>& hashId, LocalTensor<uint8_t> mask, LocalTensor<int32_t>& stride, TempBufferCursor cursor, int32_t modValue, int32_t nums){

        // Skip first nums int32 (for external use)
        cursor.Alloc<int32_t>(nums);

        // offset = zeros; offset[!mask] = stride[!mask]
        LocalTensor<float> offset = cursor.Alloc<float>(nums);
        AscendC::Duplicate(offset, static_cast<float> (0), nums);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Select(offset, mask, offset, stride.template ReinterpretCast<float>(), AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, nums); // 1 ѡ��offset�� 0 ѡ��floatStride
        AscendC::PipeBarrier<PIPE_V>();

        // Select already preserved the int32 stride bit pattern. Reinterpret it
        // directly; a numeric float-to-int cast collapses every positive stride
        // to one and silently turns double hashing into linear probing.
        LocalTensor<int32_t> int32offset = offset.template ReinterpretCast<int32_t>();
        AscendC::Add(hashId, hashId, int32offset, nums);
        AscendC::PipeBarrier<PIPE_V>();

        BitwiseModPowerOfTwo(hashId, modValue, cursor.Fork(), nums);
    }

    template <typename T>
    __aicore__ inline void Scatter(LocalTensor<T>& value, LocalTensor<int32_t>& indicesLocal,
        LocalTensor<T>& dstLocal, uint64_t validNum)
    {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
        if (validNum == 0) {
            return;
        }
        constexpr uint32_t shift = sizeof(T) == sizeof(int64_t) ? 3 : 2;
        auto offsets = indicesLocal.template ReinterpretCast<uint32_t>();
        AscendC::ShiftLeft(offsets, offsets, shift, static_cast<int32_t>(validNum));
        AscendC::PipeBarrier<PIPE_V>();
        // Submit destinations directly to SIMD Scatter in this architecture branch.
        AscendC::Scatter(dstLocal, value, offsets, 0, static_cast<uint32_t>(validNum));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ShiftRight(offsets, offsets, shift, static_cast<int32_t>(validNum));
        AscendC::PipeBarrier<PIPE_V>();
#else
        SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
        for (uint32_t i = 0; i < validNum; ++i) {
            dstLocal.SetValue(indicesLocal.GetValue(i), value.GetValue(i));
        }
        SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
#endif
    }

    // Each query keeps two bitsets in input order: all visible IDs and the subset needing Hot.
    __aicore__ inline void KeepHot(LocalTensor<uint8_t> hits, LocalTensor<uint8_t> residentMask)
    {
        auto hot = hits.ReinterpretCast<uint16_t>();
        AscendC::And(hot, hot, residentMask[maskStride_].ReinterpretCast<uint16_t>(), tiling_->topk / 16);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ProcessMissMaskAndUpdateMatchTopkId(LocalTensor<uint8_t> result, LocalTensor<int32_t>& selTopKIdLocal, LocalTensor<int32_t>& hashMapping, TempBufferCursor cursor, uint64_t& mismatchNum, uint64_t& matchNum, int32_t totalNum, LocalTensor<uint8_t> residentMask){

        HashMaskType maskType{true, false};  // match mode
        LocalTensor<int32_t> hashLocal = cursor.Alloc<int32_t>(totalNum);
        if (sharded_) {
            auto tags = cursor.Current();
            ExtractRecord(tags, hashMapping, totalNum);
            CompareEq(result, tags, 0, totalNum);
            GatherByBitMask(hashLocal, result, hashMapping, mismatchNum, totalNum);  // Reused as emptyIdxLocal.
            StripRecord(hashMapping, hashMapping, totalNum);
            return;
        }
        LocalTensor<uint8_t> matchMask = cursor.Alloc<uint8_t>(totalNum);
        ProbeHashTable(hashLocal, matchMask, selTopKIdLocal, hashMapping, cursor.Fork(), totalNum, maskType);
        if (useResident_) KeepHot(matchMask, residentMask);

        LocalTensor<int32_t> recordIndex = cursor.Alloc<int32_t>(chunkSize_);
        // Update HashStatus By Match Mask
        uint64_t validNum = 0;
        GatherByBitMask(recordIndex, matchMask, hashLocal, validNum, totalNum);
        GatherRecordIndexFromHash(recordIndex, hashLocal, hashMapping, cursor.Fork(), totalNum); // Reused Ub_ chunkTopkId
        ExtractTopkIndex(recordIndex, recordIndex, cursor.Fork(), totalNum);

        // Update Match SelTopkId �� V pipe Select replaces S pipe Scatter
        AscendC::Select(selTopKIdLocal.template ReinterpretCast<float>(), matchMask, recordIndex.template ReinterpretCast<float>(), selTopKIdLocal.template ReinterpretCast<float>(), AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, totalNum);
        AscendC::PipeBarrier<PIPE_V>();
        matchNum += validNum;

        // GetMissMatchMask
        AscendC::Not(result.template ReinterpretCast<uint16_t>(), matchMask.template ReinterpretCast<uint16_t>(), totalNum/AscendC::AscendCUtils::GetBitSize(sizeof(uint16_t)));
        AscendC::PipeBarrier<PIPE_V>();
        if (useResident_) KeepHot(result, residentMask);
        else IgnoreInvalidTopk(result, selTopKIdLocal, cursor.Fork(), totalNum);
        GatherByBitMask(recordIndex, result, hashLocal, mismatchNum, totalNum);
    }

    // Compare on 910B consumes complete 64-lane int32 repeats. GatherMask below uses
    // the logical count, so padded comparison bits never enter the compacted output.
    __aicore__ inline void MarkBitmapBoundaries(LocalTensor<uint8_t> mask, LocalTensor<int32_t> words,
        LocalTensor<int32_t> neighbors, int32_t compareCount)
    {
        AscendC::Compare(mask, words, neighbors, AscendC::CMPMODE::EQ, compareCount);
        AscendC::PipeBarrier<PIPE_V>();
        auto mask16 = mask.ReinterpretCast<uint16_t>();
        AscendC::Not(mask16, mask16, compareCount / 16);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void AggregateBitmapWords(LocalTensor<uint32_t> bitmap, LocalTensor<int32_t> sortedIds,
        TempBufferCursor cursor, int32_t count)
    {
        constexpr int32_t compareLanes = 64;
        constexpr int32_t prefix = BITMAP_WORD_BITS / 2; // Largest look-back in the segmented scan.
        constexpr int32_t blockWords = UB_BLOCK_ALIGN_BYTES / sizeof(int32_t);
        const int32_t capacity = CeilAlign(count, SORT_ELEMENTS_PER_REPEAT);
        const int32_t lanes = CeilAlign(count, compareLanes);
        const int32_t maskBytes = CeilAlign(lanes / 8, UB_BLOCK_ALIGN_BYTES);
        // Layout: [prefix | words | sentinel block | values], [neighbor | offsets].
        // Compare may read padding from values or offsets. Only logical mask
        // bits are consumed, and Gather writes at most capacity neighbor lanes.
        auto wordStorage = cursor.Alloc<int32_t>(prefix + 2 * capacity + blockWords);
        auto neighbor = cursor.Alloc<int32_t>(2 * capacity);
        auto offsets = neighbor[capacity].ReinterpretCast<uint32_t>();
        auto mask = cursor.Alloc<uint8_t>(maskBytes);
        auto words = wordStorage[prefix];
        auto values = wordStorage[prefix + capacity + blockWords];
        // Out-of-range look-backs are masked out by the word comparison, so the
        // preceding word storage also serves as the scan's readable value prefix.
        auto valueStorage = wordStorage[capacity + blockWords];

        AscendC::Duplicate(wordStorage, INVALID_SLOT, prefix + 2 * capacity + blockWords);
        AscendC::CreateVecIndex(offsets.ReinterpretCast<int32_t>(), 0, capacity);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(words, sortedIds, 0, count);
        AscendC::ShiftLeft(offsets, offsets, uint32_t{2}, capacity); // Gather uses byte offsets.
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Gather(neighbor, wordStorage, offsets, (prefix - 1) * sizeof(int32_t), capacity);
        AscendC::PipeBarrier<PIPE_V>();
        MarkBitmapBoundaries(mask, words, neighbor, lanes);
        uint64_t uniqueCount = 0;
        GatherByBitMask(neighbor, mask, words, uniqueCount, count);

        const int32_t n = static_cast<int32_t>(uniqueCount);
        const int32_t compareCount = CeilAlign(n, compareLanes);
        // The sorted input is dead after compaction. Reuse its 32-lane-aligned
        // allocation as a lookup table, including the unsigned bit-31 pattern.
        SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
        auto bitTable = sortedIds.ReinterpretCast<uint32_t>();
        for (uint32_t bit = 0; bit < BITMAP_WORD_BITS; ++bit) {
            bitTable.SetValue(bit, uint32_t{1} << bit);
        }
        SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
        AscendC::Duplicate(wordStorage, INVALID_SLOT, prefix + capacity + blockWords);
        AscendC::Duplicate(values, static_cast<int32_t>(BITMAP_WORD_BITS - 1), n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ShiftRight(words, neighbor, BITMAP_WORD_SHIFT, n);
        AscendC::PipeBarrier<PIPE_V>();
        auto neighbor16 = neighbor.ReinterpretCast<uint16_t>();
        AscendC::And(neighbor16, neighbor16, values.ReinterpretCast<uint16_t>(), 2 * n);
        AscendC::PipeBarrier<PIPE_V>();
        auto bitOffsets = neighbor.ReinterpretCast<uint32_t>();
        AscendC::ShiftLeft(bitOffsets, bitOffsets, uint32_t{2}, n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Gather(values, sortedIds, bitOffsets, 0, n);
        AscendC::PipeBarrier<PIPE_V>();

        // After deduplication a word has at most 32 entries with disjoint bits.
        // At each distance, only add the previous partial sum within the same word.
        for (int32_t step = 1; step < static_cast<int32_t>(BITMAP_WORD_BITS) && step < n; step *= 2) {
            const uint32_t base = (prefix - step) * sizeof(int32_t);
            AscendC::Gather(neighbor, wordStorage, offsets, base, n);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Compare(mask, words, neighbor, AscendC::CMPMODE::EQ, compareCount);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Gather(neighbor, valueStorage, offsets, base, n);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(neighbor, neighbor, values, n);
            AscendC::PipeBarrier<PIPE_V>();
            auto valuesBits = values.ReinterpretCast<float>();
            AscendC::Select(valuesBits, mask, neighbor.ReinterpretCast<float>(), valuesBits,
                AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
            AscendC::PipeBarrier<PIPE_V>();
        }

        // A group's last lane contains its complete bitmap. The suffix sentinel
        // also marks the last valid lane when n ends on a repeat boundary.
        AscendC::Gather(neighbor, wordStorage, offsets, (prefix + 1) * sizeof(int32_t), n);
        AscendC::PipeBarrier<PIPE_V>();
        MarkBitmapBoundaries(mask, words, neighbor, compareCount);
        uint64_t groupCount = 0;
        GatherByBitMask(neighbor, mask, words, groupCount, n);
        GatherByBitMask(sortedIds, mask, values, groupCount, n);
        SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
        auto packedValues = sortedIds.ReinterpretCast<uint32_t>();
        for (uint32_t i = 0; i < groupCount; ++i) {
            const int32_t word = neighbor.GetValue(i);
            // Different queries in the same request can hit slots in the same word.
            bitmap.SetValue(word, bitmap.GetValue(word) | packedValues.GetValue(i));
        }
        SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
    }

    __aicore__ inline void BuildChunkBitmap(LocalTensor<uint32_t>& bitmap,
        LocalTensor<int32_t>& slotIds, TempBufferCursor cursor, int32_t count)
    {
        const int32_t sortCount = CeilAlign(count, SORT_ELEMENTS_PER_REPEAT);
        const int32_t repeats = sortCount / SORT_ELEMENTS_PER_REPEAT;
        auto sortCursor = cursor.Fork();
        LocalTensor<float> keys = sortCursor.Alloc<float>(sortCount);
        LocalTensor<float> sortedPairs = sortCursor.Alloc<float>(2 * sortCount);
        LocalTensor<float> sortScratch = sortCursor.Alloc<float>(2 * sortCount);
        // Map each slot to its record word. The adjacent bucket word must never be selected.
        AscendC::Muls(slotIds, slotIds, static_cast<int32_t>(HASH_ENTRY_FIELDS), count);
        if (sortCount != count) {
            // Negative keys sort after all valid slots in descending order.
            AscendC::Duplicate(keys, -1.0f, sortCount);
        }
        AscendC::PipeBarrier<PIPE_V>();
        auto idPayload = slotIds.ReinterpretCast<uint32_t>();
        AscendC::Cast(keys, slotIds, RoundMode::CAST_ROUND, count);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sort<float, true>(sortedPairs, keys, idPayload, sortScratch, repeats);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Extract(keys, idPayload, sortedPairs, repeats);
        AscendC::PipeBarrier<PIPE_V>();
        AggregateBitmapWords(bitmap, slotIds, cursor, count);
    }

    __aicore__ inline void RefreshMatchStatus(LocalTensor<int32_t>& hashMapping, TempBufferCursor cursor,
        int32_t globalTOffset, int32_t numSeqs, LocalTensor<uint8_t>& residentMasks,
        LocalTensor<int32_t> pages, int32_t first, LocalTensor<int32_t> hotCounts)
    {
        const int32_t topk = tiling_->topk;
        const int32_t lanes = tiling_->statesize * HASH_ENTRY_FIELDS;
        const int32_t wordCount = (lanes + BITMAP_WORD_BITS - 1) / BITMAP_WORD_BITS;
        if (sharded_) {
            // Reserve one 8K shard for pooled retry, plus the output rows and probe vectors.
            const int32_t probe = (numSeqs + 2) * selTopKIdxUb_ + 3 * maskStride_;
            const int32_t scratch = POOL * sizeof(uint64_t) + Std::max(probe, 6 * selTopKIdxUb_);
            pageRowStride_ = int64_t(numSeqs) * selTopKIdxUb_ + scratch <= cursor.remainingBytes ? topk : 0;
        } else if (useResident_) {
            // The slot scan keeps its bitmap and records while gathering slots or decaying three pairs of vectors.
            const int32_t slotBytes = selBlockStatUb_ / 2;
            const int32_t slotMask = CeilAlign(int32_t(tiling_->statesize / 8), UB_BLOCK_ALIGN_BYTES);
            const int32_t eviction = slotMask + slotBytes + Std::max(slotBytes, 6 * selTopKIdxUb_);
            const int32_t scratch = maskStride_ + Std::max(eviction, 10 * selTopKIdxUb_); // Hash insertion bound.
            pageRowStride_ = (numSeqs - 1LL) * selTopKIdxUb_ + scratch <= cursor.remainingBytes ? topk : 0;
        }
        // Store pages in reverse order. Each query can reuse its own row without overwriting later queries.
        auto pageRows = cursor.Alloc<int32_t>(numSeqs * pageRowStride_);
        auto bitmap = cursor.Alloc<uint32_t>(wordCount);
        if (!sharded_) AscendC::Duplicate(bitmap, 0U, wordCount);
        AscendC::PipeBarrier<PIPE_V>();

        // Protect hits from every query before any misses can evict them.
        bool hasHits = false;
        for (int32_t seqId = 0; seqId < numSeqs; ++seqId) {
            CopyInTopKIndices((globalTOffset + seqId) * tiling_->headnum);
            auto tokenIds = selTopKIdxQue_.DeQue<int32_t>();
            auto chunk = cursor.Fork();
            LocalTensor<uint8_t> residentMask;
            if (useResident_) {
                residentMask = residentMasks[seqId * 2 * maskStride_];
                auto scratch = chunk.Fork();
                auto blocks = pageRowStride_ ? pageRows[(numSeqs - 1 - seqId) * topk] : scratch.Alloc<int32_t>(topk);
                const int32_t hotCount = LookupResident(tokenIds, pages, first + seqId, residentMask, blocks, scratch);
                hotCounts.SetValue(seqId, hotCount);
                // Keep raw IDs for probing, or the first page lookup when no Hot slots are needed.
                if (sharded_ && hotCount && pageRowStride_) AscendC::Adds(blocks, tokenIds, 0, topk);
                if (sharded_ || hotCount == 0) {
                    selTopKIdxQue_.FreeTensor(tokenIds);
                    continue;
                }
            }
            auto buckets = chunk.Alloc<int32_t>(CeilAlign(topk, SORT_ELEMENTS_PER_REPEAT));
            auto probe = chunk.Fork();
            auto matchMask = probe.Alloc<uint8_t>(topk);
            ProbeHashTable(buckets, matchMask, tokenIds, hashMapping, probe, topk, {true, false});
            if (useResident_) KeepHot(matchMask, residentMask);

            // Reuse the input for compacted bucket IDs, then the aligned bucket buffer for slots.
            uint64_t hitCount = 0;
            GatherByBitMask(tokenIds, matchMask, buckets, hitCount, topk);
            if (hitCount != 0) {
                const int32_t count = static_cast<int32_t>(hitCount);
                auto slotIds = buckets;
                GatherRecordIndexFromHash(slotIds, tokenIds, hashMapping, chunk.Fork(), count);
                ExtractTopkIndex(slotIds, slotIds, chunk.Fork(), count);
                BuildChunkBitmap(bitmap, slotIds, chunk, count);
                hasHits = true;
            }
            selTopKIdxQue_.FreeTensor(tokenIds);
        }
        if (hasHits) {
            RefreshRecord(bitmap, hashMapping, cursor, lanes);
        }
    }

    __aicore__ inline void ProbeHashTable(LocalTensor<int32_t>& hashId, LocalTensor<uint8_t> mask, LocalTensor<int32_t>& selTopKIdLocal, LocalTensor<int32_t>& hashMapping, TempBufferCursor cursor, int32_t nums, HashMaskType maskType){

        int32_t mod_value = tiling_->statesize;
        ComputeHashPosition(hashId, selTopKIdLocal, cursor.Fork(), nums);
        LocalTensor<int32_t> stride = cursor.Alloc<int32_t>(nums);
        ComputeHashStride(stride, selTopKIdLocal, cursor.Fork(), nums);
        // Update hashIdx
        for (int64_t retry = 0; retry < MAX_PROBE_RETRIES; ++retry) {
            ComputeHashMask(mask, hashId, hashMapping, selTopKIdLocal, cursor.Fork(), nums, maskType);
            AdvanceHashProbe(hashId, mask, stride, cursor.Fork(), mod_value, nums);
        }
        ComputeHashMask(mask, hashId, hashMapping, selTopKIdLocal, cursor.Fork(), nums, maskType);

        IgnoreInvalidTopk(mask, selTopKIdLocal, cursor.Fork(), nums);
    }

    __aicore__ inline void GatherByBitMask(LocalTensor<int32_t>& result, LocalTensor<uint8_t>& mask, LocalTensor<int32_t>& src, uint64_t& validNum, int32_t totalNum){
        uint8_t src0BlockStride = 1; // ÿ��Block�ڵ�Ԫ��ƫ��
        uint16_t repeatTimes = 1; //�ܹ�totalNum��Ԫ�أ�����Ҫ�������ٴ�
        uint16_t src0RepeatStride = 1; // 64��Ԫ�ص� int32_t ��256�ֽڣ�ÿ��blocksize��32�� 256���ֽھ���ռ��8��blocks��
        uint8_t src1RepeatStride = 1;//ÿ�δ���64��Ԫ��, patternռ��64λ�� һ��������blocks
        AscendC::GatherMask(result, src, mask.template ReinterpretCast<uint32_t>(), true,  static_cast<uint32_t>(totalNum), { src0BlockStride, repeatTimes, src0RepeatStride, src1RepeatStride}, validNum);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void DecrementRecordCounters(LocalTensor<int32_t>& statusLocal, TempBufferCursor cursor, int32_t decayValue, int64_t totalNum){
        int64_t chunkNum = totalNum/chunkSize_;
        for(int64_t chunkId = 0; chunkId < chunkNum; chunkId++){
            DecrementRecordCountersPerChunk(statusLocal, cursor.Fork(), decayValue, chunkId, chunkSize_);
        }
    }

    __aicore__ inline void DecrementRecordCountersPerChunk(LocalTensor<int32_t>& statusLocal, TempBufferCursor cursor, int32_t decayValue, int64_t chunkId, int64_t totalNum){

        uint64_t stride = sizeof(int64_t) / sizeof(int32_t);
        totalNum *= stride;
        LocalTensor<int32_t> result = statusLocal[chunkId * totalNum];
        LocalTensor<int32_t> value = cursor.Alloc<int32_t>(totalNum);
        LocalTensor<int32_t> record = cursor.Alloc<int32_t>(totalNum);
        AscendC::PipeBarrier<PIPE_ALL>();
        ArithProgression<int32_t>(value, 0, 1, totalNum);
        AscendC::PipeBarrier<PIPE_V>();
        BitwiseModPowerOfTwo(value, HASH_ENTRY_FIELDS, cursor.Fork(), totalNum); // 0,1,0,1,0,1,0,1,0,1,0,1,0,1,.....,0,1

        AscendC::Adds(value, value, -1, totalNum); // -1,0 selects cache words only
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(value, value, -decayValue, totalNum);
        AscendC::PipeBarrier<PIPE_V>();

        ExtractRecord(record, result, totalNum);
        StripRecord(result, result, totalNum);

        AscendC::Sub(record, record, value, totalNum);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Maxs(record, record, INVALID_SLOT-1, totalNum);
        AscendC::PipeBarrier<PIPE_V>();

        PackEntry(result, record, totalNum);

    }

    __aicore__ inline void InterleaveTensors(LocalTensor<int32_t>& result, LocalTensor<int32_t>& topkId, LocalTensor<int32_t>& emptyIdx, TempBufferCursor cursor, uint64_t uniqueNum, uint64_t totalNum){
        // TODO(kuangwenwei): ���������������з֣�ʹ�ø��Ӿ���
        // Scatter: Gather+Selection
        // UpdateCopyMapping
        uint64_t numTensors = 2;
        uniqueNum *= numTensors;
        totalNum *= numTensors;
        AscendC::LocalTensor<int32_t> indexLocal = cursor.Alloc<int32_t>(totalNum);
        PipeBarrier<PIPE_ALL>();
        AscendC::CreateVecIndex(indexLocal, 0, totalNum);
        PipeBarrier<PIPE_V>();
        BitwiseModPowerOfTwo(indexLocal, HASH_ENTRY_FIELDS, cursor.Fork(), totalNum); // 0,1,0,1,0,1,0,1,0,1,0,1,0,1,.....,0,1
        AscendC::LocalTensor<int32_t> tmpbuffIndex = cursor.Alloc<int32_t>(totalNum);
        AscendC::Duplicate(tmpbuffIndex, 1, totalNum);
        PipeBarrier<PIPE_V>();
        LocalTensor<uint8_t> mask = cursor.Alloc<uint8_t>(totalNum / AscendC::AscendCUtils::GetBitSize(sizeof(uint8_t)));
        CompareEq(mask, indexLocal, tmpbuffIndex, totalNum); // cur != prev
        PipeBarrier<PIPE_ALL>();
        AscendC::CreateVecIndex(indexLocal, 0, uniqueNum);
        PipeBarrier<PIPE_V>();
        AscendC::ShiftRight(indexLocal, indexLocal, 1, uniqueNum); //Divs_(2)
        PipeBarrier<PIPE_V>();
        AscendC::Muls(indexLocal, indexLocal, static_cast<int32_t>(sizeof(int32_t)), uniqueNum);
        PipeBarrier<PIPE_V>();
        AscendC::Gather(result, topkId, indexLocal.template ReinterpretCast<uint32_t>(), (uint32_t)0, uniqueNum);
        PipeBarrier<PIPE_V>();
        AscendC::Gather(tmpbuffIndex, emptyIdx, indexLocal.template ReinterpretCast<uint32_t>(), (uint32_t)0, uniqueNum);
        PipeBarrier<PIPE_V>();
        AscendC::Adds(indexLocal, tmpbuffIndex, 0, uniqueNum);
        PipeBarrier<PIPE_V>();

        AscendC::Select(result.template ReinterpretCast<float>(), mask, indexLocal.template ReinterpretCast<float>(), result.template ReinterpretCast<float>(), AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE,  uniqueNum);   // true: tmpbuffIndex, false: result
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void RefreshRecord(LocalTensor<uint32_t>& bitmap, LocalTensor<int32_t>& statusLocal,
        TempBufferCursor cursor, int32_t lanes)
    {
        // chunkSize_ counts slots. Each slot uses two mask bits, and Select needs a 32-byte aligned mask.
        constexpr int32_t slotsPerMaskBlock = UB_BLOCK_ALIGN_BYTES * 8 / HASH_ENTRY_FIELDS;
        const int32_t chunkLanes = CeilAlign(chunkSize_, slotsPerMaskBlock) * HASH_ENTRY_FIELDS;
        auto refreshed = cursor.Alloc<int32_t>(chunkLanes);
        const int32_t lifetime = static_cast<int32_t>(MAX_RECORD_LIFETIME) << RECORD_SHIFT_BITS;
        for (int32_t offset = 0; offset < lanes; offset += chunkLanes) {
            const int32_t count = lanes - offset < chunkLanes ? lanes - offset : chunkLanes;
            auto words = statusLocal[offset];
            auto mask = bitmap[offset >> BITMAP_WORD_SHIFT].ReinterpretCast<uint8_t>();
            StripRecord(refreshed, words, count);
            AscendC::Adds(refreshed, refreshed, lifetime, count);
            AscendC::PipeBarrier<PIPE_V>();
            auto original = words.ReinterpretCast<float>();
            AscendC::Select(original, mask, refreshed.ReinterpretCast<float>(), original,
                AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, count);
            AscendC::PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void UpdateHashStatus(LocalTensor<int32_t>& topkId, LocalTensor<int32_t>& emptyIdx, LocalTensor<int32_t>& statusLocal, TempBufferCursor cursor, uint64_t uniqueNum, uint64_t totalNum){
        if (sharded_) return;
        // ����hash
        LocalTensor<int32_t> hashLocal = cursor.Alloc<int32_t>(totalNum);
        HashMaskType maskType{false, true};  // empty-slot mode
        LocalTensor<uint8_t> emptyMask = cursor.Alloc<uint8_t>(totalNum);
        ProbeHashTable(hashLocal, emptyMask, topkId, statusLocal, cursor.Fork(), totalNum, maskType); //��Ҫ���µ�hashId(uniqueNum)���ҵ���ע���pos

        // ����InterLevel
        uint64_t insertNum = 0;
        LocalTensor<int32_t> insertId = cursor.Alloc<int32_t>(totalNum);
        LocalTensor<int32_t> insertIdx = cursor.Alloc<int32_t>(totalNum);

        // Cache update touches only word0, leaving the bucket word intact.
        StripRecord(insertIdx, topkId, uniqueNum);
        AscendC::Duplicate(insertId, static_cast<int32_t>(MAX_RECORD_LIFETIME), uniqueNum);
        PipeBarrier<PIPE_V>();
        PackEntry(insertIdx, insertId, uniqueNum);
        AscendC::Muls(insertId, emptyIdx, static_cast<int32_t>(HASH_ENTRY_FIELDS), uniqueNum);
        PipeBarrier<PIPE_V>();
        Scatter(insertIdx, insertId, statusLocal, uniqueNum);

        LocalTensor<int32_t> insertTopkId = cursor.Alloc<int32_t>(totalNum);
        GatherByBitMask(insertTopkId, emptyMask, topkId, insertNum, uniqueNum);
        GatherByBitMask(insertIdx, emptyMask, emptyIdx, insertNum, uniqueNum);
        EncodeFingerprintIntoPackedIndex(insertIdx, insertTopkId, cursor.Fork(), insertNum);
        GatherByBitMask(insertId, emptyMask, hashLocal, insertNum, uniqueNum);
        AscendC::Muls(insertId, insertId, static_cast<int32_t>(HASH_ENTRY_FIELDS), insertNum);
        PipeBarrier<PIPE_V>();
        AscendC::Adds(insertId, insertId, 1, insertNum);
        PipeBarrier<PIPE_V>();
        Scatter(insertIdx, insertId, statusLocal, insertNum);

    }

    __aicore__ inline void CalEmptyIdx(LocalTensor<int32_t>& result, LocalTensor<int32_t>& statusLocal, TempBufferCursor cursor, uint64_t requiredNum, uint64_t totalNum){

        int32_t maskSize = totalNum / AscendC::AscendCUtils::GetBitSize(sizeof(uint8_t));
        LocalTensor<uint8_t> emptyMask = cursor.Alloc<uint8_t>(maskSize); // ��totalNum���ҿ��е�λ�� totalNum <= tiling_->stateSize
        uint64_t emptyNum = 0;

        LocalTensor<int32_t> records = cursor.Alloc<int32_t>(totalNum); // ��totalNum���ҿ��е�λ�� totalNum <= tiling_->stateSize
        LocalTensor<int32_t> tmpBuf = cursor.Current(); // ��totalNum���ҿ��е�λ�� totalNum <= tiling_->stateSize

        PipeBarrier<PIPE_ALL>();
        AscendC::CreateVecIndex(records, 0, totalNum);
        PipeBarrier<PIPE_V>();
        while(emptyNum < requiredNum){

            GatherRecordIdFromHash(records, records, statusLocal, cursor.Fork(), totalNum);
            isNegative(emptyMask, records, cursor.Fork(), true, totalNum);
            PipeBarrier<PIPE_ALL>();
            AscendC::CreateVecIndex(records, 0, totalNum);
            PipeBarrier<PIPE_V>();
            GatherByBitMask(tmpBuf, emptyMask, records, emptyNum, totalNum);
            if(emptyNum >= requiredNum) break;

            GatherPackedTokenFromHash(records, records, statusLocal, cursor.Fork(), totalNum);
            ExtractRecord(records, records, totalNum);
            isNegative(emptyMask, records, cursor.Fork(), true, totalNum);

            PipeBarrier<PIPE_ALL>();
            AscendC::CreateVecIndex(records, 0, totalNum);
            PipeBarrier<PIPE_V>();
            GatherByBitMask(tmpBuf, emptyMask, records, emptyNum, totalNum);

            if (emptyNum < requiredNum) DecrementRecordCounters(statusLocal, cursor.Fork(), 1, totalNum);
        }

        AscendC::Adds(result, tmpBuf, 0, requiredNum);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void BlockTableLookupVec(
        LocalTensor<int32_t>& idxLocal,
        LocalTensor<int32_t>& localBlkTable,
        LocalTensor<int32_t>& blockTableIdx,
        LocalTensor<int32_t>& blockNumIdx,
        TempBufferCursor cursor,
        int32_t blockSize,
        int32_t blockSizeLog2,
        int32_t maxBlockNum,
        uint64_t count)
    {
        AscendC::Muls(idxLocal, idxLocal, static_cast<int32_t>(tiling_->selTopKBlockSize), count);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ShiftRight(blockTableIdx, idxLocal, blockSizeLog2, count);
        AscendC::PipeBarrier<PIPE_V>();
        BitwiseModPowerOfTwo(idxLocal, blockSize, cursor.Fork(), count);

        AscendC::Maxs(blockTableIdx, blockTableIdx, 0, count);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(blockTableIdx, blockTableIdx, maxBlockNum - 1, count);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(blockTableIdx, blockTableIdx, static_cast<int32_t>(sizeof(int32_t)), count);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Gather(blockNumIdx, localBlkTable,
                        blockTableIdx.template ReinterpretCast<uint32_t>(),
                        static_cast<uint32_t>(0), count);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Muls(blockNumIdx, blockNumIdx, blockSize, count);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(idxLocal, idxLocal, blockNumIdx, count);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ComputeCopyMappingVec(
        LocalTensor<int32_t>& missTopkId,
        LocalTensor<int32_t>& emptyIdxLocal,
        LocalTensor<int32_t>& localFullBlkTable,
        LocalTensor<int32_t>& localSelBlkTable,
        TempBufferCursor cursor,
        uint64_t mismatchNum,
        int64_t totalNum)
    {
        LocalTensor<int32_t> blockTableIdx = cursor.Alloc<int32_t>(totalNum);
        LocalTensor<int32_t> blockNumIdx = cursor.Alloc<int32_t>(totalNum);

        BlockTableLookupVec(missTopkId, localFullBlkTable, blockTableIdx, blockNumIdx, cursor,
            static_cast<int32_t>(tiling_->fullKvBlockSize),
            static_cast<int32_t>(tiling_->fullKvBlockSizeLog2),
            static_cast<int32_t>(tiling_->fullMaxBlockNum),
            mismatchNum);

        BlockTableLookupVec(emptyIdxLocal, localSelBlkTable, blockTableIdx, blockNumIdx, cursor,
            static_cast<int32_t>(tiling_->selKvBlockSize),
            static_cast<int32_t>(tiling_->selKvBlockSizeLog2),
            static_cast<int32_t>(tiling_->selMaxBlockNum),
            mismatchNum);
    }

    __aicore__ inline void ProcessMisMatchTopkId(LocalTensor<uint8_t>& mismatchMask, LocalTensor<int32_t>& selTopKIdLocal, LocalTensor<int32_t>& statusLocal, LocalTensor<int32_t>& emptyIdxLocal, LocalTensor<int32_t>& localFullBlkTable, LocalTensor<int32_t>& localSelBlkTable, TempBufferCursor cursor, int64_t bshIdx, uint64_t mismatchNum, int64_t totalNum){

        LocalTensor<int32_t> missTopkId = cursor.Alloc<int32_t>(totalNum);
        LocalTensor<int32_t> missTopkIdx = cursor.Current();
        PipeBarrier<PIPE_ALL>();
        AscendC::CreateVecIndex(missTopkId, 0, totalNum);
        PipeBarrier<PIPE_V>();

        GatherByBitMask(missTopkIdx, mismatchMask, missTopkId, mismatchNum, totalNum);
        GatherByBitMask(missTopkId, mismatchMask, selTopKIdLocal, mismatchNum, totalNum);

        // UpdateSelTopkIdx
        if (!sharded_) Scatter(emptyIdxLocal, missTopkIdx, selTopKIdLocal, mismatchNum);
        // UpdateHashMapping
        UpdateHashStatus(missTopkId, emptyIdxLocal, statusLocal, cursor.Fork(), mismatchNum, totalNum);

        ComputeCopyMappingVec(missTopkId, emptyIdxLocal, localFullBlkTable, localSelBlkTable, cursor.Fork(), mismatchNum, totalNum);

        // Export physical token indices using block sizes supplied by host tiling.
        LocalTensor<int32_t> topkIdToIdxMap = cursor.Alloc<int32_t>(offsetOutputUb_ / sizeof(int32_t));
        AscendC::Duplicate(topkIdToIdxMap, INVALID_SLOT, offsetOutputUb_ / sizeof(int32_t));
        PipeBarrier<PIPE_V>();

        InterleaveTensors(topkIdToIdxMap, missTopkId, emptyIdxLocal, cursor.Fork(), mismatchNum, totalNum);

        SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
        CopyOutStageOneCopyMapping(bshIdx, topkIdToIdxMap);
        SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
    }

    __aicore__ inline void clearMtpToken(LocalTensor<int32_t>& statusLocal, int64_t curReqKvLength, TempBufferCursor cursor, int64_t totalNum){

        int32_t chunkSize = chunkSize_;
        int64_t chunkNum = totalNum/chunkSize;

        for(int64_t chunkId = 0; chunkId < chunkNum; chunkId++){
            LocalTensor<int32_t> tensor = statusLocal[chunkId * chunkSize * HASH_ENTRY_FIELDS];
            clearMtpTokenPerChunk(tensor, curReqKvLength, cursor.Fork(), chunkSize);
        }
    }
    __aicore__ inline void clearMtpTokenPerChunk(LocalTensor<int32_t>& statusLocal, int64_t curReqKvLength, TempBufferCursor cursor, int64_t totalNum){
        LocalTensor<int32_t> topkId = cursor.Alloc<int32_t>(totalNum);
        LocalTensor<int32_t> topkIdx = cursor.Alloc<int32_t>(totalNum);

        PipeBarrier<PIPE_ALL>();
        AscendC::CreateVecIndex(topkId, 0, totalNum);
        PipeBarrier<PIPE_V>();

        GatherRecordIndexFromHash(topkIdx, topkId, statusLocal, cursor.Fork(), totalNum);
        GatherPackedTokenFromHash(topkId, topkId, statusLocal, cursor.Fork(), totalNum);
        DecodeTokenId(statusLocal, topkId, totalNum);
        AscendC::Adds(statusLocal, statusLocal, static_cast<int32_t>(-curReqKvLength), totalNum);
        AscendC::PipeBarrier<PIPE_V>();

        // Rewinding before tmpMask puts the interleave mask in Select's temporary UB at 16K slots on A3.
        LocalTensor<uint8_t> tmpMask = cursor.Alloc<uint8_t>(totalNum);
        isNegative(tmpMask, statusLocal, cursor.Fork(), true, totalNum);

        // Keep valid packed tokens. Clear MTP tokens to record=0, token=-1,
        // matching the previous lifetime semantics without touching word1.
        AscendC::Duplicate(statusLocal, HASH_INDEX_MASK, totalNum);
        PipeBarrier<PIPE_V>();
        AscendC::Select(topkId.template ReinterpretCast<float>(), tmpMask,
            topkId.template ReinterpretCast<float>(), statusLocal.template ReinterpretCast<float>(),
            AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, totalNum);
        PipeBarrier<PIPE_V>();
        InterleaveTensors(statusLocal, topkId, topkIdx, cursor, totalNum, totalNum);

    }

    __aicore__ inline void GatherPages(LocalTensor<int32_t> blocks, LocalTensor<int32_t> pages,
        LocalTensor<int32_t> indices, int32_t lastPage)
    {
        const int32_t k = tiling_->topk;
        AscendC::ShiftRight(indices, indices, int32_t(tiling_->selKvBlockSizeLog2), k);
        PipeBarrier<PIPE_V>();
        AscendC::Mins(indices, indices, lastPage, k);
        PipeBarrier<PIPE_V>();
        AscendC::Muls(indices, indices, int32_t(sizeof(int32_t)), k);
        PipeBarrier<PIPE_V>();
        AscendC::Gather(blocks, pages, indices.ReinterpretCast<uint32_t>(), 0, k);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline int32_t LookupResident(LocalTensor<int32_t> ids, LocalTensor<int32_t> pages,
        int32_t limit, LocalTensor<uint8_t> residentMask, LocalTensor<int32_t> blocks, TempBufferCursor cursor)
    {
        const int32_t k = tiling_->topk;
        auto tmp = cursor.Alloc<int32_t>(k);
        auto hotMask = residentMask[maskStride_];
        AscendC::Maxs(tmp, ids, 0, k);
        PipeBarrier<PIPE_V>();
        AscendC::Mins(tmp, tmp, limit, k);
        PipeBarrier<PIPE_V>();
        AscendC::Compare(residentMask, tmp, ids, AscendC::CMPMODE::EQ, k);
        PipeBarrier<PIPE_V>();
        GatherPages(blocks, pages[residentBase_], tmp, residentCols_);
        AscendC::CompareScalar(hotMask, blocks, int32_t(0), AscendC::CMPMODE::LE, k);
        PipeBarrier<PIPE_V>();
        auto hot = hotMask.ReinterpretCast<uint16_t>();
        AscendC::And(hot, hot, residentMask.ReinterpretCast<uint16_t>(), k / 16);
        PipeBarrier<PIPE_V>();
        uint64_t count = 0;
        GatherByBitMask(tmp, hotMask, ids, count, k);
        return static_cast<int32_t>(count);
    }

    __aicore__ inline void MapSlotIdToAddress(LocalTensor<int32_t> ids, LocalTensor<int32_t> blocks,
        LocalTensor<uint8_t> residentMask, TempBufferCursor cursor)
    {
        const int32_t k = tiling_->topk;
        AscendC::Muls(blocks, blocks, int32_t(tiling_->selKvBlockSize), k);
        BitwiseModPowerOfTwo(ids, tiling_->selKvBlockSize, cursor, k);
        AscendC::Add(blocks, blocks, ids, k);
        PipeBarrier<PIPE_V>();
        AscendC::Duplicate(ids, INVALID_SLOT, k);
        PipeBarrier<PIPE_V>();
        uint64_t live = 0;
        GatherByBitMask(ids, residentMask, blocks, live, k);
    }

    __aicore__ inline void StageOne(){

        LocalTensor<int32_t> selKvActSeqLocal = workBuf_.Get<int32_t>();
        freeBufLocal_ = selKvActSeqLocal[selKvActSeqUb_ / sizeof(int32_t)];
        TempBufferCursor rootCursor(freeBufLocal_, tmpbuffUb_); // Per-core scratch cursor.

        AscendC::Duplicate(selKvActSeqLocal, 0, selKvActSeqUb_ / sizeof(int32_t));
        AscendC::Duplicate(freeBufLocal_, 0, tmpbuffUb_ / sizeof(int32_t));
        PipeBarrier<PIPE_ALL>();

        // �� batch ѭ��ǰ��һ���Խ���ǰ�˸����Ԫ�ط�Χ
        int32_t firstBatchId = blkIdx_ * tiling_->stageOneMainCoreBsLoopNum;
        int32_t lastBatchId = firstBatchId + stageOneLoopNum_ - 1;
        int64_t gmStart = (firstBatchId == 0) ? 0 : GetActualQSeqLen(firstBatchId - 1) * tiling_->headnum;
        int64_t gmEnd = GetActualQSeqLen(lastBatchId) * tiling_->headnum;
        LocalTensor<int32_t> mismatchNumLocal = rootCursor.Alloc<int32_t>(gmEnd - gmStart);

        int64_t curFullKvSeqLen = 0;
        int64_t curFullQSeqLen = 0;
        auto skipShards = [=]() __aicore__ { if (lanes_ > 1) { SyncAll(); SyncAll(); } };

        for (int64_t loopIdx = 0; loopIdx < stageOneLoopNum_; loopIdx++) {

            curFullKvSeqLen = fullKvActualSeqGm_.GetValue(loopIdx);

            int32_t globalBatchId = (blkIdx_ * tiling_->stageOneMainCoreBsLoopNum + loopIdx);

            int64_t cumQSeqLen = GetActualQSeqLen(globalBatchId);
            int64_t tOffset = (globalBatchId == 0) ? 0 : GetActualQSeqLen(globalBatchId - 1);
            curFullQSeqLen = cumQSeqLen - tOffset;
            int64_t curFullKvSeqModify = curFullKvSeqLen - curFullQSeqLen;

            TempBufferCursor cursor = rootCursor.Fork(); // ÿ��batch���´���cursor

            InitStageOneCopyMapping(cursor, tOffset, (globalBatchId == tiling_->batchsize-1) ? tiling_->t - tOffset : curFullQSeqLen);
            SetWaitFlag<HardEvent::MTE3_S>(HardEvent::MTE3_S);

            if (curFullKvSeqLen <= 0){
                skipShards();
                selKvActSeqLocal.SetValue(loopIdx, 0);
                continue;
            }

            if (useResident_ && (curFullQSeqLen <= 0 || curFullKvSeqModify < 0 ||
                (sharded_ && curFullQSeqLen * tiling_->topk > POOL) ||
                curFullKvSeqLen > tiling_->fullMaxBlockNum * tiling_->fullKvBlockSize)) {
                skipShards();
                continue;
            }

            auto statusLocal = cursor.Alloc<int32_t>(sharded_ ? 0 : selBlockStatUb_ / sizeof(int32_t));
            if (!sharded_) {
                CopyInBlockStatus(loopIdx, statusLocal);
                SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);
            }

            // The tables and masks are live only between decay and MTP cleanup.
            auto statusScratch = cursor.Fork();
            if (!sharded_) DecrementRecordCounters(statusLocal, statusScratch, 1, tiling_->statesize);

            LocalTensor<int32_t> localFullBlkTable, localSelBlkTable;
            LocalTensor<uint8_t> residentMasks;
            if (useResident_) {
                residentMasks = cursor.Alloc<uint8_t>(curFullQSeqLen * 2 * maskStride_);
                LoadBlockTables(cursor, globalBatchId, localFullBlkTable, localSelBlkTable, curFullKvSeqLen);
            }
            // Per-query Hot candidates become the final miss counts after probing.
            if (curFullQSeqLen > 0) RefreshMatchStatus(statusLocal, cursor.Fork(), tOffset, curFullQSeqLen,
                residentMasks, localSelBlkTable, curFullKvSeqModify, mismatchNumLocal[tOffset - gmStart]);
            if (sharded_) {
                const int64_t row = int64_t(globalBatchId) * poolSize_ - firstBatchId * tiling_->statesize;
                const bool pooled = parts_ > 1 && (selKvBlockStatusGm_.GetValue(2 * row + 1) & 0xc000) == POOLED;
                auto match = [&](int part) __aicore__ {
                    MatchShard(cursor, row, part, tOffset, curFullQSeqLen, curFullKvSeqModify,
                        residentMasks, mismatchNumLocal[tOffset - gmStart]);
                };
                PipeBarrier<PIPE_ALL>();
                if (lanes_ > 1) SyncAll();
                for (int p = lane_; !pooled && p < parts_; p += lanes_) match(p);
                if (lanes_ > 1) SyncAll();
                if (lane_) return;
                const int64_t start = 2LL * tOffset * tiling_->topk;
                if (pooled || (parts_ > 1 && stageOneCopyMappingGM_.GetValue(start) == INT32_MAX))
                    match(pooled ? -1 : -2);
            }
            if (!useResident_ && curFullQSeqLen > 0) {
                LoadBlockTables(cursor, globalBatchId, localFullBlkTable, localSelBlkTable, curFullKvSeqLen);
            }

            uint64_t reusedNum = 0;
            for (int64_t seqIdx = 0; seqIdx < curFullQSeqLen; seqIdx++) {
                for (int64_t headIdx = 0; headIdx < tiling_->headnum; headIdx++) {
                    TempBufferCursor seqCursor = cursor.Fork();
                    if (pageRowStride_) seqCursor.Alloc<int32_t>((curFullQSeqLen - seqIdx - 1) * pageRowStride_);

                    int32_t globalIndex = (tOffset + seqIdx) * tiling_->headnum + headIdx;
                    const int hotCount = useResident_ ? mismatchNumLocal.GetValue(globalIndex - gmStart) : 0;
                    const bool needHot = !useResident_ || hotCount > 0;
                    if (sharded_ && needHot) {
                        statusLocal = seqCursor.Alloc<int32_t>(chunkSize_);
                        DataCopy(statusLocal, stageOneCopyMappingGM_[2LL * globalIndex * tiling_->topk], tiling_->topk);
                    }
                    CopyInTopKIndices(globalIndex);
                    LocalTensor<int32_t> selTopKIdLocal = selTopKIdxQue_.DeQue<int32_t>();

                    uint64_t mismatchNum = 0;
                    LocalTensor<uint8_t> mismatchMask, residentMask;
                    if (useResident_) residentMask = residentMasks[seqIdx * 2 * maskStride_];
                    if (needHot) {
                        mismatchMask = seqCursor.Alloc<uint8_t>(useResident_ ? maskStride_ : tiling_->topk);
                        ProcessMissMaskAndUpdateMatchTopkId(mismatchMask, selTopKIdLocal, statusLocal,
                            seqCursor.Fork(), mismatchNum, reusedNum, tiling_->topk, residentMask);
                    }

                    if (mismatchNum > 0) {
                        LocalTensor<int32_t> emptyIdxLocal = seqCursor.Current();
                        if (sharded_) emptyIdxLocal = seqCursor.Alloc<int32_t>(tiling_->topk);
                        else if (curFullKvSeqLen > poolSize_){
                            CalEmptyIdx(emptyIdxLocal, statusLocal, seqCursor.Fork(), mismatchNum, tiling_->statesize);
                            emptyIdxLocal = seqCursor.Alloc<int32_t>(tiling_->topk);
                        }
                        else{
                            emptyIdxLocal = seqCursor.Alloc<int32_t>(tiling_->topk);
                            GatherByBitMask(emptyIdxLocal, mismatchMask, selTopKIdLocal, mismatchNum, tiling_->topk);
                        }

                        ProcessMisMatchTopkId(mismatchMask, selTopKIdLocal, statusLocal, emptyIdxLocal, localFullBlkTable, localSelBlkTable, seqCursor.Fork(), globalIndex, mismatchNum, tiling_->topk);
                    }
                    if (sharded_ && needHot) {
                        reusedNum += hotCount - mismatchNum;
                        auto ids = selTopKIdLocal.ReinterpretCast<float>();
                        AscendC::Select(ids, residentMask[maskStride_], statusLocal.ReinterpretCast<float>(), ids,
                            SELMODE::VSEL_TENSOR_TENSOR_MODE, chunkSize_);
                        PipeBarrier<PIPE_V>();
                    }
                    if (useResident_) {
                        auto blocks = seqCursor.Alloc<int32_t>(chunkSize_);
                        // Hot processing reuses this row. A tight UB budget skips page retention.
                        if (needHot || !pageRowStride_) {
                            auto tmp = seqCursor.Alloc<int32_t>(chunkSize_);
                            AscendC::Adds(tmp, selTopKIdLocal,
                                residentBase_ * int32_t(tiling_->selKvBlockSize), chunkSize_);
                            PipeBarrier<PIPE_V>();
                            AscendC::Select(tmp.ReinterpretCast<float>(), residentMask[maskStride_],
                                selTopKIdLocal.ReinterpretCast<float>(), tmp.ReinterpretCast<float>(),
                                SELMODE::VSEL_TENSOR_TENSOR_MODE, chunkSize_);
                            PipeBarrier<PIPE_V>();
                            AscendC::Maxs(tmp, tmp, 0, chunkSize_);
                            PipeBarrier<PIPE_V>();
                            GatherPages(blocks, localSelBlkTable, tmp, residentBase_ + residentCols_);
                        }
                        MapSlotIdToAddress(selTopKIdLocal, blocks, residentMask, seqCursor.Fork());
                    }
                    SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
                    mismatchNumLocal.SetValue(globalIndex - gmStart, static_cast<int32_t>(mismatchNum));
                    SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
                    CopyOutTopKIndices(globalIndex, selTopKIdLocal);
                    SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
                    selTopKIdxQue_.FreeTensor(selTopKIdLocal);
                }
            }
            selKvActSeqLocal.SetValue(loopIdx, reusedNum);
            if (sharded_) continue;
            clearMtpToken(statusLocal, curFullKvSeqModify+1, statusScratch, tiling_->statesize);
            SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
            CopyOutState(loopIdx, statusLocal);
            SetWaitFlag<HardEvent::MTE3_S>(HardEvent::MTE3_S);
        }
        if (lane_) return;
        if (sharded_) SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
        CopyOutMismatchNum(gmStart, mismatchNumLocal, (gmEnd - gmStart) * sizeof(int32_t));
        CopyOutSelKvActSeq(selKvActSeqLocal);
    }

    __aicore__ inline void CopyOutState(int64_t loopIdx, LocalTensor<int32_t>& writeOutBlockStatLocal){
        DataCopyExtParams dataCopyParBlkStat{
        static_cast<uint16_t>(1), static_cast<uint32_t>(selBlockStatUb_), 0, 0, 0};
        DataCopyPad(selKvBlockStatusGm_[loopIdx * selBlockStatUb_ / sizeof(int32_t)], writeOutBlockStatLocal, dataCopyParBlkStat);
    }

    __aicore__ inline void CopyOutSelKvActSeq(LocalTensor<int32_t>& selKvActSeqLocal){
        DataCopyExtParams dataCopyParSeqLen{
            static_cast<uint16_t>(1), static_cast<uint32_t>(stageOneLoopNum_ * sizeof(int32_t)), 0, 0, 0};
        DataCopyPad(selKvActualSeqGm_, selKvActSeqLocal, dataCopyParSeqLen);
    }

    __aicore__ inline void CopyOutMismatchNum(int64_t gmStart, LocalTensor<int32_t>& mismatchNumUb, int64_t ubBytes){
        DataCopyExtParams dataCopyParams{
            static_cast<uint16_t>(1), static_cast<uint32_t>(ubBytes), 0, 0, 0};
        DataCopyPad(mismatchNumArrayGm_[gmStart], mismatchNumUb, dataCopyParams);
    }

    __aicore__ inline void CopyOutStageOneCopyMapping(int64_t bshIdx, LocalTensor<int32_t>& stageOneAddressMappingLocal){
        int64_t gmOffset = bshIdx * offsetOutputUb_ / sizeof(int32_t);
        DataCopyExtParams dataCopyParAddrMapping{
        static_cast<uint16_t>(1), static_cast<uint32_t>(offsetOutputUb_), 0, 0, 0};
        DataCopyPad(stageOneCopyMappingGM_[gmOffset], stageOneAddressMappingLocal, dataCopyParAddrMapping);
    }

    __aicore__ inline void InitStageOneCopyMapping(TempBufferCursor cursor, int64_t tOffset, int64_t qlen){
        if (lane_) return;
        int64_t nums = offsetOutputUb_ / sizeof(int32_t);
        int64_t gmOffset = tOffset * tiling_->headnum * nums;
        LocalTensor<int32_t> topkIdToIdxMap = cursor.Alloc<int32_t>(nums);
        AscendC::Duplicate(topkIdToIdxMap, INVALID_SLOT, nums);
        DataCopyExtParams dataCopyParAddrMapping{
        static_cast<uint16_t>(1), static_cast<uint32_t>(nums * sizeof(int32_t)), 0, 0, 0};
        SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
        for(int32_t idx = 0; idx<qlen; idx++){
            DataCopyPad(stageOneCopyMappingGM_[gmOffset + idx * tiling_->headnum * nums], topkIdToIdxMap, dataCopyParAddrMapping);
        }
    }

    __aicore__ inline void CopyOutTopKIndices(int64_t globalOffset, LocalTensor<int32_t>& selTopKIdLocal){
        int64_t gmOffset = globalOffset * tiling_->topk;
        DataCopyExtParams dataCopyTopkIdx{
            static_cast<uint16_t>(1), static_cast<uint32_t>(tiling_->topk * sizeof(int32_t)), 0, 0, 0};
        DataCopyPad(selTopKIndicesGm_[gmOffset], selTopKIdLocal, dataCopyTopkIdx);

    }

private:
    TPipe* pipe_;
    const AvsgMatchTilingData* tiling_;

    // Stage One
    int32_t stageOneLoopNum_ = 0;

    int32_t blkIdx_ = -1;

    int32_t selTopKIdxUb_ = 0;
    int32_t selBlockStatUb_ = 0;
    int32_t selKvActSeqUb_ = 0;
    int32_t tmpbuffUb_ = 0;
    int32_t offsetOutputUb_ = 0;
    int32_t chunkSize_ = tiling_->topk;
    int32_t poolSize_ = tiling_->selMaxBlockNum * tiling_->selKvBlockSize;

    constexpr static int64_t HASH_ENTRY_FIELDS = 2;
    constexpr static int64_t MAX_PROBE_RETRIES = 3;
    constexpr static int64_t MAX_RECORD_LIFETIME = 8; // (0~127)
    constexpr static int32_t HASH_PRIME_MULTIPLIER = 2039;   // �������������� topkId �� hashId ӳ��
    constexpr static int32_t HASH_STRIDE_MULTIPLIER = 7;      // Hash stride multiplier before masking and low-bit clearing.
    constexpr static int32_t HASH_INDEX_MASK = 0x00FFFFFF;
    constexpr static int32_t HASH_INDEX_SIGN_BIT = 0x00800000;

    // ��ϣ�� entry λ���� �� ͳһ���� record λ����ƫ��
    // entry: [record:8 | tokenId:24], [fingerprint | cacheSlot].
    // Reinitialize persisted tables when migrating from the old layout.
    int32_t RECORD_BIT_WIDTH = AscendC::AscendCUtils::GetBitSize(sizeof(int8_t));    // 8
    int32_t RECORD_SHIFT_BITS = AscendC::AscendCUtils::GetBitSize(sizeof(int32_t))   // 32
                                - RECORD_BIT_WIDTH;                                    // = 24

    const bool sharded_ = TILING_KEY_IS(1);
    const int lanes_ = TILING_KEY_IS(0) ? 1 : GetBlockNum() / Std::max(int64_t(1), tiling_->stageOneUsedCoreNum);
    const int lane_ = GetBlockIdx() % lanes_, parts_ = sharded_ ? poolSize_ / tiling_->statesize : 1;

    const bool useResident_ = tiling_->residentMaxBlockNum != 0;
    GlobalTensor<int32_t> residentGm_;
    const int32_t maskStride_ = CeilAlign(int32_t(tiling_->topk / 8), UB_BLOCK_ALIGN_BYTES);
    const int32_t residentBase_ = CeilAlign(int32_t(tiling_->selMaxBlockNum), int32_t(UB_BLOCK_ALIGN_BYTES / sizeof(int32_t)));
    int32_t residentCols_ = 0;
    int32_t pageRowStride_ = 0;
    GlobalTensor<int32_t> selKvBlockTableGm_;
    GlobalTensor<int32_t> selKvBlockStatusGm_;
    GlobalTensor<int32_t> selTopKIndicesGm_;
    GlobalTensor<int32_t> fullKvBlockTableGm_;
    GlobalTensor<int32_t> fullKvActualSeqGm_;
    GlobalTensor<int32_t> fullQActualSeqGm_;
    GlobalTensor<int32_t> selKvActualSeqGm_;

    GlobalTensor<int32_t> stageOneCopyMappingGM_;
    GlobalTensor<int32_t> mismatchNumArrayGm_;

    LocalTensor<int32_t> freeBufLocal_;

    TQue<QuePosition::VECIN, 1> selTopKIdxQue_;
    TBuf<QuePosition::VECCALC> workBuf_;

};

} // namespace AvsgMatchNs
#endif // AVSG_MATCH_SPLIT_BS_REUSE_VEC_H
