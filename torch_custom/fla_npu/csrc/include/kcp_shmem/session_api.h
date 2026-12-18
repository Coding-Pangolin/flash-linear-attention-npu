// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <stddef.h>
#include <stdint.h>
#include "stable/workspace.h"

#ifdef __cplusplus
extern "C" {
#endif

enum { KCP_HOST_ABI_VERSION = 4 };

typedef struct {
    int32_t device;
    uint32_t rank;
    uint32_t world;
    uint32_t heads;
    uint32_t transport;
    uint32_t exchange_mode;
    uintptr_t stream;
} KcpHostConfig;

/* Numeric DAV architecture, mode/transport bits indexed by their IDs. */
typedef struct {
    uint32_t arch;
    uint32_t layout_version;
    uint32_t default_exchange_mode;
    uint32_t supported_exchange_mask;
    uint32_t supported_transport_mask;
    uint32_t supports_training_caches;
    uint32_t descriptor_words;
    uint32_t alignment_bytes;
    uint64_t window_bytes;
    uint64_t heap_bytes;
} KcpForwardPlan;

typedef struct {
    uintptr_t address;
    uint64_t words;
    uint32_t rank;
    uint32_t world;
    uint32_t heads;
    uint32_t exchange_mode;
    uint32_t epoch;
    FlaWorkspace* workspace;
} KcpHostSubmission;

uint32_t kcp_host_abi_version(void);
const char* kcp_host_last_error(void);
/* Read-only. No stream or active session required. Mode zero selects the backend default. */
int kcp_host_plan_forward(const KcpHostConfig* config, KcpForwardPlan* plan);
size_t kcp_host_uid_size(void);
int kcp_host_get_uid(uint8_t* uid, size_t size);
int kcp_host_preflight(const KcpHostConfig* config, const int64_t* rank_to_pe);
/* All PEs call create with the same UID, geometry and PE map. The caller owns
 * the ACL device binding and keeps the stream alive through destroy. */
int kcp_host_create(const KcpHostConfig* config, const int64_t* rank_to_pe,
    const uint8_t* uid, size_t uid_size, int64_t* session);
/* Match every successful begin with finish. Commit the epoch only if the
 * launcher accepted the operation. The descriptor lives until destroy. */
int kcp_host_begin(int64_t session, int32_t device,
    uintptr_t stream, KcpHostSubmission* submission);
void kcp_host_finish(int64_t session, int submitted);
/* A host-only snapshot of accepted epochs, limit, cache bytes and allocation count. */
int kcp_host_stats(int64_t session, uint64_t stats[4]);
int kcp_host_seal(int64_t session);
/* A zero return means the stream drained. Check completion_status separately
 * for a kernel protocol error. The caller coordinates successful drains across
 * all PEs before entering collective destroy. */
int kcp_host_drain(int64_t session, int* completion_status);
/* Flush the launcher queue and agree on a clean drain on every PE before
 * reset. Agree again on reset success before submitting the next epoch. */
int kcp_host_reset_window(int64_t session);
void kcp_host_poison(int64_t session);
int kcp_host_destroy(int64_t session);
int kcp_host_read_context(int64_t session, int64_t* words, size_t count);

#ifdef __cplusplus
}
#endif
