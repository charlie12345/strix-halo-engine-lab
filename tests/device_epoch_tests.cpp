// Host contract of the device epoch descriptor (strix/exec/device_epoch.hpp): fixed layout, slot double
// buffering, width buckets and graph keys, row forest validation and the completion record rules.
#include "strix/exec/device_epoch.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <set>
#include <string_view>
#include <vector>

namespace {

using namespace strix::exec;

int failures = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL %s\n", what);
    }
}

void expect_error(const char* error, std::string_view fragment, const char* what) {
    const bool ok = error != nullptr && std::string_view(error).find(fragment) != std::string_view::npos;
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL %s (got: %s)\n", what, error ? error : "no error");
    }
}

constexpr DeviceEpochLimits kLimits{8U, 1000U, 4096U};

// Compile-time contract: buckets, slots and keys.
static_assert(device_epoch_width(1) == 1 && device_epoch_width(2) == 2 && device_epoch_width(3) == 4 &&
              device_epoch_width(5) == 8 && device_epoch_width(9) == 12 && device_epoch_width(13) == 16 &&
              device_epoch_width(17) == 24 && device_epoch_width(25) == 32 && device_epoch_width(32) == 32);
static_assert(device_epoch_width(0) == 0 && device_epoch_width(33) == 0 && device_epoch_width(64) == 0);
static_assert(device_epoch_is_width(12) && device_epoch_is_width(24) && !device_epoch_is_width(3) &&
              !device_epoch_is_width(0) && !device_epoch_is_width(64));
static_assert(device_epoch_slot(0) == 0 && device_epoch_slot(1) == 1 && device_epoch_slot(2) == 0 &&
              device_epoch_slot(~std::uint64_t{0}) == 1);
static_assert(kDeviceEpochAbi != 0U && kDeviceEpochGraphs == 16U);
static_assert(select_device_epoch_graph(7U, 5U, 9U) == DeviceEpochGraphKey{7U, kDeviceEpochAbi, 12U, 1U});
static_assert(select_device_epoch_graph(7U, 5U, 9U).valid() && !select_device_epoch_graph(7U, 5U, 40U).valid() &&
              !select_device_epoch_graph(0U, 5U, 9U).valid());
static_assert(device_epoch_token_offset(0, 0) == 896 && device_epoch_position_offset(0, 0) == 384 &&
              device_epoch_token_offset(1, 3) == 1280 + 896 + 12 && device_epoch_position_offset(1, 3) == 1280 + 384 + 24 &&
              device_epoch_completion_offset(1) == 1280 + 64);

void test_layout() {
    // A heap pair keeps the 128-byte alignment and the two slots never share a line.
    const auto pair = std::make_unique<DeviceEpochPair>();
    const auto base = reinterpret_cast<std::uintptr_t>(pair.get());
    expect(base % kDeviceEpochAlignment == 0U, "pair is 128-byte aligned");
    expect(reinterpret_cast<std::uintptr_t>(&pair->slot[1]) - base == sizeof(DeviceEpochPacket), "slot stride");
    expect(reinterpret_cast<std::uintptr_t>(&pair->slot[1].input_tokens[3]) - base == device_epoch_token_offset(1, 3),
           "token operand offset");
    expect(reinterpret_cast<std::uintptr_t>(&pair->slot[1].positions[3]) - base == device_epoch_position_offset(1, 3),
           "position operand offset");
    expect(reinterpret_cast<std::uintptr_t>(&pair->slot[1].completion) - base == device_epoch_completion_offset(1),
           "completion offset");
    expect(reinterpret_cast<std::uintptr_t>(&pair->slot[0].positions[0]) % alignof(std::uint64_t) == 0U,
           "positions are u64 aligned");
}

void test_graph_keys() {
    // Every (slot, bucket) has a distinct dense index; every row count selects the smallest bucket.
    std::set<std::uint32_t> seen;
    for (std::uint64_t epoch = 0; epoch < 2U; ++epoch)
        for (const auto width : kDeviceEpochWidths) {
            const auto key = select_device_epoch_graph(11U, epoch, width);
            expect(key.valid() && key.index() < kDeviceEpochGraphs, "key index in range");
            seen.insert(key.index());
        }
    expect(seen.size() == kDeviceEpochGraphs, "dense key indices are distinct");
    for (std::uint32_t rows = 1; rows <= 32U; ++rows) {
        const auto width = device_epoch_width(rows);
        expect(width >= rows && device_epoch_is_width(width), "bucket holds the rows");
        const auto index = device_epoch_width_index(rows);
        expect(index == 0U || kDeviceEpochWidths[index - 1U] < rows, "bucket is the smallest");
        // Alternating epochs alternate the slot and keep the bucket: two programs per width in steady state.
        expect(select_device_epoch_graph(3U, 10U, rows).index() + kDeviceEpochWidthCount ==
                   select_device_epoch_graph(3U, 11U, rows).index(), "slot alternates the key");
        expect(select_device_epoch_graph(3U, 10U, rows) == select_device_epoch_graph(3U, 12U, rows),
               "same parity replays the same program");
    }
    expect(select_device_epoch_graph(3U, 0U, 4U) != select_device_epoch_graph(4U, 0U, 4U), "execution identity is keyed");
}

struct Rows {
    std::vector<std::uint32_t> lanes, tokens;
    std::vector<std::uint64_t> positions;
    std::vector<std::uint8_t> parents;
    [[nodiscard]] DeviceEpochRows view() const { return {lanes, positions, tokens, parents}; }
};

// Lane 2: a root at 100 with two children (a two-leaf tree) and one grandchild; lane 5: a linear window.
Rows tree_rows() {
    Rows r;
    r.lanes = {2U, 2U, 2U, 2U, 5U, 5U, 5U};
    r.positions = {100U, 101U, 101U, 102U, 40U, 41U, 42U};
    r.tokens = {7U, 8U, 9U, 10U, 11U, 12U, 13U};
    r.parents = {kDeviceEpochNoParent, 0U, 0U, 2U, kDeviceEpochNoParent, 4U, 5U};
    return r;
}

void test_write_and_validate() {
    DeviceEpochPacket packet{};
    const auto rows = tree_rows();
    const DeviceEpochSelectors selectors{1U, 3U, 0U, 900U};
    // The completion record of the slot's previous epoch survives the input write.
    packet.completion.sequence = 41U;
    packet.completion.accepted_rows = 3U;
    expect(write_device_epoch_packet(packet, 42U, rows.view(), selectors, kLimits) == nullptr, "tree packet is valid");
    expect(packet.header.abi == kDeviceEpochAbi && packet.header.active_rows == 7U && packet.header.width == 8U &&
           packet.header.gdn_bank_parity == 1U && packet.header.shortlist_mode == 3U && packet.header.epoch == 42U &&
           packet.header.output_ring_seq == 900U, "header fields");
    expect(packet.completion.sequence == 41U && packet.completion.accepted_rows == 3U, "completion record untouched");
    expect(device_epoch_graph_key(5U, packet) == select_device_epoch_graph(5U, 42U, 7U), "packet key equals selector");
    for (std::uint32_t r = 7; r < kDeviceEpochMaxRows; ++r)
        expect(packet.lane_ids[r] == kDeviceEpochNoLane && packet.parent_row[r] == kDeviceEpochNoParent &&
               packet.positions[r] == 0U && packet.input_tokens[r] == 0U, "padding rows are inert");

    // Tree visibility: the row and its ancestors only.
    expect(device_epoch_ancestors(packet, 0) == 0b0000001U, "root sees itself");
    expect(device_epoch_ancestors(packet, 1) == 0b0000011U, "first child sees the root");
    expect(device_epoch_ancestors(packet, 3) == 0b0001101U, "grandchild skips its uncle");
    expect(device_epoch_ancestors(packet, 6) == 0b1110000U, "linear lane sees its window");
    expect(device_epoch_ancestors(packet, 7) == 0U, "padding sees nothing");
    expect(device_epoch_depth(packet) == 3U, "deepest path");

    // Without parents every row is a root, so two rows of one lane are refused and distinct lanes pass.
    Rows flat;
    flat.lanes = {0U, 1U, 2U};
    flat.positions = {5U, 6U, 7U};
    flat.tokens = {1U, 2U, 3U};
    expect(write_device_epoch_packet(packet, 0U, flat.view(), {}, kLimits) == nullptr, "one root per lane");
    expect(packet.header.width == 4U && device_epoch_depth(packet) == 1U, "flat cohort width");
    flat.lanes = {0U, 0U, 2U};
    expect_error(write_device_epoch_packet(packet, 0U, flat.view(), {}, kLimits), "two root rows", "duplicate root");
}

void test_rejections() {
    DeviceEpochPacket packet{};
    const DeviceEpochSelectors selectors{};
    const auto write = [&](const Rows& r, const DeviceEpochSelectors& s = {}) {
        return write_device_epoch_packet(packet, 4U, r.view(), s, kLimits);
    };
    auto rows = tree_rows();
    rows.lanes[1] = 8U;
    expect_error(write(rows), "lane id", "lane bound");
    rows = tree_rows();
    rows.positions[6] = 4096U;
    expect_error(write(rows), "position", "context bound");
    rows = tree_rows();
    rows.tokens[2] = 1000U;
    expect_error(write(rows), "input token", "vocabulary bound");
    rows = tree_rows();
    rows.parents[1] = 1U;
    expect_error(write(rows), "earlier row", "self parent");
    rows = tree_rows();
    rows.parents[5] = 0U;
    expect_error(write(rows), "another lane", "cross-lane parent");
    rows = tree_rows();
    rows.positions[3] = 105U;
    expect_error(write(rows), "follow its parent", "position chain");
    rows = tree_rows();
    expect_error(write(rows, {2U, 0U, 0U, 0U}), "bank parity", "parity range");
    expect_error(write(rows, {0U, 0U, 2U, 0U}), "flags", "unknown flag");
    rows.positions.pop_back();
    expect_error(write(rows), "tables disagree", "ragged tables");
    Rows wide;
    wide.lanes.assign(33U, 0U);
    wide.positions.assign(33U, 0U);
    wide.tokens.assign(33U, 0U);
    expect_error(write(wide), "widest program", "33 rows have no bucket");
    expect_error(write(Rows{}), "tables disagree", "empty epoch");

    // A device-resolved input needs its flag.
    rows = tree_rows();
    rows.tokens[4] = kDeviceEpochDeviceInput;
    expect_error(write(rows), "input token", "placeholder without flag");
    expect(write(rows, {0U, 0U, device_epoch_device_inputs, 0U}) == nullptr, "placeholder with flag");

    // Tampering after a valid write is caught by the validator alone.
    rows = tree_rows();
    expect(write(rows, selectors) == nullptr, "baseline");
    auto bad = packet;
    bad.header.abi ^= 1U;
    expect_error(device_epoch_packet_error(bad, kLimits), "ABI", "abi mismatch");
    bad = packet;
    bad.header.width = 16U;
    expect_error(device_epoch_packet_error(bad, kLimits), "smallest bucket", "oversized bucket");
    bad = packet;
    bad.header.width = 7U;
    expect_error(device_epoch_packet_error(bad, kLimits), "program bucket", "non-bucket width");
    bad = packet;
    bad.header.active_rows = 0U;
    expect_error(device_epoch_packet_error(bad, kLimits), "active rows", "no rows");
    bad = packet;
    bad.lane_ids[20] = 1U;
    expect_error(device_epoch_packet_error(bad, kLimits), "padding", "live padding");
}

void test_step_block_interop() {
    // The same forest through a step block gives the same packet bytes as the direct row tables.
    const auto rows = tree_rows();
    const auto block = std::make_unique<StepBlock>();
    std::memset(block.get(), 0, sizeof(StepBlock));
    block->h.rows = 8U;
    for (std::uint32_t r = 0; r < 7U; ++r) {
        auto& row = block->row[r];
        row.token = rows.tokens[r];
        row.position = static_cast<std::uint32_t>(rows.positions[r]);
        row.slot = rows.lanes[r];
        row.parent = rows.parents[r] == kDeviceEpochNoParent ? kStepNoParent : rows.parents[r];
        row.flags = step_valid;
    }
    const DeviceEpochSelectors selectors{0U, 0U, 0U, 12U};
    DeviceEpochPacket direct{}, from_block{};
    expect(write_device_epoch_packet(direct, 9U, rows.view(), selectors, kLimits) == nullptr, "direct write");
    expect(write_device_epoch_packet(from_block, 9U, *block, selectors, kLimits) == nullptr, "step block write");
    expect(std::memcmp(&direct, &from_block, sizeof(DeviceEpochPacket)) == 0, "step block and row tables agree bytewise");

    block->row[3].flags = 0U;  // a hole before later valid rows
    expect_error(write_device_epoch_packet(from_block, 9U, *block, selectors, kLimits), "valid prefix", "row hole");
    block->row[3].flags = step_valid;
    block->row[2].parent = 5U;
    expect_error(write_device_epoch_packet(from_block, 9U, *block, selectors, kLimits), "earlier row", "forward parent");
}

void test_completion() {
    DeviceEpochPacket packet{};
    const auto rows = tree_rows();
    expect(write_device_epoch_packet(packet, 42U, rows.view(), {1U, 0U, 0U, 900U}, kLimits) == nullptr, "packet");
    DeviceEpochCompletion done{};
    done.sequence = 43U;
    done.output_ring_seq = 905U;
    done.stop_rows = 0b1000000U;
    done.active_rows = 7U;
    done.accepted_rows = 5U;
    done.next_active_rows = 9U;
    done.next_width = 12U;
    done.gdn_bank_parity = 0U;
    expect(device_epoch_completed(done, 42U) && !device_epoch_completed(done, 41U) && !device_epoch_completed(done, 43U),
           "sequence names exactly one epoch");
    expect(device_epoch_completion_error(packet, done) == nullptr, "consistent completion");

    auto bad = done;
    bad.sequence = 41U;  // the slot still holds its previous epoch (epoch 40)
    expect_error(device_epoch_completion_error(packet, bad), "another epoch", "stale record");
    bad = done;
    bad.sequence = 0U;
    expect_error(device_epoch_completion_error(packet, bad), "another epoch", "never completed");
    bad = done;
    bad.status = 32U;
    expect_error(device_epoch_completion_error(packet, bad), "device status", "device status");
    bad = done;
    bad.active_rows = 8U;
    expect_error(device_epoch_completion_error(packet, bad), "row count", "row count");
    bad = done;
    bad.accepted_rows = 8U;
    expect_error(device_epoch_completion_error(packet, bad), "accepted more", "accepted bound");
    bad = done;
    bad.output_ring_seq = 906U;
    expect_error(device_epoch_completion_error(packet, bad), "ring cursor", "ring cursor");
    bad = done;
    bad.output_ring_seq = 899U;
    expect_error(device_epoch_completion_error(packet, bad), "ring cursor", "ring cursor went back");
    bad = done;
    bad.stop_rows = std::uint64_t{1} << 7U;
    expect_error(device_epoch_completion_error(packet, bad), "stop row", "inactive stop row");
    bad = done;
    bad.gdn_bank_parity = 1U;
    expect_error(device_epoch_completion_error(packet, bad), "other bank", "bank did not flip");
    bad = done;
    bad.next_width = 16U;
    expect_error(device_epoch_completion_error(packet, bad), "continuation width", "continuation bucket");
    bad = done;
    bad.next_active_rows = 0U;
    expect_error(device_epoch_completion_error(packet, bad), "continuation width", "width without rows");
    bad.next_width = 0U;
    expect(device_epoch_completion_error(packet, bad) == nullptr, "no continuation");
}

// Two-slot steady state: the host reads epoch t - 1's record while epoch t runs and before epoch t + 1 is
// written into the same slot; the record it reads is never the one a later epoch replaces.
void test_double_buffer_sequence() {
    const auto pair = std::make_unique<DeviceEpochPair>();
    std::memset(pair.get(), 0, sizeof(DeviceEpochPair));
    std::uint64_t ring = 0;
    std::uint32_t parity = 0;
    std::uint64_t host_read = 0;  // epochs whose record the host has read
    for (std::uint64_t epoch = 0; epoch < 64U; ++epoch) {
        auto& slot = pair->slot[device_epoch_slot(epoch)];
        // Before reusing the slot the host must have read the record of epoch - 2 that lives in it.
        if (epoch >= 2U) {
            expect(device_epoch_completed(slot.completion, epoch - 2U), "slot holds epoch - 2 before reuse");
            expect(host_read >= epoch - 1U, "host read epoch - 2 before the slot is rewritten");
        }
        const std::uint32_t lane = 0U, token = static_cast<std::uint32_t>(epoch % 997U);
        const std::uint64_t position = epoch;
        expect(write_device_epoch_packet(slot, epoch, DeviceEpochRows{{&lane, 1U}, {&position, 1U}, {&token, 1U}, {}},
                   {parity, 0U, 0U, ring}, kLimits) == nullptr, "epoch input");
        expect(select_device_epoch_graph(1U, epoch, 1U).slot == device_epoch_slot(epoch), "program reads this slot");
        // While this epoch "runs" the host reads the previous epoch from the other slot.
        if (epoch >= 1U) {
            const auto& previous = pair->slot[device_epoch_slot(epoch - 1U)];
            expect(device_epoch_completion_error(previous, previous.completion) == nullptr, "previous epoch readable");
            host_read = epoch;
        }
        // Device completion of this epoch: one accepted row, state committed into the other bank.
        slot.completion = DeviceEpochCompletion{0U, ring + 1U, 0U, 0U, 1U, 1U, 1U, 1U, parity ^ 1U, {0U, 0U}};
        slot.completion.sequence = epoch + 1U;
        ring += 1U;
        parity ^= 1U;
    }
    expect(ring == 64U && parity == 0U, "ring and bank advance once per epoch");
}

}  // namespace

int main() {
    test_layout();
    test_graph_keys();
    test_write_and_validate();
    test_rejections();
    test_step_block_interop();
    test_completion();
    test_double_buffer_sequence();
    if (failures != 0) {
        std::fprintf(stderr, "device epoch tests: %d failure(s)\n", failures);
        return 1;
    }
    std::puts("device epoch tests passed");
    return 0;
}
