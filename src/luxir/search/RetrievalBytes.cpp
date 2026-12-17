// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Returned values of bytes columns (vectors and column-only strings) on a
// cached image: only the requested docs' bytes are read, in the batch's rounds.

#include "RetrievalOrdinalArrays.h"

#include "SearchRequest.h"
#include "luxir/reader/DocsReader.h"
#include "luxir/reader/MonotonicPoints.h"

namespace luxir {

struct RetrievalBatch::BytesRun {
  PostingsReader& reader;
  const DecodedFieldRecord& field;
  BytesOutput output;
  RankedRows ranked; // Present rows and their doc ranks, in doc order.
  std::pmr::vector<std::pair<uint64_t, uint64_t>> values; // Value ranks [first, past) of each ranked row.
  std::pmr::vector<uint64_t> wanted; // Distinct, increasing ranks whose byte ends are read.
  std::pmr::vector<int64_t> ends;    // The byte end of each rank in wanted.

  BytesRun(PostingsReader& reader, const DecodedFieldRecord& field, BytesOutput output,
           std::pmr::memory_resource& memory)
      : reader(reader), field(field), output(std::move(output)), ranked(&memory), values(&memory),
        wanted(&memory), ends(&memory) {}
};

struct RetrievalBatch::BytesState {
  std::pmr::list<BytesRun> runs;
  explicit BytesState(std::pmr::memory_resource& memory) : runs(&memory) {}
};

void RetrievalBatch::DeleteBytes::operator()(BytesState* state) const noexcept { delete state; }

void RetrievalBatch::enqueueBytes(PostingsReader& reader, const DecodedFieldRecord& field,
                                  std::span<const uint32_t> rows, std::span<const segdoc> docs, BytesOutput output) {
  BytesRun run(reader, field, std::move(output), scratch);
  DocsReader present(reader, field);
  run.ranked.reserve(rows.size());
  if (present.allRows()) {
    for (auto row : rows) {
      int32_t doc = docs[row].docId();
      if (doc >= present.docsWithField()) break;
      run.ranked.push_back({row, (uint32_t)doc});
    }
  } else {
    auto iter = present.bitmapIterator();
    int32_t found = -1;
    for (auto row : rows) {
      int32_t doc = docs[row].docId();
      if (found < doc) found = iter.advance(doc);
      if (found == doc) run.ranked.push_back({row, (uint32_t)iter.rank()});
    }
  }
  if (run.ranked.empty()) return;
  std::lock_guard lock(mutex);
  if (!bytes) bytes.reset(new BytesState(scratch));
  bytes->runs.push_back(std::move(run));
}

// Reads the endpoints at `ranks` (increasing, distinct, ending with the last
// one) of every run's monotonic sidecar, descriptors first, each in one stage.
template<class Rank, class Run>
void RetrievalBatch::readEnds(std::span<Run> runs) {
  struct Descriptor {
    size_t run;
    Rank block;
  };
  struct Window {
    size_t run;
    NumBlockInfo info;
    LinearPack::Window extent;
    size_t first, end; // Indexes into the run's ranks.
  };
  std::pmr::vector<Descriptor> descriptors(&scratch);
  std::pmr::vector<NumBlockInfo> infos(&scratch);
  for (size_t i = 0; i < runs.size(); ++i) {
    Rank last = 0;
    bool any = false;
    for (auto rank : *runs[i].ranks) {
      Rank block = (Rank)(rank / NumColumnFormat::BLOCK_SIZE);
      if (!any || block != last) descriptors.push_back({i, block});
      last = block;
      any = true;
    }
  }
  infos.resize(descriptors.size());
  auto whole = [](const auto&) { return std::optional<std::array<Descriptor, 2>>(); };
  readArrayStage(std::span<const Descriptor>(descriptors), [&](const Descriptor& read) {
    auto& run = runs[read.run];
    return run.core->part(run.points.descriptors(), PartKind::COLUMN_INDEX)
        .subrange(run.points.descriptorOffset(read.block), sizeof(NumBlockInfo));
  }, [&](const Descriptor& read, ReadView view) {
    memcpy(&infos[&read - descriptors.data()], view.data(), sizeof(NumBlockInfo));
  }, whole);

  std::pmr::vector<Window> windows(&scratch);
  size_t next = 0;
  for (size_t i = 0; i < runs.size(); ++i) {
    std::pmr::vector<Rank> ranks(runs[i].ranks->begin(), runs[i].ranks->end(), &scratch);
    runs[i].points.walk(std::span<const Rank>(ranks), [&](Rank block) -> const NumBlockInfo& {
      assert(descriptors[next].run == i && descriptors[next].block == block);
      unused(block);
      return infos[next++];
    }, [&](Rank, const NumBlockInfo& info, LinearPack::Window extent, size_t first, size_t end) {
      windows.push_back({i, info, extent, first, end});
      return true;
    });
  }
  auto keep = [](const auto&) { return std::optional<std::array<Window, 2>>(); };
  readArrayStage(std::span<const Window>(windows), [&](const Window& window) {
    auto& run = runs[window.run];
    return run.core->part(run.points.payload(), PartKind::COLUMN_INDEX)
        .subrange(window.info.payloadOffset() + window.extent.offset, window.extent.bytes);
  }, [&](const Window& window, ReadView view) {
    auto& run = runs[window.run];
    NumericPointBlock::decode(window.info, view, window.extent, [&](auto read) {
      for (size_t i = window.first; i < window.end; ++i) {
        (*run.results)[i] = read((*run.ranks)[i] % NumColumnFormat::BLOCK_SIZE);
      }
    });
  }, keep);
}

void RetrievalBatch::resolveBytes() try {
  auto state = std::move(bytes);
  auto& runs = state->runs;

  // Multi-valued runs: each doc's value ranks, from the end value ranks.
  struct Ends {
    SegmentCore* core;
    MonotonicPoints<uint32_t> points;
    const std::pmr::vector<uint32_t>* ranks;
    std::pmr::vector<int64_t>* results;
  };
  std::pmr::list<std::pmr::vector<uint32_t>> docRanks(&scratch);
  std::pmr::list<std::pmr::vector<int64_t>> valueEnds(&scratch);
  std::pmr::vector<Ends> multi(&scratch);
  std::pmr::vector<BytesRun*> multiRuns(&scratch);
  for (auto& run : runs) {
    auto ends = run.field.endValueRanks();
    if (!ends) continue;
    auto context = segmentReadContext(run.reader.core(), run.field, ends.location.filenum());
    MonotonicPoints<uint32_t> points(ends, (uint32_t)run.field.docsWithField, context);
    auto& ranks = docRanks.emplace_back();
    points.endpointRanks(run.ranked.size(), [&](size_t i) { return run.ranked[i].index; },
                         [&](uint32_t rank) { ranks.push_back(rank); });
    auto& results = valueEnds.emplace_back(ranks.size());
    multi.push_back({&run.reader.core(), points, &ranks, &results});
    multiRuns.push_back(&run);
  }
  if (!multi.empty()) readEnds<uint32_t>(std::span(multi));
  for (size_t i = 0; i < multi.size(); ++i) {
    auto& run = *multiRuns[i];
    auto& ranks = *multi[i].ranks;
    auto& results = *multi[i].results;
    typename MonotonicPoints<uint32_t>::Check check(multi[i].points, run.field.numValues,
                                                    MonotonicPoints<uint32_t>::Increment::ONE);
    for (size_t k = 0; k < ranks.size(); ++k) check.observe(ranks[k], results[k]);
    check.finish();
    auto endAt = [&](uint32_t rank) {
      return (uint64_t)results[std::ranges::lower_bound(ranks, rank) - ranks.begin()];
    };
    run.values.reserve(run.ranked.size());
    for (auto row : run.ranked) {
      run.values.emplace_back(row.index ? endAt(row.index - 1) : 0, endAt(row.index));
    }
  }

  // Variable-size runs: the byte ends around each wanted value. Value ranks are
  // 64 bit, and equal ends are empty values.
  struct ByteEnds {
    SegmentCore* core;
    MonotonicPoints<uint64_t> points;
    const std::pmr::vector<uint64_t>* ranks;
    std::pmr::vector<int64_t>* results;
  };
  std::pmr::vector<ByteEnds> variable(&scratch);
  std::pmr::vector<BytesRun*> variableRuns(&scratch);
  for (auto& run : runs) {
    if (run.values.empty()) {
      run.values.reserve(run.ranked.size());
      for (auto row : run.ranked) run.values.emplace_back(row.index, (uint64_t)row.index + 1);
    }
    const auto& column = *run.field.bytesColumn();
    if (!column.endOffsets) continue;
    auto context = segmentReadContext(run.reader.core(), run.field, column.endOffsets.location.filenum());
    uint64_t count = (uint64_t)run.field.numValues;
    MonotonicPoints<uint64_t> points(column.endOffsets, count, context);
    auto add = [&](uint64_t rank) {
      if (run.wanted.empty() || rank > run.wanted.back()) run.wanted.push_back(rank);
    };
    for (auto [first, past] : run.values) {
      if (past > count || first > past) context.invalid("value rank outside the column");
      if (first < past && first) add(first - 1);
      for (uint64_t rank = first; rank < past; ++rank) add(rank);
    }
    add(count - 1); // Checked against the values part, as the direct path does on open.
    run.ends.resize(run.wanted.size());
    variable.push_back({&run.reader.core(), points, &run.wanted, &run.ends});
    variableRuns.push_back(&run);
  }
  if (!variable.empty()) readEnds<uint64_t>(std::span(variable));
  for (size_t i = 0; i < variable.size(); ++i) {
    auto& run = *variableRuns[i];
    typename MonotonicPoints<uint64_t>::Check check(variable[i].points,
        (int64_t)run.field.bytesColumn()->values.bytes, MonotonicPoints<uint64_t>::Increment::ZERO);
    for (size_t k = 0; k < run.wanted.size(); ++k) check.observe(run.wanted[k], run.ends[k]);
    check.finish();
  }

  struct Value {
    BytesRun* run;
    uint32_t row;
    int64_t index, count;
    uint64_t start, bytes;
  };
  std::pmr::vector<Value> reads(&scratch);
  for (auto& run : runs) {
    const auto& column = *run.field.bytesColumn();
    int32_t stride = column.endOffsets ? -1 : run.field.bytesStride();
    auto endAt = [&](uint64_t rank) {
      return (uint64_t)run.ends[std::ranges::lower_bound(run.wanted, rank) - run.wanted.begin()];
    };
    for (size_t i = 0; i < run.ranked.size(); ++i) {
      auto [first, past] = run.values[i];
      for (uint64_t rank = first; rank < past; ++rank) {
        uint64_t start = stride >= 0 ? rank * stride : rank ? endAt(rank - 1) : 0;
        uint64_t end = stride >= 0 ? start + stride : endAt(rank);
        reads.push_back({&run, run.ranked[i].row, (int64_t)(rank - first), (int64_t)(past - first),
                         start, end - start});
      }
    }
  }
  auto keep = [](const auto&) { return std::optional<std::array<Value, 2>>(); };
  readArrayStage(std::span<const Value>(reads), [](const Value& value) {
    auto& run = *value.run;
    auto kind = run.field.type == FieldType::VECTOR ? PartKind::VECTORS : PartKind::COLUMN;
    return run.reader.core().part(run.field.bytesColumn()->values, kind).subrange(value.start, value.bytes);
  }, [](const Value& value, ReadView view) {
    const auto& output = value.run->output;
    output.write(output.state.get(), value.row, {view.data(), view.size()}, value.index, value.count);
  }, keep);
} catch (...) { rethrowStorageReadError(); }

} // namespace luxir
