// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <format>
#include <map>
#include <set>
#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "luxir/server/LuxirNode.h"
#include "luxir/store/DelegatingDirectory.h"
#include "luxir/store/FileIOException.h"
#include "luxir/store/StorageRegistry.h"
#include "luxir/index/PostingsWriter.h"
#include "luxir/reader/StrColReader.h"
#include "luxir/util/MemPool.h"
#include "luxir/util/Uuid.h"
#include "luxir/util/luxir_util.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/QueryBuild.h"
#include "test/SchemaBuilder.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;

namespace {

// What the sources under the cache read: each op by file name. Ops complete
// from another thread, and the files named in `failing` fail them.
struct SourceLog {
  struct Op {
    uint64_t offset, length;
  };
  std::mutex mutex;
  std::map<std::string, std::vector<Op>, std::less<>> ops;
  std::set<std::string, std::less<>> failing;
  // Dependent waves of the ops on `watched` files. An op issued on a thread
  // that is completing a watched op continues that op's wave (the cache issues
  // a round's queued fetches as earlier ones complete); any other op is one
  // past the last wave completed. A watched op completes after `delay`, so the
  // ops a round issues together all start before any of them completes.
  std::set<std::string, std::less<>> watched;
  std::chrono::milliseconds delay{0};
  int completedWave = 0, waves = 0;
  static inline thread_local int continuing = 0;

  void clear() {
    std::lock_guard lock(mutex);
    ops.clear();
    completedWave = waves = 0;
  }
  // The ops of `name` that overlap [offset, offset + length), sorted, clipped to it.
  std::vector<Op> within(std::string_view name, uint64_t offset, uint64_t length) {
    std::lock_guard lock(mutex);
    std::vector<Op> result;
    auto found = ops.find(name);
    if (found == ops.end()) return result;
    for (const auto& op : found->second) {
      uint64_t begin = std::max(op.offset, offset), end = std::min(op.offset + op.length, offset + length);
      if (begin < end) result.push_back({begin, end - begin});
    }
    std::ranges::sort(result, {}, &Op::offset);
    return result;
  }
  void fail(std::string_view name, bool on) {
    std::lock_guard lock(mutex);
    if (on) failing.emplace(name);
    else failing.erase(failing.find(name));
  }
};
SourceLog& sourceLog() {
  static SourceLog log;
  return log;
}

class LoggedSource final : public ReadSource {
  std::shared_ptr<ReadSource> inner;
  std::string name;
  std::vector<std::jthread> workers;
  std::mutex mutex;

public:
  LoggedSource(std::shared_ptr<ReadSource> inner, std::string name) : inner(std::move(inner)), name(std::move(name)) {}
  ~LoggedSource() override {
    std::lock_guard lock(mutex);
    workers.clear();
  }
  uint64_t size() const override { return inner->size(); }
  const ReadIdentity& identity() const override { return inner->identity(); }
  Shape shape() const override { return inner->shape(); }
  void read(std::span<const ReadOp> ops, ReadDone done) noexcept override {
    bool failing, watched;
    int wave = 0;
    std::chrono::milliseconds delay{0};
    std::vector<ReadOp> copy(ops.begin(), ops.end());
    auto& log = sourceLog();
    {
      std::lock_guard lock(log.mutex);
      for (const auto& op : ops) log.ops[name].push_back({op.offset, op.length});
      failing = log.failing.contains(name);
      watched = log.watched.contains(name);
      if (watched) {
        wave = SourceLog::continuing ? SourceLog::continuing : log.completedWave + 1;
        log.waves = std::max(log.waves, wave);
        delay = log.delay;
      }
    }
    ReadDone finish = [&log, done = std::move(done), wave](size_t op, std::exception_ptr error) {
      if (wave) {
        std::lock_guard lock(log.mutex);
        log.completedWave = std::max(log.completedWave, wave);
      }
      int outer = std::exchange(SourceLog::continuing, wave);
      done(op, std::move(error));
      SourceLog::continuing = outer;
    };
    std::lock_guard lock(mutex);
    workers.emplace_back([this, copy = std::move(copy), finish = std::move(finish), failing, delay]() {
      std::this_thread::sleep_for(delay);
      if (!failing) {
        inner->read(copy, finish);
        return;
      }
      for (size_t i = 0; i < copy.size(); i++) {
        finish(i, std::make_exception_ptr(FileIOException("injected read failure")));
      }
    });
  }
};

class LoggedSourceDirectory : public DelegatingDirectory {
public:
  using DelegatingDirectory::DelegatingDirectory;
  std::shared_ptr<ReadSource> openSource(std::string_view name, OpenOptions options = {}) override {
    auto source = delegate->openSource(name, options);
    if (!source) return source;
    return std::make_shared<LoggedSource>(std::move(source), std::string(name));
  }
};

class LoggedSourceLayer : public DelegatingDirFactory {
public:
  using DelegatingDirFactory::DelegatingDirFactory;
  std::shared_ptr<Directory> directory(StorageRoot root, std::string_view path, ViewOptions options = {}) override {
    return std::make_shared<LoggedSourceDirectory>(delegate->directory(root, path, std::move(options)));
  }
  std::string describe() const override { return "bytes_logged_source(" + delegate->describe() + ")"; }
};

// Registered before the registries freeze at test startup.
const bool loggedSourceLayerRegistered = [] {
  StorageRegistry::global().addLayer(
      "bytes_logged_source", [](std::unique_ptr<DirectoryFactory> inner, const StorageContext&) -> std::unique_ptr<DirectoryFactory> {
        return std::make_unique<LoggedSourceLayer>(std::move(inner));
      });
  return true;
}();

// A file-backed node whose segment files are cached images over logged sources.
// Request pins are recorded, so a request's pinned peak shows what it held.
LuxirConfig cachedConfig(const std::filesystem::path& path) {
  LuxirConfig config;
  config.store.backend = "fs";
  config.store.data_dir = path.string();
  config.store.layers = {"bytes_logged_source", "cache"};
  config.store.options = {{"cache", {{"bytes", "256MiB"}, {"headroom", "false"}}}};
  return config;
}

// Large enough that each vector column spills to a physical file of its own,
// as a production one does.
constexpr int32_t kDims = 256;
constexpr int kDocs = 7000;
constexpr int64_t kVectorBytes = kDims * (int64_t)sizeof(float);
constexpr int64_t kWindowBytes = 128 * kVectorBytes;  // two cache chunks
constexpr int64_t kAheadBytes = 4 * kWindowBytes;
constexpr uint64_t kChunkBytes = 64 << 10;  // the cache's chunk

std::vector<float> vectorOf(int seed) {
  std::vector<float> v(kDims);
  for (int d = 0; d < kDims; d++) v[(size_t)d] = (float)(((uint64_t)seed * 2654435761u + (uint64_t)d * 40503u) % 1001) / 100.0f;
  return v;
}

// Every doc has dense_v; two docs in three have sparse_v; four in five have
// one to three multi_vs vectors. p_s selects most docs, c_s about one in seven,
// t_s one in three (more domain docs than a look-ahead batch holds), r_s one
// in 500 (few enough that their vectors touch few of the cache's chunks).
std::vector<Doc> corpus() {
  std::vector<Doc> docs;
  for (int i = 0; i < kDocs; i++) {
    int n = i;
    Doc doc = flatdoc("id", "d" + std::to_string(n), "dense_v", vectorOf(n),
                      "c_s", "c" + std::to_string(i % 7), "p_s", i % 10 == 0 ? "no" : "yes",
                      "t_s", i % 3 == 0 ? "y" : "n", "r_s", i % 500 == 1 ? "y" : "n");
    if (i % 3 != 0) appendFlat(doc, "sparse_v", vectorOf(n + 7));
    if (i % 5 != 0) {
      std::vector<std::vector<float>> multi;
      for (int k = 0; k <= i % 3; k++) multi.push_back(vectorOf(n * 3 + k));
      appendFlat(doc, "multi_vs", multi);
    }
    docs.push_back(std::move(doc));
  }
  return docs;
}

void indexCorpus(LuxirNode& node, bool defineSchema = true) {
  CollectionHelper h(node, "main");
  if (!defineSchema) {
    ASSERT_TRUE(h.indexAll(corpus(), UpdateMessage::COMMIT).success);
    return;
  }
  SchemaBuilder schema;
  for (const char* suffix : {"_v", "_vs"}) {
    auto& f = schema.templ(suffix);
    f.type = api::FieldDef::FieldClass::VECTOR;
    f.column = true;
    f.metric = api::VectorMetric::L2;
    if (std::string_view(suffix) == "_vs") f.multi = api::FieldDef::MultiMode::DEFAULT;
  }
  schema.set(h.collection());
  ASSERT_TRUE(h.indexAll(corpus(), UpdateMessage::COMMIT).success);
}

// A field's value column in one segment, and the file holding it; for a
// variable-size column also its end offsets and their file.
struct Column {
  uint32_t filenum;
  std::string name;  // of the file
  uint64_t offset, length;
  InputFile* file;
  std::string offsetsName;  // of the end offsets' file; empty for a fixed-size column
};
std::vector<Column> columns(LuxirNode& node, std::string_view field) {
  CollectionHelper h(node, "main");
  auto reader = h.getIndexWriter()->snapshots.readers.getReader();
  std::vector<Column> result;
  for (auto& segment : reader->segments()) {
    auto& postings = segment.postingsReader();
    const auto* info = postings.fieldInfo(field);
    if (!info || !info->bytesColumn()) continue;
    const auto& slice = info->bytesColumn()->values;
    auto filenum = slice.location.filenum();
    const auto& offsets = info->bytesColumn()->endOffsets;
    auto segName = postings.core().segmentName();
    result.push_back({filenum, Postings::getIndexFileName(segName, filenum),
                      slice.location.offset(), slice.bytes, postings.core().getFile(filenum),
                      offsets ? Postings::getIndexFileName(segName, offsets.location.filenum()) : std::string()});
  }
  return result;
}

std::vector<SourceLog::Op> readsOf(const Column& column) {
  return sourceLog().within(column.name, column.offset, column.length);
}

// Every byte was read once: sorted ops do not overlap.
void expectEachByteOnce(const std::vector<SourceLog::Op>& ops) {
  for (size_t i = 1; i < ops.size(); i++) {
    EXPECT_LE(ops[i - 1].offset + ops[i - 1].length, ops[i].offset) << "op " << i << " overlaps";
  }
}

uint64_t bytesOf(const std::vector<SourceLog::Op>& ops) {
  uint64_t bytes = 0;
  for (const auto& op : ops) bytes += op.length;
  return bytes;
}

} // namespace

// Returning a vector field from a cached file pins only the returned docs'
// vectors, single- and multi-valued, in one round per segment: the source
// fills their chunks, not the column.
TEST(RetrievalBytesTest, returnedVectorsReadOnlyTheirRows) {
  auto path = std::filesystem::temp_directory_path() / ("luxir-bytes-" + newUuid());
  std::filesystem::remove_all(path);
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  auto config = cachedConfig(path);
  {
    LuxirNode node(config);
    indexCorpus(node);
  }
  LuxirNode node(config);  // reopened: nothing is resident

  for (std::string field : {"dense_v", "multi_vs"}) {
    SCOPED_TRACE(field);
    auto cols = columns(node, field);
    ASSERT_FALSE(cols.empty());
    sourceLog().clear();

    auto req = localReq(node.getSearchEngine());
    auto& cur = req->collection("main").topDocs("q");
    cur.limit(5).fields({"id", field});
    cur.rawQuery() = qb::match(cur.mr(), "c_s", "c3");
    req->execute(true);
    EXPECT_OK(req);
    const auto* list = req->docList("q");
    ASSERT_NE(nullptr, list);
    const auto& ids = std::get<api::ColStr>(list->columns.find("id")->kind).v;
    ASSERT_EQ(5u, ids.size());

    int64_t returned = 0;
    for (size_t i = 0; i < ids.size(); i++) {
      int n = std::stoi(std::string(ids[i].substr(1)));
      if (field == "dense_v") {
        const auto& vec = std::get<api::ColVector>(list->columns.find(field)->kind).v[i];
        ASSERT_TRUE(vec.f32);
        EXPECT_EQ(vectorOf(n), std::vector<float>(vec.f32->v.begin(), vec.f32->v.end()));
        returned++;
      } else {
        const auto& arr = std::get<api::MultiVector>(list->columns.find(field)->kind).v[i].v;
        std::vector<std::vector<float>> got, want;
        for (const auto& vec : arr) got.emplace_back(vec.f32->v.begin(), vec.f32->v.end());
        if (n % 5 != 0) {
          for (int k = 0; k <= n % 3; k++) want.push_back(vectorOf(n * 3 + k));
        }
        EXPECT_EQ(want, got) << "doc " << n;
        returned += (int64_t)want.size();
      }
    }
    ASSERT_GT(returned, 0);

    uint64_t columnBytes = 0, readBytes = 0;
    for (const auto& column : cols) {
      auto ops = readsOf(column);
      expectEachByteOnce(ops);
      readBytes += bytesOf(ops);
      columnBytes = std::max(columnBytes, column.length);
    }
    EXPECT_LT(req->readPinnedPeak(), columnBytes);
    // At most the two chunks each returned vector can straddle.
    EXPECT_LE(readBytes, (uint64_t)returned * 2 * kChunkBytes);
    EXPECT_LT(readBytes * 4, columnBytes);
  }
}

// Returning a column-only string field from a cached file pins only the
// returned docs' value bytes and the end-offset blocks that delimit them,
// single- and multi-valued: the request never holds the column.
TEST(RetrievalBytesTest, returnedStringsReadOnlyTheirRows) {
  auto path = std::filesystem::temp_directory_path() / ("luxir-bytes-" + newUuid());
  std::filesystem::remove_all(path);
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  auto config = cachedConfig(path);
  constexpr int kStrDocs = 30000;
  auto textOf = [](int n) { return std::string((size_t)(n % 37 + 1), (char)('a' + n % 26)) + std::to_string(n); };
  {
    LuxirNode node(config);
    CollectionHelper h(node, "main");
    std::vector<Doc> docs;
    for (int i = 0; i < kStrDocs; i++) {
      Doc doc = flatdoc("id", "d" + std::to_string(i), "c_s", "c" + std::to_string(i % 7), "note_sc", textOf(i));
      if (i % 5 != 0) {
        std::vector<std::string> tags;
        for (int k = 0; k <= i % 3; k++) tags.push_back(textOf(i * 3 + k));
        doc.push_back({"tags_ssc", tags});
      }
      docs.push_back(std::move(doc));
    }
    ASSERT_TRUE(h.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  for (std::string field : {"note_sc", "tags_ssc"}) {
    SCOPED_TRACE(field);
    LuxirNode node(config);  // reopened: nothing is resident
    auto cols = columns(node, field);
    ASSERT_FALSE(cols.empty());
    for (const auto& column : cols) ASSERT_FALSE(column.offsetsName.empty());
    sourceLog().clear();

    auto req = localReq(node.getSearchEngine());
    auto& cur = req->collection("main").topDocs("q");
    cur.limit(5).fields({"id", field});
    cur.rawQuery() = qb::match(cur.mr(), "c_s", "c3");
    req->execute(true);
    EXPECT_OK(req);
    const auto* list = req->docList("q");
    ASSERT_NE(nullptr, list);
    const auto& ids = std::get<api::ColStr>(list->columns.find("id")->kind).v;
    ASSERT_EQ(5u, ids.size());

    uint64_t returned = 0;
    for (size_t i = 0; i < ids.size(); i++) {
      int n = std::stoi(std::string(ids[i].substr(1)));
      std::vector<std::string> got, want;
      if (field == "note_sc") {
        got.emplace_back(std::get<api::ColStr>(list->columns.find(field)->kind).v[i]);
        want.push_back(textOf(n));
      } else {
        for (auto tag : std::get<api::ArrArrStr>(list->columns.find(field)->kind).v[i].v) got.emplace_back(tag);
        if (n % 5 != 0) {
          for (int k = 0; k <= n % 3; k++) want.push_back(textOf(n * 3 + k));
        }
      }
      std::ranges::sort(got);
      std::ranges::sort(want);
      EXPECT_EQ(want, got) << "doc " << n;
      for (const auto& value : want) returned += value.size();
    }
    ASSERT_GT(returned, 0u);

    uint64_t valueBytes = 0, columnBytes = 0;
    for (const auto& column : cols) {
      auto ops = readsOf(column);
      expectEachByteOnce(ops);
      valueBytes += bytesOf(ops);
      columnBytes = std::max(columnBytes, column.length);
    }
    // Neither the values nor their end offsets went into the request whole.
    EXPECT_LT(req->readPinnedPeak(), columnBytes);
    // The chunks of the returned values (each within at most two), not the column.
    EXPECT_GE(valueBytes, returned);
    EXPECT_LE(valueBytes, (uint64_t)ids.size() * 2 * kChunkBytes);
    EXPECT_LT(valueBytes * 2, columnBytes);
  }
}

// Cached reads return what the mapped files return: empty values, docs without
// the field, value ranks that cross a block of byte ends, a single segment.
TEST(RetrievalBytesTest, cachedStringsMatchMapped) {
  auto path = std::filesystem::temp_directory_path() / ("luxir-bytes-" + newUuid());
  std::filesystem::remove_all(path);
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  LuxirConfig mapped;
  mapped.store.backend = "fs";
  mapped.store.data_dir = path.string();
  constexpr int kMultiDocs = 6000; // Three values per doc: over two blocks of byte ends.
  {
    LuxirNode node(mapped);
    CollectionHelper h(node, "main");
    std::vector<Doc> docs;
    for (int i = 0; i < kMultiDocs; i++) {
      bool empty = i % 4 == 0;
      Doc doc = flatdoc("id", "d" + std::to_string(i));
      if (i % 7 != 3) doc.push_back({"e_sc", empty ? std::string() : "v" + std::to_string(i)});
      std::vector<std::string> multi;
      for (int k = 0; k < 3; k++) {
        multi.push_back(empty && k == 1 ? std::string() : std::string((size_t)(i + k) % 9, 'x') + std::to_string(i * 3 + k));
      }
      if (i % 11 == 5) multi.clear();
      doc.push_back({"m_ssc", multi});
      // Doc 1365 holds value ranks around the first block boundary.
      bool picked = i < 30 || std::abs(i - 1365) < 20 || i >= kMultiDocs - 20;
      doc.push_back({"s_s", std::string(picked ? "y" : "n")});
      docs.push_back(std::move(doc));
    }
    ASSERT_TRUE(h.indexAll(docs, UpdateMessage::COMMIT).success);
    CollectionHelper::UpdateBuilder merge;
    merge.commit(true, 1);
    ASSERT_TRUE(h.submit(merge).success);
  }
  auto read = [&](const LuxirConfig& config) {
    LuxirNode node(config);
    auto req = localReq(node.getSearchEngine());
    auto& cur = req->collection("main").topDocs("q");
    cur.limit(100).fields({"id", "e_sc", "m_ssc"});
    cur.rawQuery() = qb::match(cur.mr(), "s_s", "y");
    req->execute(true);
    EXPECT_OK(req);
    std::vector<std::string> out;
    const auto* list = req->docList("q");
    if (!list) return out;
    const auto& ids = std::get<api::ColStr>(list->columns.find("id")->kind).v;
    const auto& single = std::get<api::ColStr>(list->columns.find("e_sc")->kind).v;
    const auto& multi = std::get<api::ArrArrStr>(list->columns.find("m_ssc")->kind).v;
    for (size_t i = 0; i < ids.size(); i++) {
      std::string row = std::format("{} [{}]", ids[i], single[i]);
      for (auto value : multi[i].v) row += std::format(" <{}>", value);
      out.push_back(std::move(row));
    }
    return out;
  };
  auto want = read(mapped);
  ASSERT_EQ(89u, want.size());
  EXPECT_EQ(want, read(cachedConfig(path)));
}
