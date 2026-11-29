// walstore: a write-ahead log plus snapshots for one cache node.
//
// Why C++ for this piece: a storage engine wants exact control over bytes on
// disk (record layout, when write(2) and fsync happen, what a torn tail looks
// like) and no garbage-collector pauses in the middle of an fsync or a 100k-
// record recovery. The Python side only hands it opaque byte strings.
//
// Files, one directory per node:
//   wal-<gen>.log        records appended since snapshot <gen>
//   snapshot-<gen>.bin   the full live state when generation <gen> began
// Each file: 8-byte magic ("LGWAL001" / "LGSNP001") + u64 generation, then
// records [u32 length][u32 crc32(payload)][payload], all little-endian.
// State = snapshot-<gen> records, then wal-<gen> records, in order.
//
// Durability, in one paragraph: append() is one write(2) before it returns, so
// the record is in the OS page cache. If the *process* is killed (SIGKILL, OOM,
// a crash), the kernel still owns those pages and writes them out: nothing is
// lost in any sync mode. The sync modes only matter if the *machine* loses
// power or the kernel crashes before the pages reach the disk:
//   always    fsync every append (on macOS F_FULLFSYNC, because plain fsync
//             there only reaches the drive's volatile cache)
//   interval  a background thread fsyncs every N ms if anything was written
//             (group commit: one fsync covers every append in the window)
//   none      the OS flushes when it likes (typically within ~30 s)
// This is a cache: losing the last few ms of entries on power loss costs a few
// extra model calls, so "interval" is the default trade.

#include <pybind11/pybind11.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace py = pybind11;

namespace {

constexpr char kWalMagic[9] = "LGWAL001";
constexpr char kSnapMagic[9] = "LGSNP001";
constexpr size_t kFileHeader = 16;  // magic + u64 generation
constexpr size_t kRecHeader = 8;    // u32 length + u32 crc
// A garbage length field in a torn header could claim gigabytes; anything
// past this is treated as corruption, not as a record to allocate for.
constexpr uint32_t kMaxRecord = 1u << 30;

// ---- CRC32 (IEEE 802.3, the zlib/PNG polynomial), table-driven -------------
// The table is computed at compile time; each byte then costs one lookup.
struct CrcTable {
  uint32_t t[256];
  constexpr CrcTable() : t() {
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) c = (c & 1) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
      t[i] = c;
    }
  }
};
constexpr CrcTable kCrc{};

uint32_t crc32(const char* p, size_t n) {
  uint32_t c = 0xFFFFFFFFu;
  for (size_t i = 0; i < n; ++i) c = kCrc.t[(c ^ static_cast<uint8_t>(p[i])) & 0xFFu] ^ (c >> 8);
  return c ^ 0xFFFFFFFFu;
}

// Explicit little-endian encoding, so files are portable regardless of the CPU.
void put_u32(char* p, uint32_t v) {
  for (int i = 0; i < 4; ++i) p[i] = static_cast<char>((v >> (8 * i)) & 0xFF);
}
void put_u64(char* p, uint64_t v) {
  for (int i = 0; i < 8; ++i) p[i] = static_cast<char>((v >> (8 * i)) & 0xFF);
}
uint32_t get_u32(const char* p) {
  uint32_t v = 0;
  for (int i = 0; i < 4; ++i) v |= static_cast<uint32_t>(static_cast<uint8_t>(p[i])) << (8 * i);
  return v;
}
uint64_t get_u64(const char* p) {
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(static_cast<uint8_t>(p[i])) << (8 * i);
  return v;
}

// ---- POSIX helpers -----------------------------------------------------------
[[noreturn]] void fail(const std::string& what) {
  throw std::runtime_error(what + ": " + std::strerror(errno));
}

// Flush a file all the way to stable storage. Returns false instead of
// throwing so the background sync thread can use it too.
bool full_sync_nothrow(int fd) {
#ifdef __APPLE__
  // macOS fsync() only pushes data to the drive, which may keep it in a
  // volatile cache. F_FULLFSYNC asks the drive to flush that cache too. Some
  // filesystems don't support it; then plain fsync is the best available.
  if (fcntl(fd, F_FULLFSYNC) == 0) return true;
#endif
  return fsync(fd) == 0;
}

void full_sync(int fd, const std::string& what) {
  if (!full_sync_nothrow(fd)) fail("fsync " + what);
}

// A rename or a new file is a change to the *directory*; until the directory
// itself is fsynced, a power loss can forget the new name.
void sync_dir(const std::string& dir) {
  int fd = ::open(dir.c_str(), O_RDONLY);
  if (fd < 0) fail("open dir " + dir);
  bool ok = full_sync_nothrow(fd);
  ::close(fd);
  if (!ok) fail("fsync dir " + dir);
}

void write_all(int fd, const char* p, size_t n, const std::string& what) {
  while (n > 0) {
    ssize_t w = ::write(fd, p, n);
    if (w < 0) {
      if (errno == EINTR) continue;
      fail("write " + what);
    }
    p += w;
    n -= static_cast<size_t>(w);
  }
}

bool read_file(const std::string& path, std::string& out) {
  int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    if (errno == ENOENT) return false;
    fail("open " + path);
  }
  struct stat st;
  if (fstat(fd, &st) != 0) {
    ::close(fd);
    fail("stat " + path);
  }
  out.resize(static_cast<size_t>(st.st_size));
  size_t got = 0;
  while (got < out.size()) {
    ssize_t r = ::read(fd, &out[got], out.size() - got);
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) break;
    got += static_cast<size_t>(r);
  }
  out.resize(got);
  ::close(fd);
  return true;
}

void mkdir_p(const std::string& dir) {
  std::string cur;
  for (size_t i = 0; i <= dir.size(); ++i) {
    if (i == dir.size() || dir[i] == '/') {
      if (!cur.empty() && ::mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) fail("mkdir " + cur);
    }
    if (i < dir.size()) cur.push_back(dir[i]);
  }
}

std::string file_header(const char* magic, uint64_t gen) {
  std::string h(kFileHeader, '\0');
  std::memcpy(&h[0], magic, 8);
  put_u64(&h[8], gen);
  return h;
}

bool header_ok(const std::string& buf, const char* magic, uint64_t gen) {
  return buf.size() >= kFileHeader && std::memcmp(buf.data(), magic, 8) == 0 && get_u64(&buf[8]) == gen;
}

struct Span {
  size_t off, len;
};

// Parse records after the file header. Stops at the first record that is
// short or fails its checksum and returns the offset where the good prefix
// ends. Everything past that offset is a torn write.
size_t parse_records(const std::string& buf, std::vector<Span>& out) {
  size_t pos = kFileHeader;
  while (pos + kRecHeader <= buf.size()) {
    uint32_t len = get_u32(&buf[pos]);
    uint32_t crc = get_u32(&buf[pos + 4]);
    if (len > kMaxRecord || buf.size() - pos - kRecHeader < len) break;
    if (crc32(&buf[pos + kRecHeader], len) != crc) break;
    out.push_back({pos + kRecHeader, len});
    pos += kRecHeader + len;
  }
  return pos;
}

// Parses "<prefix><digits><suffix>"; false if the name isn't of that form.
bool parse_gen(const std::string& name, const std::string& prefix, const std::string& suffix, uint64_t& gen) {
  if (name.size() <= prefix.size() + suffix.size()) return false;
  if (name.compare(0, prefix.size(), prefix) != 0) return false;
  if (name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0) return false;
  std::string digits = name.substr(prefix.size(), name.size() - prefix.size() - suffix.size());
  if (digits.empty() || digits.size() > 19) return false;
  for (char c : digits)
    if (c < '0' || c > '9') return false;
  gen = std::stoull(digits);
  return true;
}

double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

// What recover() read: the raw file bytes plus where each record sits in
// them. Python byte strings are built from these spans afterwards, with the
// GIL held, without an intermediate copy per record.
struct Recovered {
  std::string snap, log;
  std::vector<Span> snap_recs, log_recs;
};

struct Stats {
  uint64_t appends, bytes, syncs, generation, log_bytes, recovered_records, torn_bytes_dropped;
  double last_recovery_ms, last_checkpoint_ms;
};

class Wal {
 public:
  enum class Mode { Always, Interval, None };

  Wal(std::string dir, const std::string& sync, int sync_interval_ms)
      : dir_(std::move(dir)), interval_ms_(sync_interval_ms) {
    while (dir_.size() > 1 && dir_.back() == '/') dir_.pop_back();
    if (sync == "always") mode_ = Mode::Always;
    else if (sync == "interval") mode_ = Mode::Interval;
    else if (sync == "none") mode_ = Mode::None;
    else throw std::invalid_argument("sync must be \"always\", \"interval\" or \"none\", not \"" + sync + "\"");
    if (interval_ms_ < 1) throw std::invalid_argument("sync_interval_ms must be >= 1");
  }

  ~Wal() {
    try {
      close();
    } catch (...) {
      // Destructors must not throw; close() already did what it could.
    }
  }

  Wal(const Wal&) = delete;
  Wal& operator=(const Wal&) = delete;

  // ---- recovery --------------------------------------------------------------
  void recover(Recovered& r) {
    std::lock_guard<std::mutex> lk(mu_);
    if (closed_) throw std::runtime_error("wal is closed");
    if (fd_ >= 0) throw std::runtime_error("recover() was already called");
    auto t0 = std::chrono::steady_clock::now();
    mkdir_p(dir_);

    std::vector<uint64_t> snaps, logs;
    std::vector<std::string> tmps;
    list_dir(snaps, logs, tmps);

    // 1. The newest snapshot that reads back clean decides the generation.
    //    A .bin only exists after its .tmp was fully written and fsynced, so a
    //    bad one means media corruption; fall back to an older one if any.
    bool have_snap = false;
    uint64_t gen = 0;
    std::sort(snaps.rbegin(), snaps.rend());
    for (uint64_t g : snaps) {
      std::string buf;
      std::vector<Span> recs;
      if (!read_file(path("snapshot-", g, ".bin"), buf)) continue;
      if (!header_ok(buf, kSnapMagic, g)) continue;
      if (parse_records(buf, recs) != buf.size()) continue;
      r.snap.swap(buf);
      r.snap_recs.swap(recs);
      gen = g;
      have_snap = true;
      break;
    }
    // No snapshot: generation 0 (a node that never checkpointed), or the
    // newest log on its own. Entries are self-contained cached answers, so a
    // log without its snapshot is still a valid, smaller cache.
    if (!have_snap) {
      for (uint64_t g : logs) gen = std::max(gen, g);
    }

    // 2-3. Replay that generation's log; truncate any torn tail.
    std::string log_path = path("wal-", gen, ".log");
    uint64_t torn = 0;
    size_t good_end = 0;
    if (read_file(log_path, r.log)) {
      if (header_ok(r.log, kWalMagic, gen)) {
        good_end = parse_records(r.log, r.log_recs);
        torn = r.log.size() - good_end;
        if (torn > 0) truncate_to(log_path, good_end);
      } else {
        // Crash while the header itself was being written: nothing in it can
        // be trusted, so start the log over.
        torn = r.log.size();
        r.log.clear();
        create_file(log_path, kWalMagic, gen);
        good_end = kFileHeader;
      }
    } else {
      // Crash between "snapshot renamed" and "new log created" (checkpoint
      // step 2): the snapshot already holds the full state, so an empty log
      // is exactly right.
      create_file(log_path, kWalMagic, gen);
      good_end = kFileHeader;
    }

    // 4. Everything else is from an older (or abandoned) generation.
    for (uint64_t g : snaps)
      if (g != gen) ::unlink(path("snapshot-", g, ".bin").c_str());
    for (uint64_t g : logs)
      if (g != gen) ::unlink(path("wal-", g, ".log").c_str());
    for (const auto& t : tmps) ::unlink((dir_ + "/" + t).c_str());
    sync_dir(dir_);

    // 5. Open for appending.
    open_log(log_path);
    gen_ = gen;
    log_bytes_ = good_end;
    recovered_records_ = r.snap_recs.size() + r.log_recs.size();
    torn_bytes_dropped_ = torn;
    last_recovery_ms_ = ms_since(t0);
    if (mode_ == Mode::Interval) syncer_ = std::thread([this] { sync_loop(); });
  }

  // ---- appends -----------------------------------------------------------------
  void append(const char* p, size_t n) {
    if (n > kMaxRecord) throw std::invalid_argument("record too large");
    // Header and payload go out in ONE write(2): a crash can then leave at most
    // one partial record at the tail, never a header separated from its data
    // by another record.
    std::string rec(kRecHeader + n, '\0');
    put_u32(&rec[0], static_cast<uint32_t>(n));
    put_u32(&rec[4], crc32(p, n));
    std::memcpy(&rec[kRecHeader], p, n);

    std::lock_guard<std::mutex> lk(mu_);
    require_open();
    write_all(fd_, rec.data(), rec.size(), "wal");
    ++appends_;
    bytes_ += n;
    log_bytes_ += rec.size();
    if (mode_ == Mode::Always) {
      full_sync(fd_, "wal");
      ++syncs_;
    } else if (mode_ == Mode::Interval) {
      dirty_ = true;
    }
  }

  void sync() {
    std::lock_guard<std::mutex> lk(mu_);
    require_open();
    full_sync(fd_, "wal");
    ++syncs_;
    dirty_ = false;
  }

  // ---- checkpoint ------------------------------------------------------------------
  // Crash safety, step by step (gen = current, next = gen + 1):
  //   during 1 (writing snapshot-next.tmp): recovery ignores and deletes .tmp,
  //            and uses snapshot-gen + wal-gen, which are untouched.
  //   after 1 (rename done): snapshot-next.bin is complete (fsynced before the
  //            rename, and rename is atomic), so recovery picks generation next.
  //            wal-next.log may not exist yet; recovery creates it empty.
  //   during 3 (deleting old files): recovery deletes whatever is left.
  // Every crash point recovers to either the old state or the new snapshot,
  // and both contain every entry appended so far: the mutex is held from
  // start to switch, so no append can slip between the snapshot and the new log.
  void checkpoint(const std::vector<std::pair<const char*, size_t>>& records) {
    std::lock_guard<std::mutex> lk(mu_);
    require_open();
    auto t0 = std::chrono::steady_clock::now();
    uint64_t next = gen_ + 1;

    // 1. Snapshot to a temp name, fsync, atomically rename, fsync the directory.
    std::string tmp = path("snapshot-", next, ".tmp");
    std::string bin = path("snapshot-", next, ".bin");
    int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) fail("open " + tmp);
    try {
      // Records are staged in a 1 MB buffer: few syscalls, bounded memory.
      std::string buf = file_header(kSnapMagic, next);
      buf.reserve(1 << 20);
      char hdr[kRecHeader];
      for (const auto& rec : records) {
        put_u32(hdr, static_cast<uint32_t>(rec.second));
        put_u32(hdr + 4, crc32(rec.first, rec.second));
        buf.append(hdr, kRecHeader);
        buf.append(rec.first, rec.second);
        if (buf.size() >= (1u << 20)) {
          write_all(fd, buf.data(), buf.size(), tmp);
          buf.clear();
        }
      }
      write_all(fd, buf.data(), buf.size(), tmp);
      full_sync(fd, tmp);
    } catch (...) {
      ::close(fd);
      ::unlink(tmp.c_str());
      throw;
    }
    ::close(fd);
    if (::rename(tmp.c_str(), bin.c_str()) != 0) fail("rename " + tmp);
    sync_dir(dir_);

    // 2. A fresh, empty log for the new generation (create_file syncs the dir).
    std::string new_log = path("wal-", next, ".log");
    create_file(new_log, kWalMagic, next);

    // 3. Switch appends over, then drop the old generation.
    int old_fd = fd_;
    fd_ = -1;
    open_log(new_log);
    ::close(old_fd);
    ::unlink(path("wal-", gen_, ".log").c_str());
    ::unlink(path("snapshot-", gen_, ".bin").c_str());
    gen_ = next;
    log_bytes_ = kFileHeader;
    dirty_ = false;  // the snapshot was fsynced; the new log has nothing unsynced
    ++syncs_;
    last_checkpoint_ms_ = ms_since(t0);
  }

  Stats stats() {
    std::lock_guard<std::mutex> lk(mu_);
    return {appends_, bytes_, syncs_, gen_, log_bytes_, recovered_records_, torn_bytes_dropped_,
            last_recovery_ms_, last_checkpoint_ms_};
  }

  void close() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (closed_) return;
      closed_ = true;
      stop_ = true;
    }
    cv_.notify_all();
    if (syncer_.joinable()) syncer_.join();
    std::lock_guard<std::mutex> lk(mu_);
    if (fd_ >= 0) {
      // A clean shutdown leaves nothing unsynced, whatever the mode.
      if (dirty_ || mode_ == Mode::Always) full_sync_nothrow(fd_);
      ::close(fd_);
      fd_ = -1;
    }
  }

 private:
  std::string path(const char* prefix, uint64_t gen, const char* suffix) const {
    return dir_ + "/" + prefix + std::to_string(gen) + suffix;
  }

  void list_dir(std::vector<uint64_t>& snaps, std::vector<uint64_t>& logs, std::vector<std::string>& tmps) {
    DIR* d = ::opendir(dir_.c_str());
    if (!d) fail("opendir " + dir_);
    while (struct dirent* e = ::readdir(d)) {
      std::string name = e->d_name;
      uint64_t g;
      if (parse_gen(name, "snapshot-", ".bin", g)) snaps.push_back(g);
      else if (parse_gen(name, "wal-", ".log", g)) logs.push_back(g);
      else if (name.size() > 4 && name.compare(name.size() - 4, 4, ".tmp") == 0) tmps.push_back(name);
    }
    ::closedir(d);
  }

  void create_file(const std::string& p, const char* magic, uint64_t gen) {
    int fd = ::open(p.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) fail("create " + p);
    std::string h = file_header(magic, gen);
    try {
      write_all(fd, h.data(), h.size(), p);
      full_sync(fd, p);
    } catch (...) {
      ::close(fd);
      throw;
    }
    ::close(fd);
    sync_dir(dir_);
  }

  void truncate_to(const std::string& p, size_t size) {
    int fd = ::open(p.c_str(), O_WRONLY | O_CLOEXEC);
    if (fd < 0) fail("open " + p);
    if (::ftruncate(fd, static_cast<off_t>(size)) != 0) {
      ::close(fd);
      fail("truncate " + p);
    }
    bool ok = full_sync_nothrow(fd);
    ::close(fd);
    if (!ok) fail("fsync " + p);
  }

  void open_log(const std::string& p) {
    // O_APPEND: every write lands at the current end of file, atomically with
    // respect to the offset, so a record can't overwrite another.
    fd_ = ::open(p.c_str(), O_WRONLY | O_APPEND | O_CLOEXEC);
    if (fd_ < 0) fail("open " + p);
  }

  void require_open() const {
    if (closed_) throw std::runtime_error("wal is closed");
    if (fd_ < 0) throw std::runtime_error("call recover() before writing");
  }

  // Group commit. The fsync runs on a dup() of the descriptor *outside* the
  // mutex, so appends keep flowing while the disk works. If a checkpoint swaps
  // logs meanwhile, syncing the old file is merely redundant.
  void sync_loop() {
    std::unique_lock<std::mutex> lk(mu_);
    while (!stop_) {
      cv_.wait_for(lk, std::chrono::milliseconds(interval_ms_));
      if (stop_) break;
      if (!dirty_ || fd_ < 0) continue;
      int fd = ::dup(fd_);
      dirty_ = false;
      lk.unlock();
      if (fd >= 0) {
        bool ok = full_sync_nothrow(fd);
        ::close(fd);
        lk.lock();
        if (ok) ++syncs_;
        else dirty_ = true;  // try again next tick
      } else {
        lk.lock();
        dirty_ = true;
      }
    }
  }

  std::string dir_;
  Mode mode_ = Mode::Interval;
  int interval_ms_;

  std::mutex mu_;  // guards everything below
  std::condition_variable cv_;
  std::thread syncer_;
  int fd_ = -1;
  uint64_t gen_ = 0;
  uint64_t log_bytes_ = 0;
  bool dirty_ = false, closed_ = false, stop_ = false;

  uint64_t appends_ = 0, bytes_ = 0, syncs_ = 0, recovered_records_ = 0, torn_bytes_dropped_ = 0;
  double last_recovery_ms_ = 0, last_checkpoint_ms_ = 0;
};

// ---- Python bindings -------------------------------------------------------------
// Every call that touches the disk releases the GIL, so the cache node's other
// threads (and the interval sync thread's caller) aren't stalled behind an
// fsync. Byte strings are read in place: bytes objects are immutable, and the
// argument keeps a reference for the duration of the call.
PYBIND11_MODULE(walstore, m) {
  m.doc() = "Write-ahead log + snapshots for llmgw cache nodes (see native/walstore/walstore.cpp)";
  py::class_<Wal>(m, "Wal")
      .def(py::init<std::string, const std::string&, int>(), py::arg("dir"), py::arg("sync") = "interval",
           py::arg("sync_interval_ms") = 10)
      .def("recover",
           [](Wal& w) {
             Recovered r;
             {
               py::gil_scoped_release nogil;
               w.recover(r);
             }
             py::list out;
             for (const auto& s : r.snap_recs) out.append(py::bytes(r.snap.data() + s.off, s.len));
             for (const auto& s : r.log_recs) out.append(py::bytes(r.log.data() + s.off, s.len));
             return out;
           },
           "Load the newest snapshot, then its log (dropping a torn tail). Returns list[bytes] in order.")
      .def("append",
           [](Wal& w, const py::bytes& payload) {
             char* p = nullptr;
             Py_ssize_t n = 0;
             if (PyBytes_AsStringAndSize(payload.ptr(), &p, &n) != 0) throw py::error_already_set();
             py::gil_scoped_release nogil;
             w.append(p, static_cast<size_t>(n));
           },
           py::arg("payload"), "Append one record with a single write(2).")
      .def("sync", &Wal::sync, py::call_guard<py::gil_scoped_release>(), "fsync the log now.")
      .def("checkpoint",
           [](Wal& w, const py::iterable& records) {
             // Hold a reference to every bytes object while the GIL is released.
             std::vector<py::bytes> keep;
             std::vector<std::pair<const char*, size_t>> views;
             for (py::handle h : records) {
               if (!PyBytes_Check(h.ptr())) throw py::type_error("checkpoint() takes an iterable of bytes");
               keep.emplace_back(py::reinterpret_borrow<py::bytes>(h));
               views.emplace_back(PyBytes_AS_STRING(h.ptr()), static_cast<size_t>(PyBytes_GET_SIZE(h.ptr())));
             }
             py::gil_scoped_release nogil;
             w.checkpoint(views);
           },
           py::arg("records"), "Snapshot the given live state and start a fresh log.")
      .def("stats",
           [](Wal& w) {
             Stats s = w.stats();
             py::dict d;
             d["appends"] = s.appends;
             d["bytes"] = s.bytes;
             d["syncs"] = s.syncs;
             d["generation"] = s.generation;
             d["log_bytes"] = s.log_bytes;
             d["recovered_records"] = s.recovered_records;
             d["torn_bytes_dropped"] = s.torn_bytes_dropped;
             d["last_recovery_ms"] = s.last_recovery_ms;
             d["last_checkpoint_ms"] = s.last_checkpoint_ms;
             return d;
           })
      .def("close", &Wal::close, py::call_guard<py::gil_scoped_release>(), "Stop the sync thread, sync, close.");
}
