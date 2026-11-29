"""The C++ write-ahead log: records survive, torn writes are cut off, checkpoints are crash-safe."""
import os
import signal
import struct
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

walstore = pytest.importorskip("llmgw.native.walstore", reason="build it: python scripts/build_native.py walstore")

ROOT = Path(__file__).resolve().parents[1]
HEADER = 16  # magic + generation


def recs(n, prefix=b"rec"):
    return [prefix + b"-%05d-" % i + os.urandom(i % 50) for i in range(n)]


def fresh(d, sync="none"):
    w = walstore.Wal(str(d), sync=sync)
    return w, w.recover()


def test_append_then_recover_in_order(tmp_path):
    for mode in ("always", "interval", "none"):
        d = tmp_path / mode
        w, got = fresh(d, mode)
        assert got == []
        data = recs(200)
        for r in data:
            w.append(r)
        w.close()
        w2, got = fresh(d)
        assert got == data
        s = w2.stats()
        assert s["recovered_records"] == 200 and s["torn_bytes_dropped"] == 0
        w2.close()


def test_torn_tail_is_truncated_and_appends_continue(tmp_path):
    w, _ = fresh(tmp_path)
    data = recs(10)
    for r in data:
        w.append(r)
    w.close()
    log = tmp_path / "wal-0.log"
    full = log.stat().st_size
    last = 8 + len(data[-1])
    cut = full - last // 2  # half of the last record survives the "crash"
    with open(log, "r+b") as f:
        f.truncate(cut)

    w, got = fresh(tmp_path)
    assert got == data[:-1]
    assert w.stats()["torn_bytes_dropped"] == cut - (full - last)
    assert log.stat().st_size == full - last  # the torn bytes are gone from disk
    w.append(b"after-the-crash")
    w.close()
    w, got = fresh(tmp_path)
    assert got == data[:-1] + [b"after-the-crash"]
    w.close()


def test_flipped_byte_stops_recovery_before_the_bad_record(tmp_path):
    w, _ = fresh(tmp_path)
    data = [b"x" * 100 for _ in range(10)]
    for r in data:
        w.append(r)
    w.close()
    log = tmp_path / "wal-0.log"
    off = HEADER + 5 * (8 + 100) + 8 + 50  # middle of record 5's payload
    raw = bytearray(log.read_bytes())
    raw[off] ^= 0xFF
    log.write_bytes(bytes(raw))
    w, got = fresh(tmp_path)
    assert got == data[:5]
    assert w.stats()["torn_bytes_dropped"] == 5 * (8 + 100)
    w.close()


def test_checkpoint_then_appends(tmp_path):
    w, _ = fresh(tmp_path)
    for r in recs(50, b"old"):
        w.append(r)
    live = recs(20, b"live")
    w.checkpoint(live)
    after = recs(5, b"new")
    for r in after:
        w.append(r)
    assert w.stats()["generation"] == 1
    w.close()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["snapshot-1.bin", "wal-1.log"]

    # A checkpoint that crashed mid-write leaves a .tmp: it must be ignored and removed.
    (tmp_path / "snapshot-2.tmp").write_bytes(b"LGSNP001" + struct.pack("<Q", 2) + b"\x05\x00\x00\x00junk")
    w, got = fresh(tmp_path)
    assert got == live + after
    assert w.stats()["generation"] == 1
    w.close()
    assert not (tmp_path / "snapshot-2.tmp").exists()


def test_crash_after_snapshot_rename_before_new_log(tmp_path):
    """Checkpoint step 2 never ran: snapshot-1.bin exists, wal-1.log doesn't. The snapshot alone is the state."""
    w, _ = fresh(tmp_path)
    for r in recs(5):
        w.append(r)
    live = recs(7, b"snap")
    w.checkpoint(live)
    w.close()
    (tmp_path / "wal-1.log").unlink()
    w, got = fresh(tmp_path)
    assert got == live
    w.append(b"more")
    w.close()
    assert fresh(tmp_path)[1] == live + [b"more"]


def test_corrupt_newest_snapshot_falls_back(tmp_path):
    """A damaged snapshot is skipped; the older generation, if still present, is used."""
    w, _ = fresh(tmp_path)
    data = recs(5)
    for r in data:
        w.append(r)
    w.close()
    raw = bytearray(b"LGSNP001" + struct.pack("<Q", 1) + struct.pack("<II", 4, 0) + b"oops")  # bad crc
    (tmp_path / "snapshot-1.bin").write_bytes(bytes(raw))
    w, got = fresh(tmp_path)
    assert got == data
    w.close()


def test_sigkill_loses_nothing(tmp_path):
    """write(2) put every record in the page cache before append() returned, so even
    sync="none" survives the process being killed."""
    n = 2000
    child = textwrap.dedent(f"""
        import sys, time
        sys.path.insert(0, {str(ROOT)!r})
        from llmgw.native import walstore
        w = walstore.Wal({str(tmp_path)!r}, sync="none")
        w.recover()
        for i in range({n}):
            w.append(b"record-%d" % i)
        print("done", flush=True)
        time.sleep(60)
    """)
    p = subprocess.Popen([sys.executable, "-c", child], stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline().strip() == "done"
    os.kill(p.pid, signal.SIGKILL)
    p.wait()
    w, got = fresh(tmp_path)
    assert len(got) == n and got[-1] == b"record-%d" % (n - 1)
    w.close()


def test_api_errors(tmp_path):
    with pytest.raises(ValueError):
        walstore.Wal(str(tmp_path), sync="sometimes")
    w = walstore.Wal(str(tmp_path))
    with pytest.raises(RuntimeError):
        w.append(b"before recover")
    w.recover()
    with pytest.raises(TypeError):
        w.checkpoint(["not bytes"])
    w.close()
    w.close()  # idempotent
    with pytest.raises(RuntimeError):
        w.append(b"after close")


def test_interval_mode_syncs_in_background(tmp_path):
    import time
    w = walstore.Wal(str(tmp_path), sync="interval", sync_interval_ms=5)
    w.recover()
    for i in range(100):
        w.append(b"%d" % i)
    time.sleep(0.1)
    s = w.stats()
    assert 1 <= s["syncs"] < 100  # group commit: far fewer fsyncs than appends
    w.close()
