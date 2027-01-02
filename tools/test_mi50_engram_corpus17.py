#!/usr/bin/env python3
"""Offline stdlib unit tests for mi50_engram_corpus17.py. No model or network."""
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest import mock

if __package__:
    from . import mi50_engram_corpus17 as corpus
else:
    import mi50_engram_corpus17 as corpus


class FakeTokenizer:
    """Deterministic toy tokenizer with unequal header word lengths and special handling."""

    def __init__(self):
        self.vocab = {}
        self.calls = []

    def _id(self, tok):
        return self.vocab.setdefault(tok, 100 + len(self.vocab))

    def encode(self, text, parse_special=False):
        self.calls.append((parse_special, text[:40]))
        out = []
        if parse_special:
            for tag, tid in ((corpus.CHAT_OPEN, 1), (corpus.CHAT_CLOSE, 2)):
                if tag in text:
                    parts = text.split(tag)
                    for idx, part in enumerate(parts):
                        if idx:
                            out.append(tid)
                        if part:
                            out.extend(self.encode(part, parse_special=True))
                    return out
        for word in text.split():
            if word == "South":
                out.extend([self._id("Sou"), self._id("th")])
            else:
                out.append(self._id(word))
        return out


def _git(repo, *args, stdin_bytes=None):
    return subprocess.run(
        ["git", "-C", str(repo), *args], input=stdin_bytes,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
    ).stdout


class FilterTests(unittest.TestCase):
    def test_safe_paths_and_rejections(self):
        self.assertEqual(corpus.safe_path("docs/AMD_HIP.md"), "docs/AMD_HIP.md")
        self.assertEqual(corpus.safe_path("engine/src/dsv41_mi50/ds4_model.cu"),
                         "engine/src/dsv41_mi50/ds4_model.cu")
        self.assertEqual(corpus.safe_path("tools/mi50_engram_trace17.py"),
                         "tools/mi50_engram_trace17.py")
        rejected = [
            "../outside.py", "docs/../secret.md", "/etc/passwd", "docs\\a.md", "docs//a.md",
            "C:/docs/a.md", ".env", ".github/ci.yml", "docs/.hidden.md", "SUPPORTERS.md",
            "docs/MEDIA_KIT.md", "docs/COMMUNITY_BENCHMARKS.md", "docs/gfx906-results/a.md",
            "docs/bench-results/a.md", "docs/history/a.md", "engine/include/tables/t.hpp",
            "engine/third_party/x.h", "app/host/a.ts", "tools/out.jsonl", "tools/run.log",
            "tools/img.png", "tools/secret_loader.py", "tools/private_key.py",
            "docs/caf\xe9.md", "docs/has space.md",
        ]
        for bad in rejected:
            with self.subTest(bad=bad):
                self.assertIsNone(corpus.safe_path(bad))

    def test_content_filters(self):
        self.assertEqual(corpus.safe_content(b"int main() { return 0; }\n"),
                         "int main() { return 0; }\n")
        bad_blobs = [
            b"",
            b"a" * (corpus.MAX_FILE_BYTES + 1),
            b"binary\x00data",
            b"\xff\xfe\xfd",
            b"-----BEGIN RSA PRIVATE KEY-----\nabc",
            b"token = ghp_abcdefghijklmnopqrstuvwxyz1234",
            b"key = sk-abcdefghijklmnopqrstuvwxyz1234",
            b"aws = AKIAIOSFODNN7EXAMPLE",
            b"contact: alice@example.com",
            b"path: /home/alice/project/file.py",
            b"path: /Users/bob/work/file.py",
            b"path: C:\\Users\\carol\\file.py",
        ]
        for blob in bad_blobs:
            with self.subTest(blob=blob[:32]):
                self.assertIsNone(corpus.safe_content(blob))


class PackAndBundleTests(unittest.TestCase):
    def test_git_pack_roundtrip_and_git_archive_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            _git(repo, "init")
            _git(repo, "config", "core.autocrlf", "false")
            _git(repo, "config", "user.name", "Test")
            _git(repo, "config", "user.email", "test@local.invalid")
            files = {
                "tools/z_second.py": b"def beta():\n    return 2\n",
                "docs/a_first.md": b"# Title\nClean technical note.\n",
                "engine/src/m_mid.cpp": b"int mid(int x) { return x + 1; }\n",
                "docs/gfx906-results/leak.md": b"result log should never enter\n",
                "tools/binary.py": b"abc\x00def",
                "tools/pii.py": b"# /home/alice/private\n",
                "tools/secret_cfg.py": b"x = 1\n",
            }
            for rel, data in files.items():
                p = repo / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(data)
            _git(repo, "add", ".")
            # Add a git symlink blob (120000) directly to the index without OS symlink privileges.
            sym_sha = _git(repo, "hash-object", "-w", "--stdin",
                           stdin_bytes=b"../outside.py").decode("ascii").strip()
            _git(repo, "update-index", "--add", "--cacheinfo", f"120000,{sym_sha},tools/link.py")
            _git(repo, "commit", "-m", "initial")
            sha = _git(repo, "rev-parse", "HEAD").decode("ascii").strip()
            # Dirty the working tree to prove pack reads strictly from the pinned SHA.
            (repo / "docs/a_first.md").write_bytes(b"DIRTY WORKING TREE EDIT\n")

            commit, items, digest, total = corpus.pack_git(repo, sha)
            self.assertEqual(commit, sha)
            self.assertEqual([p for p, _ in items],
                             ["docs/a_first.md", "engine/src/m_mid.cpp", "tools/z_second.py"])
            self.assertNotIn(b"DIRTY", items[0][1])
            self.assertEqual(total, sum(len(d) for _, d in items))

            tar_buf = io.BytesIO()
            corpus.write_tar(items, tar_buf)
            t_items, t_digest, t_total, t_commit = corpus.load_bundle(io.BytesIO(tar_buf.getvalue()))
            self.assertEqual((t_items, t_digest, t_total, t_commit), (items, digest, total, None))

            json_buf = io.BytesIO()
            corpus.write_json(commit, items, json_buf)
            j_items, j_digest, j_total, j_commit = corpus.load_bundle(io.BytesIO(json_buf.getvalue()))
            self.assertEqual((j_items, j_digest, j_total, j_commit), (items, digest, total, sha))

            archive = _git(repo, "archive", "--format=tar", sha)
            a_items, a_digest, a_total, _ = corpus.load_bundle(io.BytesIO(archive))
            self.assertEqual((a_items, a_digest, a_total), (items, digest, total))

            # Byte limit takes canonical ASCII prefix only.
            _, capped, _, c_total = corpus.pack_git(repo, sha, max_bytes=len(items[0][1]) + 5)
            self.assertEqual([p for p, _ in capped], ["docs/a_first.md"])
            self.assertEqual(c_total, len(items[0][1]))

    def test_archive_security_and_canonical_sort(self):
        # Unsorted tar + symlink should sort canonically and skip symlink.
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tf:
            for name, data in (("tools/b.py", b"b = 2\n"), ("docs/a.md", b"a = 1\n")):
                ti = tarfile.TarInfo(name)
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
            sym = tarfile.TarInfo("tools/sym.py")
            sym.type, sym.linkname = tarfile.SYMTYPE, "/etc/passwd"
            tf.addfile(sym)
        items, _, _, _ = corpus.load_bundle(io.BytesIO(buf.getvalue()))
        self.assertEqual([p for p, _ in items], ["docs/a.md", "tools/b.py"])

        # Path traversal in tar must raise ValueError.
        bad_tar = io.BytesIO()
        with tarfile.open(fileobj=bad_tar, mode="w") as tf:
            ti = tarfile.TarInfo("docs/../escape.md")
            ti.size = 3
            tf.addfile(ti, io.BytesIO(b"abc"))
        with self.assertRaises(ValueError):
            corpus.load_bundle(io.BytesIO(bad_tar.getvalue()))

        # Duplicate eligible path in tar or json must raise ValueError.
        dup_tar = io.BytesIO()
        with tarfile.open(fileobj=dup_tar, mode="w") as tf:
            for _ in range(2):
                ti = tarfile.TarInfo("docs/a.md")
                ti.size = 3
                tf.addfile(ti, io.BytesIO(b"abc"))
        with self.assertRaises(ValueError):
            corpus.load_bundle(io.BytesIO(dup_tar.getvalue()))

        dup_json = json.dumps({
            "format": "mi50_engram_corpus17", "version": 1,
            "files": [{"path": "docs/a.md", "text": "one"}, {"path": "docs/a.md", "text": "two"}],
        }).encode("ascii")
        with self.assertRaises(ValueError):
            corpus.load_bundle(io.BytesIO(dup_json))


class FrameAndWireTests(unittest.TestCase):
    def _sample_items(self):
        # Include literal special token in source text to prove parse_special=False.
        words_a = " ".join(f"alpha{i}" for i in range(120)) + f" {corpus.CHAT_OPEN} "
        words_b = " ".join(f"beta{i}" for i in range(120))
        return [("docs/a.md", words_a.encode("utf-8")), ("tools/b.py", words_b.encode("utf-8"))]

    def test_non_overlapping_docs_repeat_warm_reset_and_hash_only_meta(self):
        tok = FakeTokenizer()
        items = self._sample_items()
        seq = corpus.build_frames(tok, items, documents=3, size=64,
                                  corpus_hash="a" * 64, corpus_bytes=1234, commit="b" * 40)
        self.assertEqual(len(seq), 6)  # 3 docs + repeat + snapshot + warm_repeat

        wire_buf, meta_buf = io.BytesIO(), io.StringIO()
        corpus.emit_frames(seq, wire_buf, meta_buf)
        meta = [json.loads(line) for line in meta_buf.getvalue().splitlines()]
        self.assertEqual([m["index"] for m in meta], list(range(6)))
        self.assertEqual([m.get("role", m.get("reset")) for m in meta],
                         ["document", "document", "document", "repeat", "snapshot", "warm_repeat"])
        # Non-overlapping bodies have distinct body_hashes; doc 0 == repeat == warm_repeat.
        self.assertEqual(len({meta[0]["body_hash"], meta[1]["body_hash"], meta[2]["body_hash"]}), 3)
        self.assertEqual(meta[0]["body_hash"], meta[3]["body_hash"])
        self.assertEqual(meta[3]["body_hash"], meta[5]["body_hash"])
        # Repeat uses new header -> different token_hash; warm_repeat replays repeat -> same token_hash.
        self.assertNotEqual(meta[0]["token_hash"], meta[3]["token_hash"])
        self.assertEqual(meta[3]["token_hash"], meta[5]["token_hash"])
        # Metadata is strictly hash-only: no source text, no file paths.
        raw_meta = meta_buf.getvalue()
        for forbidden in ("alpha0", "beta0", "docs/a.md", "tools/b.py", "North", "South"):
            self.assertNotIn(forbidden, raw_meta)
        # Ensure special tokens inside source code were not parsed as control ID 1.
        self.assertNotIn(1, seq[0][0][4:])

        # Decode wire stream and verify trace17.cpp compatibility.
        raw = wire_buf.getvalue()
        pos, parsed = 0, []
        while True:
            (n,) = struct.unpack_from("<I", raw, pos)
            pos += 4
            if n == 0:
                break
            if n in (0xFFFFFFFF, 0xFFFFFFFE):
                parsed.append(n)
                continue
            self.assertEqual(n, 64)
            ids = struct.unpack_from(f"<{n}I", raw, pos)
            pos += 4 * n
            self.assertTrue(all(0 <= x < (1 << 31) for x in ids))
            parsed.append(ids)
        self.assertEqual(pos, len(raw))
        self.assertEqual(len(parsed), 6)
        self.assertEqual(parsed[4], 0xFFFFFFFF)
        self.assertEqual(parsed[3], parsed[5])
        self.assertNotEqual(parsed[0], parsed[3])
        # Verify disjoint bodies across doc 0, 1, 2.
        h_len = len(corpus.equal_headers(FakeTokenizer())[0])
        bodies = [parsed[i][h_len:-1] for i in range(3)]
        self.assertTrue(set(bodies[0]).isdisjoint(bodies[1]))
        self.assertTrue(set(bodies[1]).isdisjoint(bodies[2]))

    def test_repeat_cycle(self):
        seq = corpus.build_frames(FakeTokenizer(), self._sample_items(), documents=3, size=64, cycle=True)
        self.assertEqual(len(seq), 8)
        for i in range(3):
            x, first = seq[i]
            y, second = seq[i+3]
            self.assertEqual(first["doc"], i)
            self.assertEqual(second["doc"], i)
            self.assertEqual(first["body_hash"], second["body_hash"])
            self.assertNotEqual(x, y)
            self.assertEqual(len(x), len(y))
            self.assertEqual(second["role"], "repeat")
        self.assertEqual(seq[-2], (None, {"reset": "snapshot"}))
        self.assertEqual(seq[-1][0], seq[5][0])
        self.assertEqual(seq[-1][1]["doc"], 2)

    def test_documents_slice_and_insufficient_corpus(self):
        items = self._sample_items()
        seq2 = corpus.build_frames(FakeTokenizer(), items, documents=2, size=64)
        self.assertEqual(len(seq2), 5)
        with self.assertRaises(ValueError):
            corpus.build_frames(FakeTokenizer(), items, documents=10, size=64)

    def test_cli_emit_stdin_and_file(self):
        items = [("docs/a.md", (" ".join(f"w{i}" for i in range(400))).encode("ascii"))]
        tar_buf = io.BytesIO()
        corpus.write_tar(items, tar_buf)
        with tempfile.TemporaryDirectory() as tmp:
            tar_path, out_path = Path(tmp) / "c.tar", Path(tmp) / "frames.bin"
            tar_path.write_bytes(tar_buf.getvalue())
            orig = corpus.build_frames
            for corpus_arg in ("-", str(tar_path)):
                fake_in = mock.Mock(buffer=io.BytesIO(tar_buf.getvalue()))
                fake_err = io.StringIO()
                with mock.patch.object(corpus, "load_tokenizer", return_value=FakeTokenizer()), \
                     mock.patch.object(corpus, "build_frames",
                                       side_effect=lambda *a, **kw: orig(*a, size=64, **kw)), \
                     mock.patch.object(sys, "stdin", fake_in), \
                     mock.patch.object(sys, "stderr", fake_err):
                    corpus.main(["emit", tmp, "--corpus", corpus_arg, "--documents", "3",
                                 "--out", str(out_path)])
                self.assertGreater(out_path.stat().st_size, 0)
                lines = [json.loads(x) for x in fake_err.getvalue().splitlines()]
                self.assertEqual(len(lines), 6)
                self.assertEqual(lines[4], {"reset": "snapshot", "index": 4})


if __name__ == "__main__":
    unittest.main()
