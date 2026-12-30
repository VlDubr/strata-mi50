"""Exercise setup's DeepSeek-V4.1-Flash-1214 installer without a GPU, network or model files.

The current installer loads five-shard GGUFs directly. The fork's prebuilt
--pack server route is exercised separately in serve/test_dsv41.py.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import setup  # noqa: E402
from strata_control import dsv41_family as fam  # noqa: E402


class Entries(unittest.TestCase):
    def test_not_a_pack_or_single_file_family(self):
        self.assertNotIn(fam.FAMILY, setup.FAMILIES)
        self.assertNotIn(fam.FAMILY, setup.OWN_PATH_FAMILIES)
        family = setup.DSV41_FAMILIES[fam.FAMILY]
        self.assertEqual(family["arch"], "deepseek41")
        self.assertEqual(tuple(family["models"]), fam.BUILDS)
        for model in family["models"].values():
            self.assertEqual(model["format"], "gguf")

    def test_config_read_back(self):
        with tempfile.TemporaryDirectory() as d:
            for model in fam.BUILDS:
                with self.subTest(model=model):
                    p = Path(d) / f"strata-{fam.TAG}{model.lower()}.json"
                    p.write_text(json.dumps({"args": ["--model", fam.build_file(model), "--max-context", "8192"],
                                             "port": 8080, "gpu": [0, 1, 2, 3]}))
                    ch = setup.choices_from_config(p)
                    self.assertEqual((ch["family"], ch["model"], ch["context"], ch["gpu"]),
                                     ("deepseek41", model, 8192, [0, 1, 2, 3]))


class Install(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.folder = self.root / "models" / fam.FAMILY
        self.folder.mkdir(parents=True)
        self.output = stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.gpu = {"index": 0, "vram_gb": 32.0, "name": "MI50", "vendor": "amd"}
        self.engine = stack.enter_context(mock.patch.object(setup, "engine_step", return_value=(
            None, self.root / "engine", {}, [], self.gpu, "none")))
        self.free = stack.enter_context(mock.patch.object(setup, "free_gb", return_value=900.0))
        self.download = stack.enter_context(mock.patch.object(setup, "download", side_effect=self.fetch))
        self.verify = stack.enter_context(mock.patch.object(setup, "verify_sha256"))
        self.script = stack.enter_context(mock.patch.object(setup, "write_run_script", return_value=self.root / "run.sh"))
        self.tokenizer = mock.Mock()
        stack.enter_context(mock.patch.dict(sys.modules, {"strata_tokenizer": self.tokenizer}))
        stack.enter_context(mock.patch.dict(os.environ, {fam.SOURCE_ENV: "https://mirror.example.test/ds41"}))
        stack.enter_context(mock.patch.object(fam, "backend_of", return_value="hip"))
        stack.enter_context(mock.patch.object(fam, "backend_shipped", return_value=True))
        stack.enter_context(mock.patch.object(setup, "pip_install"))
        stack.enter_context(mock.patch.object(setup, "data_folder_for", return_value=(self.root, [])))
        stack.enter_context(mock.patch.object(setup, "home", return_value=self.root))
        stack.enter_context(mock.patch.object(setup, "_RUN_CONFIGS", []))
        stack.enter_context(mock.patch.dict(setup.SHAPE_ENGINE, clear=True))
        stack.enter_context(mock.patch.dict(setup._CUSTOM, clear=True))

    @staticmethod
    def fetch(url, dst, filename, *, expect):
        dst.write_bytes(b"GGUF")
        setup.mark(dst)

    def install(self, model="IQ2_XXS", context=65536, cards=4, ram=251.0, **kw):
        args = argparse.Namespace(model=model, context=context, yes=True, models_dir=self.root / "models", **kw)
        multi = list(range(cards)) if cards > 1 else []
        return setup.install_dsv41(args, fam.FAMILY, self.gpu, True, [], None, multi, 8080, ram, None)

    def config(self):
        self.script.assert_called_once()
        path = self.script.call_args.args[1]
        return json.loads(path.read_text(encoding="utf-8"))

    def test_five_shards_and_companions_are_wired_into_the_hip_config(self):
        self.assertEqual(self.install(parallel=4), 0)
        shards = fam.shards_of("GSQ-RCO-IQ2_XXS")
        names = [*shards, fam.ENGRAM_IQ4_FILE, fam.DSPARK_FILE, fam.MMPROJ_FILE]
        self.assertEqual([c.args[2] for c in self.download.call_args_list], names)
        for c, name in zip(self.download.call_args_list, names):
            self.assertEqual(c.args[:2], (f"https://mirror.example.test/ds41/{name}", self.folder / name))
            self.assertEqual(c.kwargs["expect"][0], fam.size_of(name))
        self.verify.assert_called_once_with(self.folder / fam.MMPROJ_FILE, fam.size_of(fam.MMPROJ_FILE),
                                            fam.VISION_SHA256, own=False)
        cfg = self.config()
        self.assertEqual((cfg["exe"], cfg["arch"], cfg["backend"]), ("component:strata-dsv41", "deepseek41", "hip"))
        args = cfg["args"]
        self.assertNotIn("--pack", args)
        for flag, value in (("--model", str(self.folder / shards[0])), ("--max-context", "65536"),
                            ("--parallel", "4"), ("--gpus", "0,1,2,3"), ("--vision-mode", "gpu")):
            self.assertEqual(setup.flag_value(args, flag), value, flag)
        for flag, key, name in (("--engram", fam.ENGRAM_CONFIG_KEY, fam.ENGRAM_IQ4_FILE),
                                ("--dspark-gguf", fam.DSPARK_CONFIG_KEY, fam.DSPARK_FILE),
                                ("--mmproj", fam.VISION_CONFIG_KEY, fam.MMPROJ_FILE)):
            self.assertEqual(setup.flag_value(args, flag), str(self.folder / name))
            self.assertEqual(cfg[key], str(self.folder / name))
        tok = Path(cfg["tokenizer"])
        self.tokenizer.extract_dir.assert_called_once_with(self.folder / shards[0], tok)
        self.assertEqual((tok / "chat_template.jinja").read_bytes(),
                         (ROOT / "serve/fixtures/deepseek41/chat_template.jinja").read_bytes())
        ch = setup.choices_from_config(self.script.call_args.args[1])
        self.assertEqual((ch["model"], ch["vision"], ch["mtp"]), ("GSQ-RCO-IQ2_XXS", "yes", "on"))

    def test_second_size_reuses_companions_and_only_requires_disk_for_new_shards(self):
        self.assertEqual(self.install(), 0)
        self.download.reset_mock()
        self.free.return_value = 110.0  # IQ1_S shards need 103.84 GB, the Engram alone needs another 110.60 GB.
        self.assertEqual(self.install(model="IQ1_S"), 0)
        self.assertEqual([c.args[2] for c in self.download.call_args_list], list(fam.shards_of("GSQ-RCO-IQ1_S")))

    def test_automatic_size_takes_all_selected_cards_into_account(self):
        for n, build in ((1, "GSQ-RCO-IQ1_S"), (4, "GSQ-RCO-IQ2_XXS")):
            with self.subTest(cards=n):
                self.script.reset_mock()
                self.assertEqual(self.install(model=None, cards=n, ram=64.0), 0)
                args = self.config()["args"]
                self.assertEqual(setup.flag_value(args, "--model"), str(self.folder / fam.build_file(build)))
                self.assertEqual(setup.flag_value(args, "--gpus"), None if n == 1 else "0,1,2,3")

    def test_unavailable_optional_download_disables_only_that_companion(self):
        def fetch(url, dst, filename, *, expect):
            if filename == fam.MMPROJ_FILE:
                setup.fail("vision mirror unavailable")
            self.fetch(url, dst, filename, expect=expect)

        self.download.side_effect = fetch
        self.assertEqual(self.install(), 0)
        cfg = self.config()
        self.assertIn(fam.DSPARK_CONFIG_KEY, cfg)
        self.assertIn(fam.ENGRAM_CONFIG_KEY, cfg)
        self.assertNotIn(fam.VISION_CONFIG_KEY, cfg)
        self.assertNotIn("--mmproj", cfg["args"])
        self.assertEqual(setup.flag_value(cfg["args"], "--vision"), "off")
        self.assertIn("Vision mmproj is off", self.output.getvalue())

    def test_not_enough_disk_for_the_engram_stops_before_downloading(self):
        self.free.return_value = 150.0  # enough for IQ2_XXS without the Engram
        with self.assertRaises(SystemExit) as exc:
            self.install(vision="no", mtp="off")
        self.assertEqual(exc.exception.code, 1)
        self.assertIn("not enough free disk space", self.output.getvalue())
        self.download.assert_not_called()
        self.script.assert_not_called()

    def test_no_engine_stops_before_the_download(self):
        self.engine.side_effect = SystemExit(1)
        with self.assertRaises(SystemExit):
            self.install()
        self.download.assert_not_called()
        self.script.assert_not_called()

    def test_unavailable_backend_stops_before_packages_or_model(self):
        with mock.patch.object(fam, "backend_shipped", return_value=False), self.assertRaises(SystemExit):
            self.install()
        setup.pip_install.assert_not_called()
        self.engine.assert_not_called()
        self.download.assert_not_called()

    def test_local_shard_set_uses_first_shard_and_respects_disabled_companions(self):
        shards = fam.shards_of("GSQ-RCO-IQ1_M")
        for name in (*shards, fam.ENGRAM_Q8_FILE, fam.DSPARK_FILE, fam.MMPROJ_FILE):
            (self.folder / name).write_bytes(b"GGUF")
        self.assertEqual(self.install(model=None, gguf_dir=self.folder / shards[2], mtp="off", vision="no"), 0)
        self.free.assert_not_called()
        self.download.assert_not_called()
        cfg = self.config()
        self.assertEqual(cfg["own_gguf_dir"], str(self.folder))
        self.assertEqual(cfg["model_name"], fam.TAG + "gsq-rco-iq1_m")
        args = cfg["args"]
        self.assertEqual(setup.flag_value(args, "--model"), str(self.folder / shards[0]))
        self.assertEqual(setup.flag_value(args, "--engram"), str(self.folder / fam.ENGRAM_Q8_FILE))
        for flag in ("--vision", "--dspark"):
            self.assertEqual(setup.flag_value(args, flag), "off")
        self.assertNotIn("--mmproj", args)
        self.assertNotIn("--dspark-gguf", args)

    def test_local_iq2_xs_is_used_in_place_without_downloading_optional_files(self):
        path = self.folder / "deepseek-v4.1-flash-1214-uncensored-iq2_xs.gguf"
        path.write_bytes(b"GGUF")
        self.assertEqual(self.install(model=None, gguf_dir=path, parallel=4), 0)
        self.download.assert_not_called()
        args = self.config()["args"]
        self.assertEqual(setup.flag_value(args, "--model"), str(path))
        self.assertEqual(setup.flag_value(args, "--parallel"), "4")
        self.assertEqual(setup.flag_value(args, "--dspark"), "off")
        self.assertEqual(setup.flag_value(args, "--vision"), "off")
        self.assertNotIn("--engram", args)

    def test_incomplete_own_shards_stop_without_a_network_fallback(self):
        (self.folder / fam.build_file("GSQ-RCO-IQ2_XXS")).write_bytes(b"GGUF")
        with self.assertRaises(SystemExit):
            self.install(gguf_dir=self.folder)
        self.assertIn(str(self.folder), self.output.getvalue())
        self.engine.assert_not_called()
        self.download.assert_not_called()
        self.script.assert_not_called()


class CardsAndLayout(unittest.TestCase):
    def test_the_pci_ids_name_the_card_when_kfd_and_rocminfo_say_nothing(self):
        from strata_control import engine_component as ec
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            for name, vendor, device in (("card0", "0x1002", "0x744c"), ("card1", "0x10de", "0x2684"), ("card0-DP-1", "0x1002", "0x7550"),
                                         ("card2", "0x1002", "0x1234")):
                (t / name / "device").mkdir(parents=True)
                (t / name / "device" / "vendor").write_text(vendor + "\n")
                (t / name / "device" / "device").write_text(device + "\n")
            self.assertEqual(ec.hip_archs_from_pci(str(t), lspci=False), ["gfx1100"])      # the NVIDIA card, the connector and the unknown id give nothing
        with tempfile.TemporaryDirectory() as t:
            line = ("03:00.0 VGA compatible controller [0300]: Advanced Micro Devices, Inc. [AMD/ATI] Navi 31 [Radeon RX 7900 XTX] [1002:744c] (rev c8)\n"
                    "0e:00.0 Display controller [0380]: Advanced Micro Devices, Inc. [AMD/ATI] Raphael [1002:164e] (rev c1)\n")
            with mock.patch.object(ec, "os", argparse.Namespace(name="posix")), \
                 mock.patch("shutil.which", lambda n: "/usr/bin/lspci"), \
                 mock.patch.object(ec.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a[0], 0, line, "")):
                self.assertEqual(ec.hip_archs_from_pci(t), ["gfx1100"])                      # the integrated Raphael is no card

    @unittest.skipIf(os.name == "nt", "reads the Linux sysfs paths")
    def test_the_hardware_probe_falls_back_to_the_pci_ids(self):
        from strata_control import engine_component as ec, updater
        with mock.patch("shutil.which", lambda n: None), mock.patch.object(Path, "is_dir", lambda self: False), \
             mock.patch.object(ec, "hip_archs_from_pci", lambda *a, **k: ["gfx1100"]):
            self.assertEqual(updater._gfx_names(), ["gfx1100"])
