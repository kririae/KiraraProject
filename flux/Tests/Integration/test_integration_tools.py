"""Contract tests for FLux integration metrics, log parsing, ABBA gating, and static reports."""

from __future__ import annotations

import json
import math
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import mitsuba as mi
import numpy as np

INTEGRATION_DIR = Path(__file__).resolve().parent
if str(INTEGRATION_DIR) not in sys.path:
    sys.path.insert(0, str(INTEGRATION_DIR))

import bench
import bench_gate
import bench_runtime
import compare
import log_parser
import report


_COLD_OPTIX_LOG = """\
[2026-12-18 11:00:00.100] [flux] [I] OptixDeviceSession: using CUDA device 0 ('NVIDIA GeForce RTX 3090')
[2026-12-18 11:00:00.101] [flux] [I] OptixDeviceSession: estimated resident threads 33538
[2026-12-18 11:00:00.102] [flux] [I] adaptive sampling noise threshold 0.01, min samples 16
[2026-12-18 11:00:00.200] [flux] [D] OptiX [COMPILER]: Function properties for __miss__megakernel__1
\tregister count                     : 26
\tdirect stack size (bytes)          : 0
\tdirect spills (bytes)              : 0
\tcontinuation stack size (bytes)    : 32
\tcontinuation spills (bytes)        : 0
[2026-12-18 11:00:00.210] [flux] [D] OptiX [COMPILER]: Function properties for __raygen__megakernel__1
\tregister count                     : 154
\tdirect stack size (bytes)          : 48
\tdirect spills (bytes)              : 40
\tcontinuation stack size (bytes)    : 224
\tcontinuation spills (bytes)        : 339
[2026-12-18 11:00:00.215] [flux] [D] OptiX [COMPILER]: Function properties for __direct_callable__bsdf__s0
\tregister count                     : 84
\tdirect stack size (bytes)          : 24
\tdirect spills (bytes)              : 0
\tcontinuation stack size (bytes)    : 0
\tcontinuation spills (bytes)        : 0
[2026-12-18 11:00:00.216] [flux] [D] OptiX [COMPILER]: Function properties for __direct_callable__edf__s0
\tregister count                     : 32
\tdirect stack size (bytes)          : 40
\tdirect spills (bytes)              : 0
\tcontinuation stack size (bytes)    : 0
\tcontinuation spills (bytes)        : 0
[2026-12-18 11:00:00.220] [flux] [D] OptiX [COMPILER]: Info: Module Statistics
Info: Properties for entry function "__raygen__megakernel"
\tbasic block(s)                     : 442
\tinstruction(s)                     : 6959
[2026-12-18 11:00:00.230] [flux] [D] OptiX stack sizes (bytes): raygen=224, miss=32, closest-hit=0, any-hit=0, intersection=0, continuation-callable=0, direct-callable=40
[2026-12-18 11:00:00.240] [flux] [I] OptixContext: compile statistics
\tnew shader(s)                      :        1
\tlive shader(s)                     :        1
\twall time (ms)                     :   1276.4
\tSlang, summed (ms)                 :    565.5
\tNVRTC, summed (ms)                 :    276.0
\tshader module, summed (ms)         :     36.9
\tmegakernel module (ms)             :    391.3
\tlink (ms)                          :      6.8
[2026-12-18 11:00:00.241] [flux] [D] OptixContext: statistics for each new shader
\tshader_abc123.cu                     565.5  276.0   36.9   24    8
[2026-12-18 11:00:00.700] [flux] [I] render statistics
\tcamera paths                       : 16777216
\trender time (ms)                   :    500.0
\tthroughput (Mpaths/s)              :     33.6
[2026-12-18 11:00:00.800] [flux] [I] render statistics
\tcamera paths                       : 16777216
\trender time (ms)                   :    412.5
\tthroughput (Mpaths/s)              :     40.7
"""

_CACHE_HIT_LOG = """\
[2026-12-18 11:01:00.100] [flux] [D] OptiX [DISKCACHE]: Cache hit for key: 0123456789abcdef
[2026-12-18 11:01:00.120] [flux] [I] OptixContext: compile statistics
\tnew shader(s)                      :        0
\tlive shader(s)                     :        0
\twall time (ms)                     :      9.0
\tSlang, summed (ms)                 :      0.0
\tNVRTC, summed (ms)                 :      0.0
\tshader module, summed (ms)         :      0.0
\tmegakernel module (ms)             :      1.0
\tlink (ms)                          :      8.0
[2026-12-18 11:01:00.500] [flux] [I] render statistics
\tcamera paths                       :  4194304
\trender time (ms)                   :      5.9
\tthroughput (Mpaths/s)              :    705.2
"""


def _read_png_u8(path: Path) -> np.ndarray:
    bmp = mi.Bitmap(str(path))
    assert bmp.pixel_format() == mi.Bitmap.PixelFormat.RGB
    assert bmp.component_format() == mi.Struct.Type.UInt8
    return np.array(bmp, dtype=np.uint8)


class CompareMetricsTests(unittest.TestCase):
    def test_measure_image_exact_small_integers_and_compare_agreement(self) -> None:
        image = np.array([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]], dtype=np.float64)
        expected = np.array([[[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]], dtype=np.float64)
        m = compare.measure_image(image, expected, relmse_epsilon=1e-4)
        c, err = compare.compare(image, expected)

        self.assertAlmostEqual(m["mae"], 2.0)
        self.assertAlmostEqual(m["mean_bias"], 2.0)
        self.assertAlmostEqual(m["max_error"], 4.0)
        self.assertAlmostEqual(m["rmse"], math.sqrt(34.0 / 6.0))
        self.assertEqual(m["mean"], [2.5, 3.5, 4.5])
        self.assertEqual(m["max_linear"], 6.0)
        self.assertEqual((m["nan_count"], m["inf_count"], m["neg_count"]), (0, 0, 0))
        self.assertEqual(m["finite_fraction"], 1.0)
        self.assertEqual((m["width"], m["height"]), (2, 1))
        self.assertAlmostEqual(m["mae"], c["mae"])
        self.assertAlmostEqual(m["rmse"], c["rmse"])
        self.assertAlmostEqual(m["max_error"], c["max_error"])
        self.assertAlmostEqual(float(err.mean()), 2.0)

    def test_trimmed_relmse_rejects_firefly_and_float32_hdr_does_not_overflow(self) -> None:
        expected = np.zeros((100, 100, 3), dtype=np.float64)
        image = np.zeros_like(expected)
        image[0, 0, 0] = 100.0
        m = compare.measure_image(image, expected, relmse_epsilon=1e-4)
        self.assertGreater(m["relmse"], 3000.0)
        self.assertEqual(m["trimmed_relmse"], 0.0)

        f32_hi = np.full((2, 2, 3), 1e20, dtype=np.float32)
        f32_zero = np.zeros((2, 2, 3), dtype=np.float32)
        m_hi = compare.measure_image(f32_hi, f32_zero)
        self.assertAlmostEqual(m_hi["rmse"], 1e20, delta=1e14)
        json.dumps(m_hi, allow_nan=False)

    def test_non_finite_negative_and_all_nan_json_strict(self) -> None:
        image = np.array([[[np.nan, np.inf, -np.inf], [-0.25, -0.0, 1.0]]], dtype=np.float64)
        expected = np.zeros_like(image)
        m = compare.measure_image(image, expected)
        self.assertEqual(m["nan_count"], 1)
        self.assertEqual(m["inf_count"], 2)
        self.assertEqual(m["neg_count"], 1)
        self.assertAlmostEqual(m["finite_fraction"], 0.5)
        self.assertEqual(m["max_linear"], 1.0)
        json.dumps(m, allow_nan=False)

        one_ch_nan = np.array([[[np.nan, 0.5, 2.0]]], dtype=np.float64)
        m_ch = compare.measure_image(one_ch_nan, np.zeros_like(one_ch_nan))
        self.assertIsNone(m_ch["mean"])
        self.assertEqual(m_ch["max_linear"], 2.0)

        all_nan = np.full((2, 2, 3), np.nan, dtype=np.float64)
        m_nan = compare.measure_image(all_nan, np.zeros_like(all_nan))
        for key in (
            "mae", "rmse", "relmse", "trimmed_relmse", "mean_bias", "max_error", "mean", "max_linear"
        ):
            self.assertIsNone(m_nan[key])
        self.assertEqual(m_nan["nan_count"], 12)
        self.assertEqual(m_nan["finite_fraction"], 0.0)
        json.dumps(m_nan, allow_nan=False)

    def test_hdr_values_above_float16_roundtrip_exr_without_overflow(self) -> None:
        hdr = np.full((4, 4, 3), 100000.0, dtype=np.float64)
        with tempfile.TemporaryDirectory() as td:
            exr = Path(td) / "bright.exr"
            compare.write_image(exr, hdr)
            loaded = compare.read_image(exr)
        m = compare.measure_image(loaded, hdr)
        self.assertEqual(m["inf_count"], 0)
        self.assertEqual(m["nan_count"], 0)
        self.assertAlmostEqual(m["max_linear"], 100000.0)
        self.assertEqual(m["mae"], 0.0)

    def test_srgb_and_diff_png_oracles_box_smoothing_and_firefly_isolation(self) -> None:
        self.assertEqual(len(compare.DIAGNOSTIC_SCALES["abs_stops"]), 9)
        self.assertEqual(len(compare.DIAGNOSTIC_SCALES["bias_stops"]), 9)
        self.assertEqual(compare.DIAGNOSTIC_SCALES["bias_stops"][4], "#dddddd")

        cand = np.zeros((1, 5, 3), dtype=np.float64)
        ref = np.zeros((1, 5, 3), dtype=np.float64)
        cand[0, 0] = [0.0, 0.0, 0.0]
        cand[0, 1] = [0.5, 0.5, 0.5]
        cand[0, 2] = [1.0, 1.0, 1.0]
        cand[0, 3] = [1e-2, 1e-2, 1e-2]
        cand[0, 4] = [np.nan, 0.0, 0.0]
        ref[0, 1] = [0.5, 0.5, 0.5]

        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            compare.write_srgb_png(cand, out / "render.png")
            written = compare.write_diff_pngs(cand, ref, out, prefix="ab_")
            self.assertEqual(
                written,
                {"ab_diff_abs_png": "ab_diff_abs.png", "ab_diff_bias_png": "ab_diff_bias.png"},
            )
            srgb = _read_png_u8(out / "render.png")
            abs_img = _read_png_u8(out / "ab_diff_abs.png")
            bias_img = _read_png_u8(out / "ab_diff_bias.png")

        self.assertEqual(tuple(srgb[0, 1]), (188, 188, 188))
        self.assertEqual(tuple(srgb[0, 4]), (255, 0, 255))
        self.assertEqual(tuple(abs_img[0, 0]), (0x0C, 0x0C, 0x10))
        self.assertEqual(tuple(abs_img[0, 2]), (252, 253, 191))
        self.assertEqual(tuple(abs_img[0, 3]), (183, 55, 121))
        self.assertEqual(tuple(abs_img[0, 4]), (0, 255, 255))
        self.assertEqual(tuple(bias_img[0, 4]), (255, 0, 255))

        # Box smoothing spreads a warm impulse to neighbors while confining a 1e15 firefly.
        zeros = np.zeros((16, 16, 3), dtype=np.float64)
        impulse = np.zeros_like(zeros)
        impulse[2, 2] = 1e15
        impulse[12, 12] = 0.49
        impulse[12, 13] = np.nan
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            compare.write_diff_pngs(impulse, zeros, out, prefix="b_")
            b_img = _read_png_u8(out / "b_diff_bias.png")
            self.assertEqual(tuple(b_img[8, 8]), (0xDD, 0xDD, 0xDD))
            self.assertEqual(tuple(b_img[8, 15]), (0xDD, 0xDD, 0xDD))
            self.assertEqual(tuple(b_img[15, 8]), (0xDD, 0xDD, 0xDD))
            # Neighbor of (12, 12) receives 0.49 / 48 valid pixels > 0.01 (warm, not #dddddd).
            self.assertGreater(int(b_img[12, 11, 0]), int(b_img[12, 11, 2]))
            # Masked NaN normalization: all finite neighbors of 0.05 stay at saturated warm end.
            warm_nan = np.full((7, 7, 3), 0.05, dtype=np.float64)
            warm_nan[0, 0] = np.nan
            compare.write_diff_pngs(warm_nan, np.zeros_like(warm_nan), out, prefix="w_")
            self.assertEqual(tuple(_read_png_u8(out / "w_diff_bias.png")[3, 3]), (180, 4, 38))
            cool = np.full((7, 7, 3), -0.05, dtype=np.float64)
            compare.write_diff_pngs(cool, np.zeros_like(cool), out, prefix="c_")
            self.assertEqual(tuple(_read_png_u8(out / "c_diff_bias.png")[3, 3]), (59, 76, 192))

    def test_shape_preconditions_raise(self) -> None:
        with self.assertRaises(ValueError):
            compare.measure_image(np.zeros((2, 2, 3)), np.zeros((2, 3, 3)))
        with self.assertRaises(ValueError):
            compare.measure_image(np.zeros((2, 2, 4)), np.zeros((2, 2, 4)))
        with self.assertRaises(ValueError):
            compare.measure_image(np.zeros((0, 0, 3)), np.zeros((0, 0, 3)))
        with self.assertRaises(ValueError):
            compare.write_srgb_png(np.zeros((2, 2, 4)), Path("unused.png"))
        with self.assertRaises(ValueError):
            compare.write_diff_pngs(np.zeros((2, 2, 3)), np.zeros((2, 3, 3)), Path("."))


class LogParserTests(unittest.TestCase):
    def test_cold_optix_log_trials_shaders_and_debug_ansi_crlf_equivalence(self) -> None:
        parsed = log_parser.parse_flux_log(_COLD_OPTIX_LOG, expect_cold_optix=True)
        self.assertEqual(parsed["device_name"], "NVIDIA GeForce RTX 3090")
        self.assertEqual(parsed["estimated_resident_threads"], 33538)
        self.assertFalse(parsed["disk_cache_hit"])
        self.assertEqual(parsed["adaptive"], {"noise_threshold": 0.01, "min_samples": 16})
        self.assertEqual(parsed["raygen_properties"]["register_count"], 154)
        self.assertEqual(parsed["raygen_properties"]["direct_stack_bytes"], 48)
        self.assertEqual(parsed["raygen_properties"]["direct_spills_bytes"], 40)
        self.assertEqual(parsed["raygen_properties"]["continuation_stack_bytes"], 224)
        self.assertEqual(parsed["raygen_properties"]["continuation_spills_bytes"], 339)
        self.assertEqual(parsed["raygen_properties"]["basic_blocks"], 442)
        self.assertEqual(parsed["raygen_properties"]["instructions"], 6959)
        self.assertEqual(parsed["callable_properties"]["max_shader_direct_stack_bytes"], 40)
        self.assertEqual(len(parsed["compile_stats"]["shaders"]), 1)
        self.assertEqual(parsed["compile_stats"]["shaders"][0]["name"], "shader_abc123.cu")
        self.assertEqual(parsed["stack_sizes"]["raygen"], 224)
        self.assertEqual(parsed["render_stats"]["elapsed_ms"], 412.5)
        self.assertEqual([t["elapsed_ms"] for t in parsed["render_stats_trials"]], [500.0, 412.5])
        self.assertEqual(parsed["warnings"], [])

        decorated = re.sub(
            r"(\[[A-Z]\]) ",
            lambda m: f"\x1b[32m{m.group(1)}\x1b[0m [OptixContext.cpp:42] ",
            _COLD_OPTIX_LOG,
        ).replace("\n", "\r\n")
        self.assertEqual(log_parser.parse_flux_log(decorated, expect_cold_optix=True), parsed)

    def test_miss_only_disk_cache_hit_zero_shaders_and_malformed_numbers(self) -> None:
        miss_only = "\n".join(
            line for line in _COLD_OPTIX_LOG.splitlines() if "__raygen__megakernel" not in line
        )
        p_miss = log_parser.parse_flux_log(miss_only, expect_cold_optix=True)
        self.assertIsNone(p_miss["raygen_properties"])
        self.assertIn("missing_raygen_compiler_properties", p_miss["warnings"])

        p_hit = log_parser.parse_flux_log(_CACHE_HIT_LOG, expect_cold_optix=True)
        self.assertTrue(p_hit["disk_cache_hit"])
        self.assertIsNone(p_hit["raygen_properties"])
        self.assertEqual(p_hit["callable_properties"]["max_shader_direct_stack_bytes"], 0)
        self.assertEqual(
            p_hit["warnings"], ["optix_disk_cache_hit", "missing_raygen_compiler_properties"]
        )

        malformed = _COLD_OPTIX_LOG.replace("412.5", "N/A").replace("154", "???")
        p_bad = log_parser.parse_flux_log(malformed, expect_cold_optix=True)
        self.assertIsNone(p_bad["render_stats"])
        self.assertIsNone(p_bad["raygen_properties"])
        self.assertIn("missing_render_stats", p_bad["warnings"])
        self.assertIn("missing_raygen_compiler_properties", p_bad["warnings"])


class BenchLogicTests(unittest.TestCase):
    def test_load_perf_catalog_and_precondition_rejections(self) -> None:
        policy, cases, _ = bench_gate.load_perf_catalog()
        self.assertGreaterEqual(policy["abba_blocks"], 2)
        self.assertTrue(policy["ray_query"])
        self.assertTrue(all(c["ray_query"] for c in cases))

        _, wf_only, _ = bench_gate.load_perf_catalog(mode_filter="wf")
        self.assertTrue(wf_only)
        self.assertTrue(all(c["wavefront"] and c["scheduling"] == "wf" for c in wf_only))

        _, one_scene, _ = bench_gate.load_perf_catalog(case_ids=["mtlx_cbox"])
        self.assertEqual([c["id"] for c in one_scene], ["mtlx_cbox@mk", "mtlx_cbox@wf"])

        _, one_mode, _ = bench_gate.load_perf_catalog(case_ids=["mtlx_cbox@wf"])
        self.assertEqual([c["id"] for c in one_mode], ["mtlx_cbox@wf"])

        _, mixed, _ = bench_gate.load_perf_catalog(case_ids=["mega_stress", "mtlx_cbox@wf"])
        self.assertEqual(
            [c["id"] for c in mixed], ["mtlx_cbox@wf", "mega_stress@mk", "mega_stress@wf"]
        )

        _, combined, _ = bench_gate.load_perf_catalog(case_ids=["mtlx_cbox"], mode_filter="mk")
        self.assertEqual([c["id"] for c in combined], ["mtlx_cbox@mk"])

        with self.assertRaises(bench_gate.PreconditionError):
            bench_gate.load_perf_catalog(blocks_override=1)

        with self.assertRaises(bench_gate.PreconditionError):
            bench_gate.load_perf_catalog(case_ids=["mtlx_cbox@wf"], mode_filter="mk")

        with self.assertRaises(bench_gate.PreconditionError):
            bench_gate.load_perf_catalog(case_ids=["sobol_cbox", "mtlx_cbox@wf"], mode_filter="mk")

        with self.assertRaises(bench_gate.PreconditionError):
            bench_gate.load_correctness_cases(case_ids=["no_such_case"])

        with tempfile.TemporaryDirectory() as td:
            bad_policy = Path(td) / "extra_policy.toml"
            bad_policy.write_text("[policy]\nwarn_pct = 1.0\n", encoding="utf-8")
            with self.assertRaises(bench_gate.PreconditionError):
                bench_gate.load_perf_catalog(extra_cases_path=bad_policy)

            bad_spp = Path(td) / "extra_spp.toml"
            bad_spp.write_text(
                '[[case]]\nid = "low_spp"\nscene = "VeachMIS/VeachMIS.toml"\n'
                'reference_case = "veach_mis"\nspp = 1024\n',
                encoding="utf-8",
            )
            with self.assertRaises(bench_gate.PreconditionError):
                bench_gate.load_perf_catalog(extra_cases_path=bad_spp)

            bad_zero = Path(td) / "extra_zero.toml"
            bad_zero.write_text(
                '[[case]]\nid = "zero_p"\nscene = "Cbox/SobolCbox.toml"\nspp = 0\n',
                encoding="utf-8",
            )
            with self.assertRaises(bench_gate.PreconditionError):
                bench_gate.load_perf_catalog(extra_cases_path=bad_zero)

            bad_id = Path(td) / "extra_traversal.toml"
            bad_id.write_text(
                '[[case]]\nid = "../escape"\nscene = "Cbox/SobolCbox.toml"\nspp = 64\n',
                encoding="utf-8",
            )
            with self.assertRaises(bench_gate.PreconditionError):
                bench_gate.load_perf_catalog(extra_cases_path=bad_id)

            bad_scene = Path(td) / "extra_missing_scene.toml"
            bad_scene.write_text(
                '[[case]]\nid = "missing_sc"\nscene = "DoesNotExist/No.toml"\nspp = 64\n',
                encoding="utf-8",
            )
            with self.assertRaises(bench_gate.PreconditionError):
                bench_gate.load_perf_catalog(extra_cases_path=bad_scene)

            bad_tspp = Path(td) / "extra_bad_timing_spp.toml"
            bad_tspp.write_text(
                '[[case]]\nid = "bad_tspp"\nscene = "Cbox/SobolCbox.toml"\nspp = 64\ntiming_spp = 128\n',
                encoding="utf-8",
            )
            with self.assertRaises(bench_gate.PreconditionError):
                bench_gate.load_perf_catalog(extra_cases_path=bad_tspp)

            invalid_cases = {
                "modes_and_wf": '[[case]]\nid = "m1"\nscene = "Cbox/SobolCbox.toml"\nspp = 64\nmodes = ["mk"]\nwavefront = true\n',
                "empty_modes": '[[case]]\nid = "m5"\nscene = "Cbox/SobolCbox.toml"\nspp = 64\nmodes = []\n',
                "bad_mode": '[[case]]\nid = "m6"\nscene = "Cbox/SobolCbox.toml"\nspp = 64\nmodes = ["ser"]\n',
                "dup_modes": '[[case]]\nid = "m7"\nscene = "Cbox/SobolCbox.toml"\nspp = 64\nmodes = ["mk", "mk"]\n',
                "reserved_key": '[[case]]\nid = "m9"\nscene = "Cbox/SobolCbox.toml"\nspp = 64\nscheduling = "wf"\n',
                "wf_cap_on_mk": '[[case]]\nid = "m10"\nscene = "Cbox/SobolCbox.toml"\nspp = 64\nmodes = ["mk", "wf"]\nwavefront_capacity = 100\n',
                "bad_flat_wf": '[[case]]\nid = "m11"\nscene = "Cbox/SobolCbox.toml"\nspp = 64\nwavefront = "false"\n',
                "bad_rq_override": '[[case]]\nid = "m12"\nscene = "Cbox/SobolCbox.toml"\nspp = 64\nmodes = ["mk"]\nray_query = "yes"\n',
                "unhashable_id": '[[case]]\nid = ["bad"]\nscene = "Cbox/SobolCbox.toml"\nspp = 64\n',
                "at_in_id": '[[case]]\nid = "foo@wf"\nscene = "Cbox/SobolCbox.toml"\nspp = 64\n',
                "dup_scene_id": '[[case]]\nid = "sobol_cbox"\nscene = "Cbox/SobolCbox.toml"\nspp = 64\n',
            }
            for name, body in invalid_cases.items():
                p = Path(td) / f"{name}.toml"
                p.write_text(body, encoding="utf-8")
                with self.subTest(case=name), self.assertRaises(bench_gate.PreconditionError):
                    bench_gate.load_perf_catalog(extra_cases_path=p)

            flat_ok = Path(td) / "flat_ok.toml"
            flat_ok.write_text(
                '[[case]]\nid = "legacy_flat"\nscene = "Cbox/SobolCbox.toml"\nspp = 64\n'
                'wavefront = true\nray_query = false\n',
                encoding="utf-8",
            )
            _, flat_cases, _ = bench_gate.load_perf_catalog(
                extra_cases_path=flat_ok, case_ids=["legacy_flat"]
            )
            self.assertEqual(len(flat_cases), 1)
            self.assertEqual(flat_cases[0]["id"], "legacy_flat")
            self.assertEqual(flat_cases[0]["scene_id"], "legacy_flat")
            self.assertEqual(flat_cases[0]["scheduling"], "wf")
            self.assertFalse(flat_cases[0]["ray_query"])

            cmd = bench_runtime.build_flux_command(
                Path("/opt/flux"),
                {"scene": "Cbox/SobolCbox.toml", "ray_query": True, "wavefront": True, "wavefront_capacity": 128},
                backend="optix",
                spp=16,
                output_exr=Path("/tmp/out.exr"),
                log_level="info",
            )
            self.assertIn("--ray-query", cmd)
            self.assertIn("--wavefront", cmd)
            self.assertIn("--wavefront-capacity", cmd)

            self.assertEqual(
                bench._optix_execution_fields({"wavefront": True, "ray_query": True}, "embree"),
                {"scheduling": None, "ray_query": None},
            )
            with self.assertRaises(bench_gate.PreconditionError):
                bench.cmd_pin(bench.build_parser().parse_args(["pin", "--build-dir", td, "--name", "bad@name"]))
            with self.assertRaises(bench_gate.PreconditionError):
                bench.cmd_snapshot(
                    bench.build_parser().parse_args(["snapshot", "--build-dir", td, "--suite", "perf", "--backend", "embree"])
                )
            with self.assertRaises(bench_gate.PreconditionError):
                bench.cmd_snapshot(
                    bench.build_parser().parse_args(["snapshot", "--build-dir", td, "--suite", "correctness", "--mode", "wf"])
                )

    def test_abba_drift_cancellation_median_mpaths_and_zero_paths(self) -> None:
        blocks = []
        base = 500.0
        slope = 12.5
        step = 0
        for idx in range(1, 5):
            vals = {}
            for slot in ("a1", "b1", "b2", "a2"):
                vals[f"{slot}_ms"] = base + slope * step
                vals[f"{slot}_paths"] = 1_000_000
                step += 1
            blocks.append({"block": idx, **vals})
        stats = bench_gate.compute_abba_stats(blocks)
        self.assertAlmostEqual(stats["delta_pct"], 0.0, places=9)
        self.assertAlmostEqual(stats["spread_pct"], 0.0, places=9)
        self.assertEqual(stats["path_delta_pct"], 0.0)

        skewed = [
            {"block": 1, "a1_ms": 100.0, "b1_ms": 101.0, "b2_ms": 101.0, "a2_ms": 100.0,
             "a1_paths": 100_000, "b1_paths": 105_000, "b2_paths": 105_000, "a2_paths": 100_000},
            {"block": 2, "a1_ms": 100.0, "b1_ms": 102.0, "b2_ms": 102.0, "a2_ms": 100.0,
             "a1_paths": 100_000, "b1_paths": 105_000, "b2_paths": 105_000, "a2_paths": 100_000},
            {"block": 3, "a1_ms": 100.0, "b1_ms": 150.0, "b2_ms": 150.0, "a2_ms": 100.0,
             "a1_paths": 100_000, "b1_paths": 105_000, "b2_paths": 105_000, "a2_paths": 100_000},
        ]
        s_skew = bench_gate.compute_abba_stats(skewed)
        self.assertAlmostEqual(s_skew["delta_pct"], 2.0, places=6)
        self.assertAlmostEqual(s_skew["ci_low_pct"], 1.0, places=6)
        self.assertAlmostEqual(s_skew["ci_high_pct"], 50.0, places=6)
        self.assertAlmostEqual(s_skew["path_delta_pct"], 5.0, places=6)
        self.assertAlmostEqual(s_skew["anchor_mpaths_per_second"], 1.0, places=6)

        zero_p = [
            {"block": 1, "a1_ms": 100.0, "b1_ms": 100.0, "b2_ms": 100.0, "a2_ms": 100.0},
            {"block": 2, "a1_ms": 100.0, "b1_ms": 100.0, "b2_ms": 100.0, "a2_ms": 100.0},
        ]
        self.assertIsNone(bench_gate.compute_abba_stats(zero_p)["path_delta_pct"])

        slot_med = bench_gate.extract_slot_timing(
            {
                "render_stats_trials": [
                    {"elapsed_ms": 100.0, "camera_paths": 1000},
                    {"elapsed_ms": 140.0, "camera_paths": 1000},
                    {"elapsed_ms": 102.0, "camera_paths": 1000},
                ]
            },
            expected_trials=3,
        )
        self.assertEqual(slot_med, (102.0, 1000))
        self.assertIsNone(
            bench_gate.extract_slot_timing({"render_stats_trials": [{"elapsed_ms": 10.0, "camera_paths": 1}]}, 3)
        )

        with self.assertRaises(ValueError):
            bench_gate.compute_abba_stats(blocks[:1])
        bad_block = dict(blocks[0], b1_ms=0.0)
        with self.assertRaises(ValueError):
            bench_gate.compute_abba_stats([bad_block, blocks[1]])

    def test_compiler_costs_above_the_anchor_warn(self) -> None:
        def compiler(registers: int, shader_stack: int) -> dict:
            return {
                "raygen_properties": {"register_count": registers},
                "max_shader_direct_stack_bytes": shader_stack,
            }

        self.assertEqual(bench_gate.find_compiler_regressions(compiler(150, 8), compiler(148, 8)), [])
        self.assertEqual(bench_gate.find_compiler_regressions(compiler(150, 8), None), [])
        worse = bench_gate.find_compiler_regressions(compiler(150, 8), compiler(152, 16))
        self.assertEqual(
            worse, ["register_count 150 -> 152", "max_shader_direct_stack_bytes 8 -> 16"]
        )
        verdict, _, reasons, _ = bench_gate.evaluate_case_verdict(policy={}, compiler_regressions=worse)
        self.assertEqual((verdict, reasons), ("WARN", ["compiler_regression"]))

    def test_case_verdict_all_precedence_and_gating_branches(self) -> None:
        policy = {
            "warn_pct": 2.0,
            "fail_pct": 3.0,
            "max_spread_pct": 4.5,
            "adaptive_path_warn_pct": 2.0,
        }
        four = [{}] * 4
        clean_tel = {"active_event_mask": "0x0000000000000027"}

        v, imp, reasons, _ = bench_gate.evaluate_case_verdict(
            policy=policy,
            timing={"delta_pct": 6.0, "spread_pct": 5.0, "ci_low_pct": 3.5, "ci_high_pct": 8.5, "blocks": four},
            telemetry=clean_tel,
            telemetry_expected=True,
        )
        self.assertEqual(v, "FAIL")
        self.assertFalse(imp)
        self.assertIn("timing_regression_unconditional", reasons)

        v_reg, _, r_reg, _ = bench_gate.evaluate_case_verdict(
            policy=policy,
            timing={"delta_pct": 3.2, "spread_pct": 1.0, "ci_low_pct": 2.6, "ci_high_pct": 3.6, "blocks": four},
            telemetry=clean_tel,
            telemetry_expected=True,
        )
        self.assertEqual(v_reg, "FAIL")
        self.assertIn("timing_regression", r_reg)

        v_sp, _, r_sp, _ = bench_gate.evaluate_case_verdict(
            policy=policy,
            timing={"delta_pct": 1.0, "spread_pct": 5.0, "ci_low_pct": -1.0, "ci_high_pct": 4.0, "blocks": four},
            telemetry=clean_tel,
            telemetry_expected=True,
        )
        self.assertEqual(v_sp, "NOISY")
        self.assertIn("timing_spread_noisy", r_sp)

        v_hw, _, r_hw, _ = bench_gate.evaluate_case_verdict(
            policy=policy,
            timing={"delta_pct": 0.5, "spread_pct": 0.5, "ci_low_pct": 0.1, "ci_high_pct": 0.6, "blocks": four},
            telemetry={"active_event_mask": "0x0000000000000044"},
            telemetry_expected=True,
        )
        self.assertEqual(v_hw, "NOISY")
        self.assertIn("gpu_throttled", r_hw)

        v_warn, _, r_warn, _ = bench_gate.evaluate_case_verdict(
            policy=policy,
            timing={"delta_pct": 2.4, "spread_pct": 0.8, "ci_low_pct": 2.0, "ci_high_pct": 2.8, "blocks": four},
            telemetry=clean_tel,
            telemetry_expected=True,
        )
        self.assertEqual(v_warn, "WARN")
        self.assertIn("timing_warn", r_warn)

        v_lowb, _, r_lowb, _ = bench_gate.evaluate_case_verdict(
            policy=policy,
            timing={"delta_pct": 0.1, "spread_pct": 0.2, "ci_low_pct": 0.0, "ci_high_pct": 0.2, "blocks": [{}] * 2},
            telemetry=None,
            telemetry_expected=True,
        )
        self.assertEqual(v_lowb, "WARN")
        self.assertIn("low_block_count", r_lowb)
        self.assertIn("telemetry_unavailable", r_lowb)

        v_img, _, r_img, _ = bench_gate.evaluate_case_verdict(
            policy=policy,
            reference_metrics={"mae": 0.02, "rmse": 0.01, "nan_count": 0, "inf_count": 0, "neg_count": 3},
            reference_thresholds={"mae": 0.01, "rmse": 0.02},
        )
        self.assertEqual(v_img, "FAIL")
        self.assertIn("image_threshold_exceeded", r_img)
        self.assertIn("negative_pixels", r_img)

        v_nan, _, r_nan, _ = bench_gate.evaluate_case_verdict(
            policy=policy,
            candidate_metrics={"nan_count": 1, "inf_count": 0, "neg_count": 0},
        )
        self.assertEqual(v_nan, "FAIL")
        self.assertIn("non_finite_pixels", r_nan)

        v_ok, imp_ok, _, _ = bench_gate.evaluate_case_verdict(
            policy=policy,
            timing={"delta_pct": -3.2, "spread_pct": 0.6, "ci_low_pct": -3.5, "ci_high_pct": -2.9, "blocks": four, "path_delta_pct": 0.2},
            telemetry=clean_tel,
            telemetry_expected=True,
            check_paths=True,
        )
        self.assertEqual(v_ok, "PASS")
        self.assertTrue(imp_ok)

        v_ci, imp_ci, _, _ = bench_gate.evaluate_case_verdict(
            policy=policy,
            timing={"delta_pct": -2.5, "spread_pct": 3.0, "ci_low_pct": -2.9, "ci_high_pct": 0.1, "blocks": four},
            telemetry=clean_tel,
            telemetry_expected=True,
        )
        self.assertEqual(v_ci, "PASS")
        self.assertFalse(imp_ci)

        v_adapt, imp_adapt, r_adapt, _ = bench_gate.evaluate_case_verdict(
            policy=policy,
            timing={"delta_pct": -4.0, "spread_pct": 0.5, "ci_low_pct": -4.2, "ci_high_pct": -3.7, "blocks": four, "path_delta_pct": -3.5},
            telemetry=clean_tel,
            telemetry_expected=True,
            check_paths=True,
        )
        self.assertEqual(v_adapt, "WARN")
        self.assertFalse(imp_adapt)
        self.assertIn("adaptive_path_delta", r_adapt)

    def test_nvidia_smi_sampling_gpu_lock_and_missing_exr_failure(self) -> None:
        agg = bench_gate.parse_nvidia_smi_samples([
            "1830, 74, 0x0000000000000024",
            "1860, 84, 0x0000000000000064",
        ])
        self.assertIsNotNone(agg)
        self.assertEqual(agg["samples"], 2)
        self.assertEqual(agg["temp_max_c"], 84)
        self.assertEqual(agg["abnormal_throttle_mask"], "0x0000000000000040")
        self.assertAlmostEqual(agg["sw_thermal_duty_pct"], 100.0)

        entry = INTEGRATION_DIR / "bench.py"
        with mock.patch.object(bench_runtime.sys, "platform", "linux"):
            with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}, clear=False):
                os.environ.pop("KRR_GPU_LOCK_HELD", None)
                with mock.patch("os.execvp", side_effect=SystemExit(0)) as execvp:
                    with self.assertRaises(SystemExit):
                        bench_runtime.ensure_gpu_lock("optix", entry)
                execvp.assert_called_once()
                _, argv = execvp.call_args.args
                self.assertEqual(argv[0], "bash")
                self.assertEqual(argv[1], str(bench_runtime.WITH_GPU))
                self.assertEqual(argv[3], str(entry.resolve()))
            with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0", "KRR_GPU_LOCK_HELD": "1"}):
                with self.assertRaises(bench_gate.PreconditionError):
                    bench_runtime.ensure_gpu_lock("optix", entry)

        with tempfile.TemporaryDirectory() as td:
            ws_store = Path(td) / "ws_store"
            with self.assertRaises(RuntimeError):
                with bench_runtime.staged_run_workspace(ws_store, "r-fail") as ws:
                    ws.cand_stage_dir.mkdir(parents=True)
                    ws.cache_root.mkdir(parents=True)
                    raise RuntimeError("boom")
            self.assertFalse(ws.cand_stage_dir.exists())
            self.assertFalse(ws.cache_root.exists())
            self.assertFalse(ws.run_stage.exists())

        with tempfile.TemporaryDirectory() as td:
            store = Path(td) / "store"
            stage = store / "tmp" / "case"
            stage.mkdir(parents=True)

            # Missing candidate EXR must produce missing_output_image failure and retain thresholds.
            sec_miss, pix_miss, fails_miss, _ = bench.evaluate_case_images(
                case_id="sobol_cbox_perf",
                case_stage_dir=stage,
                final_case_dir=store / "runs" / "r1" / "sobol_cbox_perf",
                cand_exr=stage / "candidate.exr",
                anchor_exr=None,
                ref_case={"id": "sobol_cbox", "mae": 0.01, "rmse": 0.015},
                store=store,
                relmse_epsilon=1e-4,
                require_cand_exr=True,
            )
            self.assertIn("missing_output_image", fails_miss)
            self.assertEqual(sec_miss["reference_thresholds"], {"mae": 0.01, "rmse": 0.015})
            self.assertIsNone(pix_miss)

            cand_exr = stage / "candidate.exr"
            anch_exr = stage / "anchor.exr"
            img_c = np.full((8, 8, 3), 0.5, dtype=np.float64)
            img_c[0, 0, 0] = np.nan
            img_c[0, 1, 0] = -0.25
            img_a = np.full((8, 8, 3), 0.5, dtype=np.float64)
            compare.write_image(cand_exr, img_c)
            compare.write_image(anch_exr, img_a)

            section, pixel_metrics, fails, _ = bench.evaluate_case_images(
                case_id="mega_stress_perf",
                case_stage_dir=stage,
                final_case_dir=store / "runs" / "r1" / "mega_stress_perf",
                cand_exr=cand_exr,
                anchor_exr=anch_exr,
                ref_case=None,
                store=store,
                relmse_epsilon=1e-4,
                expected_resolution=(8, 8),
                require_cand_exr=True,
                require_anchor_exr=True,
            )
            self.assertEqual(fails, [])
            _, _, res_fails, _ = bench.evaluate_case_images(
                case_id="mega_stress_perf",
                case_stage_dir=stage,
                final_case_dir=store / "runs" / "r1" / "mega_stress_perf",
                cand_exr=cand_exr,
                anchor_exr=anch_exr,
                ref_case=None,
                store=store,
                relmse_epsilon=1e-4,
                expected_resolution=(16, 16),
                require_cand_exr=True,
                require_anchor_exr=True,
            )
            self.assertIn("metric_error", res_fails)
            self.assertEqual(
                set(section["files"].keys()),
                {"render_png", "anchor_png", "ab_diff_abs_png", "ab_diff_bias_png"},
            )
            self.assertIsNone(section["reference_metrics"])
            self.assertEqual(pixel_metrics["nan_count"], 1)
            self.assertEqual(pixel_metrics["neg_count"], 1)
            json.dumps(section, allow_nan=False)


class ReportTests(unittest.TestCase):
    def _sample_run(self, run_id: str, created_at: str, case_id: str = "sobol_cbox_perf") -> dict:
        return {
            "schema_version": 1,
            "run_id": run_id,
            "mode": "abba",
            "runner": "flux_cli",
            "created_at": created_at,
            "tag": "qa",
            "git": {"sha": "0123456789abcdef", "short_sha": "012345678", "branch": "main", "dirty": False},
            "binary": {"path": "build/flux", "realpath": "build/flux", "sha256": "aa", "build_type": "Release", "staged": True},
            "anchor": {"name": "base", "sha": "fedcba9876543210", "short_sha": "fedcba987", "binary_sha256": "bb", "build_type": "Release", "pinned_at": created_at},
            "environment": {"gpu_name": "RTX 3090", "nvidia_driver_version": "615.78.08", "cuda_version": "13.4", "hostname": "h", "os": "Linux", "build_type": "Release"},
            "policy": {"abba_blocks": 4, "warn_pct": 2.0, "fail_pct": 3.0, "max_spread_pct": 4.5, "adaptive_path_warn_pct": 2.0, "relmse_epsilon": 1e-4, "warmup_seconds": 1.0},
            "diagnostic_scales": dict(compare.DIAGNOSTIC_SCALES),
            "overall_verdict": "PASS",
            "cases": [{
                "id": case_id,
                "scene": "Cbox/SobolCbox.toml",
                "backend": "optix",
                "spp": 256,
                "reference_case": "sobol_cbox",
                "adaptive": None,
                "verdict": "PASS",
                "improved": False,
                "reasons": [],
                "warnings": [],
                "timing": {"anchor_median_ms": 100.0, "candidate_median_ms": 100.4, "delta_pct": 0.4, "spread_pct": 1.1, "ci_low_pct": -0.1, "ci_high_pct": 1.0, "blocks": []},
                "telemetry": None,
                "compiler": None,
                "image": {"reference_metrics": None, "reference_thresholds": None, "anchor_metrics": None, "files": {}, "exrs": {"candidate": None, "anchor": None, "reference": None}},
                "logs": {},
            }],
        }

    def test_load_runs_sorting_corrupt_skipping_and_relative_quoted_bases(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = Path(td) / "store #1"
            runs_dir = store / "runs"
            runs_dir.mkdir(parents=True)

            r_old = self._sample_run("20261217T100000Z-old-abba-0001", "2026-12-17T10:00:00Z")
            tricky_id = "case_</script><!--&/* __CSS__ *//* __JS__ */__DATA__"
            r_new = self._sample_run(
                "20261218T100000Z-new-abba-0002", "2026-12-18T10:00:00Z", tricky_id
            )
            for r in (r_old, r_new):
                d = runs_dir / r["run_id"]
                d.mkdir()
                (d / "run.json").write_text(json.dumps(r), encoding="utf-8")

            (runs_dir / ".hidden").mkdir()
            (runs_dir / "stray.txt").write_text("x", encoding="utf-8")
            (runs_dir / "bad-missing").mkdir()
            (runs_dir / "bad-utf8").mkdir()
            (runs_dir / "bad-utf8" / "run.json").write_bytes(b"\xff\xfe")
            (runs_dir / "bad-trunc").mkdir()
            (runs_dir / "bad-trunc" / "run.json").write_text('{"schema_version": 1', encoding="utf-8")
            (runs_dir / "bad-nan").mkdir()
            (runs_dir / "bad-nan" / "run.json").write_text('{"schema_version": 1, "x": NaN}', encoding="utf-8")
            (runs_dir / "bad-ver").mkdir()
            (runs_dir / "bad-ver" / "run.json").write_text('{"schema_version": 2}', encoding="utf-8")
            (runs_dir / "bad-id").mkdir()
            (runs_dir / "bad-id" / "run.json").write_text(
                json.dumps(self._sample_run("wrong-id", "2026-12-18T00:00:00Z")), encoding="utf-8"
            )

            runs, warnings = report.load_runs(store)
            self.assertEqual([r["run_id"] for r in runs], [r_new["run_id"], r_old["run_id"]])
            self.assertEqual(len(warnings), 6)

            out1 = report.write_report(store)
            bytes1 = out1.read_bytes()
            out1.unlink()
            out2 = report.write_report(store)
            self.assertEqual(bytes1, out2.read_bytes())

            alt_out = Path(td) / "elsewhere" / "dash.html"
            report.write_report(store, alt_out)
            html = alt_out.read_text(encoding="utf-8")

            data_match = re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.S)
            self.assertIsNotNone(data_match)
            self.assertNotIn("</script>", data_match.group(1))
            self.assertNotIn("<!--", data_match.group(1))
            parsed_payload = json.loads(data_match.group(1))
            self.assertEqual(parsed_payload["runs"][0]["cases"][0]["id"], tricky_id)
            self.assertEqual(
                parsed_payload["bases"][r_new["run_id"]],
                f"../store%20%231/runs/{r_new['run_id']}",
            )
            outside_data = html[: data_match.start(1)] + html[data_match.end(1) :]
            for marker in ("/* __CSS__ */", "/* __JS__ */", "__DATA__"):
                self.assertNotIn(marker, outside_data)

            for banned in (
                "fetch(", "<canvas", "getImageData", "box-shadow", "backdrop-filter",
                "linear-gradient", "radial-gradient",
            ):
                self.assertNotIn(banned, html)
            self.assertIn("Throughput (Mpaths/s)", outside_data)
            urls = re.findall(r"https?://[^\s'\"<>]+", html)
            self.assertEqual([u for u in urls if u != "http://www.w3.org/2000/svg"], [])

    def test_rerun_command_parses_with_bench_cli(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = Path(td) / "store with spaces"
            r_build = self._sample_run("20261218T100000Z-a-abba-0001", "2026-12-18T10:00:00Z")
            r_build["binary"]["path"] = "/tmp/my build/flux"
            r_build["binary"]["staged"] = True
            r_build["tag"] = "surface"
            argv = report.build_rerun_command(r_build, ["sobol_cbox@wf", "mtlx_cbox@mk"], store)
            self.assertGreaterEqual(len(argv), 3)
            parsed = bench.build_parser().parse_args(argv[2:])
            self.assertEqual(parsed.command, "abba")
            self.assertEqual(parsed.candidate_build, Path("/tmp/my build/flux"))
            self.assertIsNone(parsed.candidate_bin)
            self.assertEqual(parsed.anchor, "base")
            self.assertEqual(parsed.case, ["sobol_cbox@wf", "mtlx_cbox@mk"])
            self.assertEqual(parsed.tag, "surface-rerun")
            self.assertEqual(parsed.store, store)

            r_bin = self._sample_run("20261218T100000Z-b-abba-0002", "2026-12-18T10:00:00Z")
            r_bin["binary"]["path"] = "/opt/flux/bin/flux"
            r_bin["binary"]["staged"] = False
            r_bin["tag"] = "surface-rerun"
            argv2 = report.build_rerun_command(r_bin, ["veach_mis_perf"], store)
            parsed2 = bench.build_parser().parse_args(argv2[2:])
            self.assertEqual(parsed2.candidate_bin, Path("/opt/flux/bin/flux"))
            self.assertIsNone(parsed2.candidate_build)
            self.assertEqual(parsed2.tag, "surface-rerun")
            self.assertEqual(report.build_rerun_command(r_bin, [], store), [])

            r_no_path = self._sample_run("20261218T100000Z-c-abba-0003", "2026-12-18T10:00:00Z")
            r_no_path["binary"] = {"path": "", "realpath": "/tmp/staged/bin/flux", "staged": True}
            self.assertEqual(report.build_rerun_command(r_no_path, ["veach_mis_perf"], store), [])

    def test_summary_table_throughput_columns_and_sign_convention(self) -> None:
        faster_blocks = [
            {"block": 1, "a1_ms": 100.0, "b1_ms": 80.0, "b2_ms": 80.0, "a2_ms": 100.0,
             "ratio": 0.8, "a1_paths": 10_000_000, "b1_paths": 10_000_000,
             "b2_paths": 10_000_000, "a2_paths": 10_000_000},
            {"block": 2, "a1_ms": 100.0, "b1_ms": 80.0, "b2_ms": 80.0, "a2_ms": 100.0,
             "ratio": 0.8, "a1_paths": 10_000_000, "b1_paths": 10_000_000,
             "b2_paths": 10_000_000, "a2_paths": 10_000_000},
            {"block": 3, "a1_ms": 100.0, "b1_ms": 200.0, "b2_ms": 200.0, "a2_ms": 100.0,
             "ratio": 2.0, "a1_paths": 10_000_000, "b1_paths": 10_000_000,
             "b2_paths": 10_000_000, "a2_paths": 10_000_000},
        ]
        slower_blocks = [
            {"block": 1, "a1_ms": 100.0, "b1_ms": 125.0, "b2_ms": 125.0, "a2_ms": 100.0,
             "ratio": 1.25, "a1_paths": 10_000_000, "b1_paths": 10_000_000,
             "b2_paths": 10_000_000, "a2_paths": 10_000_000},
            {"block": 2, "a1_ms": 100.0, "b1_ms": 125.0, "b2_ms": 125.0, "a2_ms": 100.0,
             "ratio": 1.25, "a1_paths": 10_000_000, "b1_paths": 10_000_000,
             "b2_paths": 10_000_000, "a2_paths": 10_000_000},
        ]
        abba_run = {
            "run_id": "20261219T120000Z-abc-abba-0001",
            "mode": "abba",
            "overall_verdict": "PASS",
            "cases": [
                {
                    "id": "sobol_transmission_adaptive@wf",
                    "verdict": "PASS",
                    "improved": True,
                    "reasons": [],
                    "timing": {
                        "anchor_median_ms": 100.0,
                        "candidate_median_ms": 80.0,
                        "anchor_mpaths_per_second": 100.0,
                        "candidate_mpaths_per_second": 125.0,
                        "delta_pct": -20.0,
                        "spread_pct": 1.0,
                        "blocks": faster_blocks,
                    },
                    "compiler": {"candidate": {"raygen_properties": {"register_count": 128}}},
                },
                {
                    "id": "sobol_transmission_adaptive@mk",
                    "verdict": "PASS",
                    "improved": False,
                    "reasons": [],
                    "timing": {
                        "anchor_median_ms": 100.0,
                        "candidate_median_ms": 125.0,
                        "anchor_mpaths_per_second": 100.0,
                        "candidate_mpaths_per_second": 80.0,
                        "delta_pct": 25.0,
                        "spread_pct": 0.5,
                        "blocks": slower_blocks,
                    },
                    "compiler": {"candidate": {"raygen_properties": {"register_count": 140}}},
                },
            ],
        }
        table = bench.format_summary_table(abba_run)
        lines = table.splitlines()
        self.assertIn("MPATHS/S", lines[1])
        self.assertIn("CAND ms", lines[1])
        self.assertIn("DELTA", lines[1])
        # Header columns align cleanly even for 30-character expanded case IDs.
        self.assertEqual(lines[1].index("VERDICT"), lines[3].index("PASS"))
        self.assertEqual(lines[1].index("VERDICT"), lines[4].index("IMPROVED"))
        # Slower case (-20.00% throughput) sorts before faster case (+25.00% throughput).
        self.assertTrue(lines[3].startswith("sobol_transmission_adaptive@mk"))
        self.assertIn("-20.00%", lines[3])
        self.assertIn("80.0", lines[3])
        self.assertIn("125.0", lines[3])
        self.assertTrue(lines[4].startswith("sobol_transmission_adaptive@wf"))
        self.assertIn("IMPROVED", lines[4])
        self.assertIn("+25.00%", lines[4])
        self.assertIn("125.0", lines[4])

        snap_run = {
            "run_id": "20261219T120000Z-abc-snapshot-0002",
            "mode": "snapshot",
            "overall_verdict": "PASS",
            "cases": [
                {
                    "id": "snap_case",
                    "verdict": "PASS",
                    "reasons": [],
                    "timing": {"candidate_median_ms": 50.0, "candidate_mpaths_per_second": 335.4},
                    "image": {"reference_metrics": {"mae": 0.001, "rmse": 0.002}},
                }
            ],
        }
        snap_table = bench.format_summary_table(snap_run)
        snap_lines = snap_table.splitlines()
        self.assertIn("MPATHS/S", snap_lines[1])
        self.assertIn("335.4", snap_lines[3])
        self.assertIn("50.0", snap_lines[3])


if __name__ == "__main__":
    unittest.main()
