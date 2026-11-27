"""六个缺陷修复的行为测试。"""

import copy
import math

import pytest

import graphics.dof_bokeh_coc as mod


# --- 修复 1：按深度分层排序 -------------------------------------------------

def test_same_coc_tier_foreground_sorts_after_background():
    # 近景树叶与远景光斑被压到同一 CoC 档，前景必须排在背景之后（后合成）
    frags = [
        {"id": "leaf", "depth": 4.0, "coc": 12.0},    # 前景，heavy
        {"id": "bokeh_ball", "depth": 20.0, "coc": 12.0},  # 背景，heavy
        {"id": "subject", "depth": 10.0, "coc": 0.0},
    ]
    ordered = mod.sort_by_depth_layer(frags, focus_depth=10.0, max_coc=16.0)
    ids = [f["id"] for f in ordered]
    assert ids.index("bokeh_ball") < ids.index("leaf")
    assert ids[-1] == "leaf"
    # 输入不被修改
    assert "side" not in frags[0]


def test_back_to_front_order_within_each_side():
    frags = [
        {"id": "bg_near", "depth": 18.0},
        {"id": "bg_far", "depth": 30.0},
        {"id": "fg_near", "depth": 2.0},
        {"id": "fg_far", "depth": 6.0},
    ]
    ordered = mod.sort_by_depth_layer(frags, focus_depth=10.0, max_coc=16.0)
    ids = [f["id"] for f in ordered]
    assert ids.index("bg_far") < ids.index("bg_near")
    assert ids.index("fg_far") < ids.index("fg_near")
    assert ids == ["bg_far", "bg_near", "fg_far", "fg_near"]


def test_side_and_tier_annotations():
    frags = [
        {"id": "fg", "depth": 2.0, "coc": -16.0},
        {"id": "focus", "depth": 10.0, "coc": 0.0},
        {"id": "bg", "depth": 25.0, "coc": 8.0},
    ]
    ordered = mod.sort_by_depth_layer(frags, focus_depth=10.0, max_coc=16.0)
    by_id = {f["id"]: f for f in ordered}
    assert by_id["fg"]["side"] == "foreground"
    assert by_id["fg"]["coc_tier"] == mod.TIER_HEAVY
    assert by_id["focus"]["side"] == "infocus"
    assert by_id["focus"]["coc_tier"] == mod.TIER_SHARP
    assert by_id["bg"]["side"] == "background"
    assert by_id["bg"]["coc_tier"] == mod.TIER_MEDIUM  # 8/16=0.5 落中档


# --- 修复 2：CoC 平滑过渡 ---------------------------------------------------

def test_coc_zero_at_focus_and_signed():
    assert mod.coc_smooth_transition(10.0, 10.0, 2.0, 16.0) == 0.0
    assert mod.coc_smooth_transition(8.0, 10.0, 2.0, 16.0) < 0.0
    assert mod.coc_smooth_transition(12.0, 10.0, 2.0, 16.0) > 0.0


def test_coc_smooth_no_hard_edge_in_transition_band():
    focus, spread, max_coc = 10.0, 2.0, 16.0
    values = [abs(mod.coc_smooth_transition(focus + 0.01 * i,
                                            focus, spread, max_coc))
              for i in range(1, 201)]
    # 紧邻焦点是中间值而非直接跳变（线性硬边会在第一个采样就接近满幅）
    assert 0.0 < values[0] < 0.01 * max_coc
    # 过渡带内单调递增，且到达带外才饱和
    assert all(a <= b + 1e-12 for a, b in zip(values, values[1:]))
    far = abs(mod.coc_smooth_transition(focus + 10 * spread,
                                        focus, spread, max_coc))
    assert far == pytest.approx(max_coc)


def test_coc_supports_lists_and_fragments():
    out = mod.coc_smooth_transition([9.0, 10.0, 11.0], 10.0, 2.0, 16.0)
    assert len(out) == 3 and out[1] == 0.0 and out[0] < 0.0 and out[2] > 0.0
    frag = mod.coc_smooth_transition({"depth": 10.0}, 10.0, 2.0, 16.0)
    assert frag["coc"] == 0.0


# --- 修复 3：按光圈形状采样 -------------------------------------------------

def test_aperture_samples_deterministic_and_inside_disk():
    a = mod.sample_by_aperture({"blades": 0}, 32)
    b = mod.sample_by_aperture({"blades": 0}, 32)
    assert a == b
    assert all(math.hypot(x, y) <= 1.0 + 1e-9 for x, y in a)


def test_aperture_shape_changes_distribution():
    circle = mod.sample_by_aperture({"blades": 0}, 32)
    heptagon = mod.sample_by_aperture({"blades": 7, "roundness": 0.0}, 32)
    assert circle != heptagon
    # 多边形点到中心的最大半径受 1/cos(pi/n) 约束
    bound = 1.0 / math.cos(math.pi / 7.0)
    assert all(math.hypot(x, y) <= bound + 1e-9 for x, y in heptagon)


def test_aperture_area_uniform_no_center_hole():
    # 固定螺旋会在中心留孔；面积均匀采样在小半径环带内必须有落点
    pts = mod.sample_by_aperture({"blades": 0}, 64)
    assert any(math.hypot(x, y) < 0.25 for x, y in pts)
    radii = sorted(math.hypot(x, y) for x, y in pts)
    # 半径随 sqrt 序号近似线性，无空环带（相邻半径差不会异常大）
    gaps = [b - a for a, b in zip(radii, radii[1:])]
    assert max(gaps) < 0.35


def test_aperture_integer_arg_means_count():
    pts = mod.sample_by_aperture(8)
    assert len(pts) == 8


# --- 修复 4：透明物体单独深度 -----------------------------------------------

def test_transparent_depth_recorded_separately():
    glass = mod.transparent_depth(
        {"id": "glass", "depth": 6.0, "color": (0, 0, 0), "alpha": 0.3})
    assert glass["transparent"] is True
    assert glass["transparent_depth"] == 6.0
    assert glass["depth"] == 6.0


def test_transparent_scalar_and_batch():
    rec = mod.transparent_depth(6.0)
    assert rec["transparent_depth"] == 6.0 and rec["transparent"] is True
    batch = mod.transparent_depth([{"depth": 4.0}, {"depth": 5.0}])
    assert [r["transparent_depth"] for r in batch] == [4.0, 5.0]


def test_transparent_fragment_sorted_at_own_depth(tmp_path):
    scene = mod.load({
        "camera": {
            "focus_depth": 10.0, "focus_spread": 2.0, "max_coc": 16.0,
            "reference_resolution": (1920, 1080),
            "resolution": (1920, 1080),
            "aperture": {"blades": 7, "rotation": 0.0, "roundness": 0.8},
        },
        "fragments": [
            {"id": "leaf", "depth": 3.0, "color": (0, 1, 0), "alpha": 1.0},
            {"id": "glass", "depth": 6.0, "color": (1, 1, 1),
             "alpha": 0.3, "transparent": True},
            {"id": "subject", "depth": 10.0, "color": (1, 0, 0),
             "alpha": 1.0},
        ],
    })
    result = mod.bokeh(scene)
    glass = next(l for l in result["layers"] if l["id"] == "glass")
    assert glass["transparent_depth"] == 6.0
    assert glass["side"] == "foreground"  # 按自身深度位于焦点之前
    ids = result["order"]
    assert ids.index("subject") < ids.index("glass") < ids.index("leaf")


# --- 修复 5：CoC 半径按比例 -------------------------------------------------

def test_radius_scales_linearly_with_resolution():
    assert mod.radius_by_ratio(10.0, (1920, 1080), (960, 540)) == \
        pytest.approx(5.0)
    assert mod.radius_by_ratio(10.0, (1920, 1080), (3840, 2160)) == \
        pytest.approx(20.0)


def test_radius_ratio_dict_and_batch():
    scaled = mod.radius_by_ratio({"coc": 16.0, "max_coc": 16.0},
                                 (1920, 1080), (1280, 720))
    assert scaled["coc"] == pytest.approx(16.0 * 720 / 1080)
    assert scaled["max_coc"] == pytest.approx(16.0 * 720 / 1080)
    assert mod.radius_by_ratio([8.0, 4.0], (1080, 1080), (1080, 540)) == \
        [pytest.approx(4.0), pytest.approx(2.0)]


def test_preview_and_export_same_intensity_after_scaling(tmp_path):
    scene = mod.load()
    scene["camera"]["resolution"] = (1920, 1080)
    preview = mod.bokeh(scene)
    record = mod.export(preview, target_resolution=(960, 540))
    # 归一化回同一分辨率后，两档强度应完全一致
    norm = record["layers"][0]["coc"] * 1080.0 / 540.0
    preview_coc = next(
        l for l in preview["layers"]
        if l["id"] == record["layers"][0]["id"])["coc"]
    assert norm == pytest.approx(preview_coc)


# --- 修复 6：导出前比对 -----------------------------------------------------

def test_export_compare_detects_pixel_coc_mismatch():
    preview = {"resolution": (1920, 1080), "max_coc": 16.0,
               "focus_depth": 10.0,
               "aperture": {"blades": 7, "rotation": 0.0,
                            "roundness": 0.8}}
    # 切到半分辨率却仍沿用像素 CoC（缺陷现场）
    export_settings = dict(preview, resolution=(960, 540))
    report = mod.compare_on_export(preview, export_settings)
    assert report["match"] is False
    assert any("max_coc" in d for d in report["diffs"])
    # 校正后的导出 CoC 随分辨率等比缩小
    assert report["export_reconciled"]["max_coc"] == pytest.approx(8.0)

    # 半分辨率下 CoC 只给到 4，归一化后为 8，相对预览满档 16 恰好差一档
    weak_export = dict(preview, resolution=(960, 540), max_coc=4.0)
    weak_report = mod.compare_on_export(preview, weak_export)
    assert weak_report["match"] is False
    assert weak_report["tier_delta"] == mod.TIER_MEDIUM - mod.TIER_HEAVY


def test_export_compare_passes_when_scaled_correctly():
    preview = {"resolution": (1920, 1080), "max_coc": 16.0,
               "focus_depth": 10.0, "aperture": {"blades": 0}}
    export_settings = dict(preview, resolution=(960, 540), max_coc=8.0)
    report = mod.compare_on_export(preview, export_settings)
    assert report["match"] is True
    assert report["diffs"] == []
    assert report["tier_delta"] == 0


# --- 管线集成 ---------------------------------------------------------------

def test_full_pipeline_validation_and_determinism():
    scene = mod.load()
    result = mod.bokeh(scene)
    assert mod.validate_dof(result)["ok"] is True
    assert mod.audit(scene)["clean"] is True
    det = mod.determinism(scene)
    assert det["deterministic"] is True
    stats = mod.metrics(result)
    assert stats["fragment_count"] == 4
    assert stats["transparent"] == 1


def test_fallback_disables_bokeh_and_salvages_fragments():
    bad_scene = {"fragments": [
        {"id": "ok", "depth": 5.0},
        {"id": "bad", "depth": -1.0},
    ]}
    safe = mod.fallback(bad_scene, reason="test")
    assert safe["fallback"] is True
    assert safe["camera"]["max_coc"] == 0.0
    assert safe["camera"]["aperture"]["blades"] == 0
    assert [f["id"] for f in safe["fragments"]] == ["ok"]
    assert any("bad" in r for r in safe["reasons"])
    # 兜底场景自身可跑且确定性
    assert mod.validate_dof(mod.bokeh(safe))["ok"] is True


def test_export_writes_ppm(tmp_path):
    scene = mod.load()
    for frag in scene["fragments"]:
        frag["x"], frag["y"] = 0.5, 0.5
    result = mod.bokeh(scene)
    out = tmp_path / "frame.ppm"
    record = mod.export(result, target_resolution=(64, 32), path=str(out))
    assert out.exists() and out.read_bytes()[:2] == b"P6"
    # 64x32 远小于参考分辨率，未重算的像素 CoC 必须被识别为不匹配，
    # 且校正值按高度等比给出
    assert record["report"]["match"] is False
    assert record["reconciled_settings"]["max_coc"] == \
        pytest.approx(16.0 * 32 / 1080)
