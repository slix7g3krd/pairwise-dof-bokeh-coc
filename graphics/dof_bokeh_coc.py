"""景深 / 散景 / CoC 管线。

修复点（对应六个已知缺陷）：

1. ``sort_by_depth_layer``  —— 按深度分层排序。三档 CoC 桶内再区分
   前景 / 焦内 / 背景，合成顺序为 背景(远→近) → 焦内 → 前景(远→近)，
   避免近景与远景落在同一 CoC 档时前景被背景光斑盖住。
2. ``coc_smooth_transition`` —— CoC 平滑过渡。焦点附近用 smootherstep
   缓动，焦点处 CoC 及其一阶导数均为 0，消除线性换算产生的清晰硬边。
3. ``sample_by_aperture`` —— 按光圈形状采样。黄金角低差异序列 +
   面积均匀径向分布，再按光圈叶片多边形（含圆角插值）塑形，
   替换与光圈形状失配的固定螺旋，高光不再缩成圆环。
4. ``transparent_depth`` —— 透明物体单独写深度。半透明表面保留
   ``transparent_depth``，散景按其自身深度分层，不再被当作背景穿透。
5. ``radius_by_ratio`` —— CoC 半径按分辨率线性比例重算，
   预览 / 切换分辨率 / 导出强度保持一致，不再差一档。
6. ``compare_on_export`` —— 导出前比对预览与导出参数，
   输出差异、档位差与按比例校正后的导出配置。

数据约定（纯 stdlib，无第三方依赖）：

- 片元 fragment: ``{"id", "depth"(>0, 越小越近), "color":(r,g,b),
  "alpha"(0..1), "transparent"? , "transparent_depth"? , "coc"?}``
- 相机 camera: ``{"focus_depth", "focus_spread", "max_coc"(参考分辨率下
  像素半径), "reference_resolution":(w,h), "resolution":(w,h),
  "aperture": {"blades"(>=3 或 0=圆光圈), "rotation", "roundness"(0..1)}}``
"""

from copy import deepcopy
import math

__all__ = [
    "sort_by_depth_layer",
    "coc_smooth_transition",
    "sample_by_aperture",
    "transparent_depth",
    "radius_by_ratio",
    "compare_on_export",
    "load",
    "focus",
    "bokeh",
    "export",
    "validate_dof",
    "metrics",
    "audit",
    "fallback",
    "determinism",
]

GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))

# CoC 三档：0 清晰 / 1 中等虚化 / 2 重度虚化
TIER_SHARP, TIER_MEDIUM, TIER_HEAVY = 0, 1, 2
_MEDIUM_RATIO, _HEAVY_RATIO = 1.0 / 3.0, 2.0 / 3.0

_DEFAULT_REFERENCE = (1920, 1080)


# ---------------------------------------------------------------------------
# 内部工具
# ---------------------------------------------------------------------------

def _smooth01(t):
    """smootherstep：端点处函数值与一、二阶导数均为 0，过渡无硬边。"""
    t = max(0.0, min(1.0, float(t)))
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def _coc_tier(coc, max_coc):
    """按 CoC 半径分三档。"""
    a = abs(float(coc))
    if a <= float(max_coc) * _MEDIUM_RATIO:
        return TIER_SHARP
    if a <= float(max_coc) * _HEAVY_RATIO:
        return TIER_MEDIUM
    return TIER_HEAVY


def _resolution_height(resolution):
    if isinstance(resolution, (list, tuple)):
        return float(resolution[1])
    return float(resolution)


def _default_aperture():
    return {"blades": 7, "rotation": 0.0, "roundness": 0.8}


def _default_settings():
    return {
        "focus_depth": 10.0,
        "focus_spread": 2.0,
        "max_coc": 16.0,
        "reference_resolution": _DEFAULT_REFERENCE,
        "resolution": _DEFAULT_REFERENCE,
        "aperture": _default_aperture(),
        "sort_mode": "depth_layer",
    }


def _default_fragments():
    return [
        {"id": "fg_leaf", "depth": 3.0,
         "color": (0.15, 0.35, 0.10), "alpha": 1.0},
        {"id": "glass", "depth": 6.0,
         "color": (0.7, 0.85, 0.95), "alpha": 0.35, "transparent": True},
        {"id": "subject", "depth": 10.0,
         "color": (0.8, 0.7, 0.5), "alpha": 1.0},
        {"id": "bg_light", "depth": 18.0,
         "color": (1.0, 0.95, 0.8), "alpha": 1.0},
    ]


# ---------------------------------------------------------------------------
# 修复 1：按深度分层排序
# ---------------------------------------------------------------------------

def sort_by_depth_layer(fragments, focus_depth=None, max_coc=None):
    """按深度分层返回 back-to-front 合成顺序。

    同一 CoC 档内先按相机侧向分层：背景(side=0) → 焦内(1) → 前景(2)，
    每层内部按深度从远到近排列（近处最后合成，盖在远处之上）。
    排序稳定，深度相同以原始下标兜底，保证可复现。

    返回带 ``side`` / ``coc_tier`` 注解的浅拷贝列表，不修改输入。
    """
    if fragments is None or isinstance(fragments, (int, float)):
        return []
    if isinstance(fragments, dict):
        fragments = [fragments]
    items = list(fragments)
    if not items:
        return []

    if focus_depth is None:
        if all("coc" in f for f in items):
            focus_depth = min(items, key=lambda f: abs(float(f["coc"])))["depth"]
        else:
            focus_depth = min(float(f["depth"]) for f in items)
    focus_depth = float(focus_depth)

    if max_coc is None:
        cocs = [abs(float(f.get("coc", 0.0))) for f in items]
        max_coc = max(cocs) if cocs else 1.0
    max_coc = float(max_coc)
    if max_coc <= 0.0:
        max_coc = 1.0

    eps = 1e-9
    annotated = []
    for index, fragment in enumerate(items):
        g = dict(fragment)
        depth = float(g["depth"])
        coc = float(g.get("coc", 0.0))
        if depth < focus_depth - eps:
            side, side_name = 2, "foreground"
        elif depth > focus_depth + eps:
            side, side_name = 0, "background"
        else:
            side, side_name = 1, "infocus"
        g["side"] = side_name
        g["coc_tier"] = _coc_tier(coc, max_coc)
        g["_key"] = (side, -depth, index)
        annotated.append(g)

    annotated.sort(key=lambda g: g["_key"])
    for g in annotated:
        del g["_key"]
    return annotated


# ---------------------------------------------------------------------------
# 修复 2：CoC 平滑过渡
# ---------------------------------------------------------------------------

def coc_smooth_transition(depth, focus_depth=10.0, focus_spread=2.0,
                          max_coc=16.0):
    """返回带符号 CoC 半径（负=前景，正=背景，0=焦点）。

    ``|depth-focus|`` 在 ``focus_spread`` 内按 smootherstep 缓动增长，
    焦点处值与导数均为 0，过渡带之外才达到 ``max_coc``，
    取代线性分段换算造成的“完全清晰硬边”。

    支持标量、深度列表 / 元组、以及带 ``depth`` 的片元 dict。
    """
    if isinstance(depth, (list, tuple)):
        return [coc_smooth_transition(d, focus_depth, focus_spread, max_coc)
                for d in depth]
    if isinstance(depth, dict):
        fragment = dict(depth)
        d = float(fragment.get("depth", focus_depth))
        fragment["coc"] = coc_smooth_transition(
            d, focus_depth, focus_spread, max_coc)
        return fragment

    delta = float(depth) - float(focus_depth)
    spread = float(focus_spread)
    if spread <= 0.0:
        t = 0.0 if delta == 0.0 else 1.0
    else:
        t = min(1.0, abs(delta) / spread)
    coc = float(max_coc) * _smooth01(t)
    return -coc if delta < 0.0 else coc


# ---------------------------------------------------------------------------
# 修复 3：按光圈形状采样
# ---------------------------------------------------------------------------

def sample_by_aperture(aperture=None, count=16, radius=1.0):
    """生成与光圈形状匹配的面积均匀采样点。

    - 黄金角低差异角度 + ``sqrt`` 面积均匀径向分布，替换固定螺旋；
    - 多边形光圈按叶片数把径向距离塑形到刀片边界
      ``1/cos(a)``（以内切圆半径为基准），``roundness`` 在刀片
      与正圆之间插值；
    - 纯确定性、无随机数，光圈形状改变后采样分布随之改变，
      高光不会因采样失配缩成圆环。

    ``aperture`` 为数值时视作采样点数（兼容单参数调用）。
    """
    if isinstance(aperture, (int, float)) and not isinstance(aperture, bool):
        count = int(aperture)
        aperture = None
    aperture = aperture or {}
    blades = int(aperture.get("blades") or 0)
    rotation = float(aperture.get("rotation", 0.0))
    roundness = max(0.0, min(1.0, float(aperture.get("roundness", 1.0))))
    count = max(1, int(count))
    radius = float(radius)

    sector = 2.0 * math.pi / blades if blades >= 3 else 0.0
    points = []
    for i in range(count):
        theta = rotation + i * GOLDEN_ANGLE
        r = radius * math.sqrt((i + 0.5) / count)
        if blades >= 3:
            a = theta % sector
            if a > sector / 2.0:
                a -= sector
            polygon_factor = 1.0 / math.cos(a)
            blend = 1.0 + (1.0 - roundness) * (polygon_factor - 1.0)
        else:
            blend = 1.0
        points.append((r * blend * math.cos(theta),
                       r * blend * math.sin(theta)))
    return points


# ---------------------------------------------------------------------------
# 修复 4：透明物体单独深度
# ---------------------------------------------------------------------------

def transparent_depth(fragment, depth=None, alpha=None):
    """为半透明片元写独立深度 ``transparent_depth``。

    不覆盖不透明深度缓冲，只在片元上记录透明表面自身深度，
    散景据此把它放到正确的深度层，玻璃前的虚化层不再被穿透。
    支持片元 dict、深度数值、以及列表 / 元组批量处理。
    """
    if isinstance(fragment, (list, tuple)):
        return [transparent_depth(item, depth, alpha) for item in fragment]
    if isinstance(fragment, (int, float)):
        d = float(fragment)
        return {
            "depth": d,
            "transparent_depth": d,
            "transparent": True,
            "alpha": 1.0 if alpha is None else float(alpha),
        }

    record = dict(fragment)
    d = record.get("depth", depth)
    if d is None:
        raise ValueError("transparent fragment requires a surface depth")
    d = float(d)
    record["depth"] = d
    record["transparent_depth"] = d
    record["transparent"] = True
    if alpha is not None:
        record["alpha"] = float(alpha)
    record.setdefault("alpha", 1.0)
    return record


# ---------------------------------------------------------------------------
# 修复 5：CoC 半径按分辨率比例
# ---------------------------------------------------------------------------

def radius_by_ratio(coc, reference=_DEFAULT_REFERENCE, target=None):
    """按目标 / 参考分辨率的线性尺寸比重算 CoC 像素半径。

    CoC 是线性量，随高度（等比分辨率下任一边等价）等比缩放，
    切换分辨率后不再沿用固定像素值。支持数值、dict（含
    ``coc`` / ``max_coc``）与列表。
    """
    if target is None:
        target = reference
    factor = (_resolution_height(target) /
              _resolution_height(reference))
    if isinstance(coc, (list, tuple)):
        return [radius_by_ratio(c, reference, target) for c in coc]
    if isinstance(coc, dict):
        scaled = dict(coc)
        if "coc" in scaled:
            scaled["coc"] = radius_by_ratio(scaled["coc"], reference, target)
        if "max_coc" in scaled:
            scaled["max_coc"] = radius_by_ratio(
                scaled["max_coc"], reference, target)
        scaled["resolution"] = tuple(target)
        return scaled
    return float(coc) * factor


# ---------------------------------------------------------------------------
# 修复 6：导出前比对
# ---------------------------------------------------------------------------

def compare_on_export(preview, export_settings=None, tolerance=0.05):
    """比对预览与导出景深配置，返回差异报告与校正后的导出配置。

    导出 CoC 先按分辨率反比归一化到预览分辨率再比较，输出：
    ``match`` / ``diffs`` / ``tier_delta``（档位差）/
    ``export_reconciled``（按比例校正后的导出参数）。
    """
    if preview is None or isinstance(preview, (int, float)):
        preview = _default_settings()
    preview = dict(preview)
    preview_res = tuple(preview.get("resolution",
                                    preview.get("reference_resolution",
                                                _DEFAULT_REFERENCE)))
    preview_max_coc = float(preview.get("max_coc", 16.0))
    preview_focus = float(preview.get("focus_depth", 10.0))
    preview_aperture = preview.get("aperture")

    if export_settings is None:
        export_settings = dict(preview)
        export_settings["resolution"] = preview_res
    export_settings = dict(export_settings)
    export_res = tuple(export_settings.get("resolution", preview_res))
    export_max_coc = float(export_settings.get("max_coc", preview_max_coc))

    # 归一化到预览分辨率后再比，分辨率差异本身不算缺陷
    coc_at_preview = export_max_coc * (
        _resolution_height(preview_res) / _resolution_height(export_res))
    relative_error = abs(coc_at_preview - preview_max_coc) / max(
        preview_max_coc, 1e-9)

    diffs = []
    if relative_error > float(tolerance):
        diffs.append(
            "max_coc mismatch: relative error %.3f > tolerance %.3f"
            % (relative_error, tolerance))
    if abs(float(export_settings.get("focus_depth", preview_focus))
           - preview_focus) > 1e-9:
        diffs.append("focus_depth mismatch")
    if export_settings.get("aperture") != preview_aperture:
        diffs.append("aperture mismatch")

    tier_delta = (_coc_tier(coc_at_preview, preview_max_coc)
                  - _coc_tier(preview_max_coc, preview_max_coc))

    reconciled = dict(export_settings)
    reconciled["resolution"] = export_res
    reconciled["max_coc"] = preview_max_coc * (
        _resolution_height(export_res) / _resolution_height(preview_res))

    return {
        "match": not diffs,
        "diffs": diffs,
        "tier_delta": tier_delta,
        "preview_resolution": preview_res,
        "export_resolution": export_res,
        "export_reconciled": reconciled,
    }


# ---------------------------------------------------------------------------
# 管线：加载 / 对焦 / 散景 / 导出
# ---------------------------------------------------------------------------

def load(scene=None):
    """规范化场景：填默认值、校验并钳制参数，返回深拷贝。"""
    if scene is None or isinstance(scene, (int, float)):
        scene = {"camera": _default_settings(),
                 "fragments": _default_fragments()}
    if not isinstance(scene, dict):
        raise ValueError("scene must be a dict")

    result = deepcopy(scene)
    camera = result.setdefault("camera", {})
    defaults = _default_settings()
    for key, value in defaults.items():
        camera.setdefault(key, deepcopy(value))

    for name in ("reference_resolution", "resolution"):
        res = camera[name]
        if (not isinstance(res, (list, tuple)) or len(res) != 2
                or min(res) <= 0):
            raise ValueError("invalid resolution: %r" % (res,))
        camera[name] = (float(res[0]), float(res[1]))
    if camera["focus_spread"] <= 0:
        raise ValueError("focus_spread must be positive")
    if camera["max_coc"] < 0:
        raise ValueError("max_coc must be non-negative")

    aperture = camera["aperture"]
    if not isinstance(aperture, dict):
        raise ValueError("aperture must be a dict")
    aperture.setdefault("blades", 7)
    aperture.setdefault("rotation", 0.0)
    aperture.setdefault("roundness", 0.8)
    blades = int(aperture["blades"])
    if blades != 0 and blades < 3:
        raise ValueError("aperture blades must be 0 (circle) or >= 3")
    aperture["blades"] = blades
    aperture["roundness"] = max(0.0, min(1.0, float(aperture["roundness"])))

    fragments = result.setdefault("fragments", [])
    for index, fragment in enumerate(fragments):
        if not isinstance(fragment, dict) or "depth" not in fragment:
            raise ValueError("fragment requires dict with depth")
        depth = float(fragment["depth"])
        if not math.isfinite(depth) or depth <= 0:
            raise ValueError("fragment depth must be finite and > 0")
        fragment["depth"] = depth
        fragment.setdefault("id", "f%d" % index)
        fragment.setdefault("color", (0.5, 0.5, 0.5))
        fragment.setdefault("alpha", 1.0)
        fragment["alpha"] = max(0.0, min(1.0, float(fragment["alpha"])))
        if fragment.get("transparent"):
            fragment.setdefault("transparent_depth", depth)
    camera.setdefault("sort_mode", "depth_layer")
    return result


def focus(scene):
    """返回对焦参数；给定镜头物理参数时附带光圈直径推导值。"""
    if scene is None or isinstance(scene, (int, float)):
        scene = load()
    scene = load(scene)
    camera = scene["camera"]
    result = {
        "focus_depth": float(camera["focus_depth"]),
        "focus_spread": float(camera["focus_spread"]),
        "max_coc": float(camera["max_coc"]),
        "aperture": deepcopy(camera["aperture"]),
    }
    focal_length = camera.get("focal_length")
    f_number = camera.get("f_number")
    if focal_length and f_number:
        result["aperture_diameter"] = float(focal_length) / float(f_number)
    return result


def bokeh(scene, sample_count=16):
    """执行完整景深散景 pass。

    透明补深度 → 平滑 CoC → 分辨率比例换算 → 深度分层排序 →
    光圈形状采样 → back-to-front alpha over 合成。
    """
    if scene is None or isinstance(scene, (int, float)):
        scene = load()
    scene = load(scene)
    camera = scene["camera"]
    reference = camera["reference_resolution"]
    target = camera["resolution"]
    effective_max_coc = radius_by_ratio(
        camera["max_coc"], reference, target)

    prepared = []
    for fragment in scene["fragments"]:
        g = dict(fragment)
        if g.get("transparent") and "transparent_depth" not in g:
            g = transparent_depth(g)
        depth_for_coc = g.get("transparent_depth", g["depth"])
        # 先在参考分辨率下计算原始 CoC，最后统一按分辨率比例换算一次，
        # 避免导出时 max_coc 已校正又被重复缩放
        g["coc"] = coc_smooth_transition(
            depth_for_coc, camera["focus_depth"],
            camera["focus_spread"], camera["max_coc"])
        g["coc"] = radius_by_ratio(g["coc"], reference, target)
        prepared.append(g)

    layers = sort_by_depth_layer(
        prepared, focus_depth=camera["focus_depth"],
        max_coc=effective_max_coc)
    samples = sample_by_aperture(camera["aperture"], sample_count)

    color = (0.0, 0.0, 0.0)
    for layer in layers:
        a = float(layer.get("alpha", 1.0))
        src = layer["color"]
        color = tuple(color[i] * (1.0 - a) + src[i] * a for i in range(3))

    return {
        "scene": scene,
        "layers": layers,
        "order": [layer["id"] for layer in layers],
        "samples": samples,
        "color": color,
        "effective_max_coc": effective_max_coc,
        "tier_counts": _tier_counts(layers),
    }


def _tier_counts(layers):
    counts = {TIER_SHARP: 0, TIER_MEDIUM: 0, TIER_HEAVY: 0}
    for layer in layers:
        counts[layer["coc_tier"]] += 1
    return {"sharp": counts[TIER_SHARP],
            "medium": counts[TIER_MEDIUM],
            "heavy": counts[TIER_HEAVY]}


def export(result, target_resolution=None, path=None):
    """导出前比对并按比例校正，再以目标分辨率重算散景。

    ``path`` 给定时写出 PPM（P6）图像，否则只返回导出记录。
    """
    if result is None or isinstance(result, (int, float)):
        result = bokeh(load())
    if isinstance(result, dict) and "layers" in result:
        scene = result["scene"]
    else:
        scene = load(result)
        result = bokeh(scene)

    camera = scene["camera"]
    target = tuple(target_resolution or camera["resolution"])
    export_settings = dict(camera)
    export_settings["resolution"] = target

    report = compare_on_export(camera, export_settings)

    # 让 bokeh 内部完成唯一一次比例换算：max_coc 保持参考分辨率基准，
    # 只切换目标分辨率，避免校正后的 max_coc 被再次缩放
    export_scene = deepcopy(scene)
    export_scene["camera"]["resolution"] = target
    export_scene["camera"]["max_coc"] = float(camera["max_coc"])
    exported = bokeh(export_scene, sample_count=len(result["samples"]))
    record = {
        "report": report,
        "resolution": target,
        "reconciled_settings": report["export_reconciled"],
        "order": exported["order"],
        "layers": exported["layers"],
        "color": exported["color"],
        "samples": exported["samples"],
        "path": path,
    }
    if path is not None:
        _write_ppm(path, target, exported["layers"], camera)
    return record


def _write_ppm(path, resolution, layers, camera):
    width, height = int(resolution[0]), int(resolution[1])
    pixels = bytearray()
    for _ in range(height * width):
        pixels.extend((0, 0, 0))
    for layer in layers:
        x = int(float(layer.get("x", 0.5)) * width) % width
        y = int(float(layer.get("y", 0.5)) * height) % height
        r, g, b = (max(0, min(255, int(round(c * 255))))
                   for c in layer["color"])
        offset = (y * width + x) * 3
        pixels[offset:offset + 3] = bytes((r, g, b))
    with open(path, "wb") as fh:
        header = "P6\n%d %d\n255\n" % (width, height)
        fh.write(header.encode("ascii"))
        fh.write(bytes(pixels))


# ---------------------------------------------------------------------------
# 校验 / 指标 / 审计 / 兜底 / 确定性
# ---------------------------------------------------------------------------

def validate_dof(result):
    """对散景结果做四类正确性校验，全部通过时 ``ok=True``。"""
    if result is None or isinstance(result, (int, float)):
        result = bokeh(load())
    if "layers" not in result:
        result = bokeh(result)
    layers = result["layers"]
    scene = result["scene"]
    camera = scene["camera"]

    # 1. 分层顺序：前景出现之后不得再出现背景（前景不能被背景盖住）
    foreground_seen = False
    layer_order_ok = True
    for layer in layers:
        if layer["side"] == "foreground":
            foreground_seen = True
        elif layer["side"] == "background" and foreground_seen:
            layer_order_ok = False
            break

    # 2. CoC 连续性：焦点处为 0，两侧随远离焦点单调不减，过渡带内有中间值
    focus = float(camera["focus_depth"])
    spread = float(camera["focus_spread"])
    max_coc = float(camera["max_coc"])
    probe = [coc_smooth_transition(focus + (i - 20) * spread / 10.0,
                                   focus, spread, max_coc)
             for i in range(41)]
    # i 增大 → 深度从焦点左侧（更近）扫到右侧（更远）
    left = [abs(v) for v in probe[:20]]      # 靠近焦点方向为 left[19]
    right = [abs(v) for v in probe[21:]]     # 远离焦点方向
    continuity_ok = (
        probe[20] == 0.0
        and all(left[i] >= left[i + 1] - 1e-12
                for i in range(len(left) - 1))
        and all(right[i] <= right[i + 1] + 1e-12
                for i in range(len(right) - 1))
        and (max_coc == 0.0
             or (0.0 < abs(probe[21]) < max_coc
                 and max(abs(v) for v in probe) == max_coc)))

    # 3. 光圈采样点全部落在光圈形状之内
    aperture = camera["aperture"]
    blades = int(aperture["blades"])
    bound = (1.0 / math.cos(math.pi / blades) if blades >= 3 else 1.0)
    samples_ok = all(
        math.hypot(x, y) <= bound + 1e-9 for x, y in result["samples"])

    # 4. 透明片元都带独立深度
    transparent_ok = all(
        "transparent_depth" in layer
        for layer in layers if layer.get("transparent"))

    # 5. 分辨率比例：有效 CoC 与比例公式一致
    expected_max = radius_by_ratio(
        camera["max_coc"], camera["reference_resolution"],
        camera["resolution"])
    resolution_ok = abs(
        expected_max - result["effective_max_coc"]) <= 1e-9

    checks = {
        "layer_order": layer_order_ok,
        "coc_continuity": continuity_ok,
        "aperture_samples": samples_ok,
        "transparent_depth": transparent_ok,
        "resolution_radius": resolution_ok,
    }
    return {"checks": checks, "ok": all(checks.values())}


def metrics(result):
    """返回散景结果的量化指标。"""
    if result is None or isinstance(result, (int, float)):
        result = bokeh(load())
    if "layers" not in result:
        result = bokeh(result)
    layers = result["layers"]
    cocs = [abs(float(layer.get("coc", 0.0))) for layer in layers]
    return {
        "fragment_count": len(layers),
        "tier_counts": _tier_counts(layers),
        "foreground": sum(1 for l in layers if l["side"] == "foreground"),
        "infocus": sum(1 for l in layers if l["side"] == "infocus"),
        "background": sum(1 for l in layers if l["side"] == "background"),
        "transparent": sum(1 for l in layers if l.get("transparent")),
        "max_abs_coc": max(cocs) if cocs else 0.0,
        "mean_abs_coc": sum(cocs) / len(cocs) if cocs else 0.0,
        "sample_count": len(result["samples"]),
    }


def audit(scene=None):
    """按六个缺陷类别静态审计场景配置，默认规范场景应无发现。"""
    if scene is None or isinstance(scene, (int, float)):
        scene = load()
    raw = deepcopy(scene)
    findings = []
    camera = raw.get("camera", {})

    if float(camera.get("focus_spread", 0.0)) <= 0:
        findings.append({"id": "hard-edge-coc", "severity": "high",
                         "message": "focus_spread 缺失或非正，CoC 将出现清晰硬边"})

    aperture = camera.get("aperture")
    if not isinstance(aperture, dict) or int(aperture.get("blades", 0)) < 0:
        findings.append({"id": "fixed-spiral-sampling", "severity": "high",
                         "message": "光圈配置缺失，采样分布无法随光圈形状变化"})

    for fragment in raw.get("fragments", []):
        if fragment.get("transparent") and (
                "depth" not in fragment
                and "transparent_depth" not in fragment):
            findings.append({"id": "missing-transparent-depth",
                             "severity": "high",
                             "message": "透明片元 %r 无深度，散景会将其穿透"
                             % fragment.get("id")})

    reference = camera.get("reference_resolution")
    resolution = camera.get("resolution")
    if reference and resolution and tuple(reference) != tuple(resolution) \
            and not raw.get("coc_scaled"):
        findings.append({"id": "pixel-coc-resolution", "severity": "medium",
                         "message": "分辨率已切换但 CoC 仍按像素给定，需按比例重算"})

    if camera.get("sort_mode") == "coc_tier_only":
        findings.append({"id": "tier-only-sort", "severity": "high",
                         "message": "仅按 CoC 档排序，同档前景会被背景盖住"})

    export_settings = raw.get("export")
    if export_settings is not None:
        report = compare_on_export(camera, export_settings)
        if not report["match"]:
            findings.append({"id": "export-mismatch", "severity": "high",
                             "message": "导出景深与预览不一致: %s"
                             % "; ".join(report["diffs"])})

    return {"findings": findings, "clean": not findings}


def fallback(scene=None, reason=None):
    """生成安全兜底配置：关闭虚化、圆光圈、丢弃无效片元。"""
    reasons = []
    if reason:
        reasons.append(str(reason))
    if isinstance(scene, dict):
        salvaged = []
        for fragment in scene.get("fragments", []):
            depth = fragment.get("depth") if isinstance(fragment, dict) else None
            if isinstance(depth, (int, float)) and math.isfinite(depth) \
                    and depth > 0:
                salvaged.append(fragment)
            else:
                reasons.append("dropped fragment without valid depth: %r"
                               % (fragment.get("id")
                                  if isinstance(fragment, dict) else fragment))
        safe = load({"camera": _default_settings(), "fragments": salvaged})
    else:
        safe = load()
        if scene is not None:
            reasons.append("unusable scene payload, replaced by defaults")

    safe["camera"]["max_coc"] = 0.0
    safe["camera"]["aperture"] = {"blades": 0, "rotation": 0.0,
                                  "roundness": 1.0}
    safe["fallback"] = True
    safe["reasons"] = reasons
    return safe


def determinism(scene=None, runs=2):
    """同一场景重复跑散景，校验输出逐字节一致（采样确定性）。"""
    if scene is None or isinstance(scene, (int, float)):
        scene = load()
    runs = max(2, int(runs))
    outputs = [bokeh(deepcopy(scene)) for _ in range(runs)]
    first = outputs[0]
    deterministic = all(output == first for output in outputs[1:])
    return {
        "deterministic": deterministic,
        "runs": runs,
        "diff": None if deterministic else "bokeh outputs differ across runs",
    }
