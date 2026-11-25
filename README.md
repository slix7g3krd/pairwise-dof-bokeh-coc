# pairwise-dof-bokeh-coc

## 领域

游戏、图形与多媒体

## 主题

景深散景与 CoC

## 说明

深度分层、CoC 过渡与光圈采样。

初始状态下 `graphics/dof_bokeh_coc.py` 中所有函数抛出 `NotImplementedError`，测试全部失败。
修复实现后运行：

```bash
python -m pytest -q
```

期望全部通过。
