import pytest
import graphics.dof_bokeh_coc as mod

CASES = [
    ("sort_by_depth_layer", (1,)),
    ("coc_smooth_transition", (1,)),
    ("sample_by_aperture", (1,)),
    ("transparent_depth", (1,)),
    ("radius_by_ratio", (1,)),
    ("compare_on_export", (1,)),
    ("load", (1,)),
    ("focus", (1,)),
    ("bokeh", (1,)),
    ("export", (1,)),
    ("validate_dof", (1,)),
    ("metrics", (1,)),
    ("audit", (1,)),
    ("fallback", (1,)),
    ("determinism", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
