"""Release-local sanity checks; independent of private figure tooling."""
import json
def require_matplotlib_panel_alignment(fig, axes, panel_ids, json_out):
    axes=list(axes)
    if len(axes)!=len(panel_ids):
        raise ValueError('Panel count mismatch')
    bounds=[list(a.get_position().bounds) for a in axes]
    if any(w<=0 or h<=0 for x,y,w,h in bounds):
        raise ValueError('Invalid panel dimensions')
    json_out.write_text(json.dumps(dict(panels=panel_ids,bounds=bounds,scope='positive panel dimensions'),indent=2))
