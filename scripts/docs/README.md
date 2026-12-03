# Regenerating the README figures

Run from the project root with the app's virtual environment (`MUJOCO_GL=egl`). The charts only need
matplotlib (any Python); the others need the project's `.venv`.

```bash
S=scripts/docs; T=/tmp/so101_docs
# 1. one episode per skill with the deployed model -> frames (retries until a success, max 8 scenes)
.venv/bin/python -I $S/capture_tasks.py "$PWD" $T/frames obj_arm,place,stack,push,give,dual_pick,dual,pick
# 2. GIFs, keyframe gallery and camera figure -> docs/images
.venv/bin/python -I $S/make_media.py $T/frames docs/images
# 3. per-skill evaluation (3 shards in parallel) -> docs/data/skill_eval
for k in 0 1 2; do .venv/bin/python -I $S/skill_eval.py "$PWD" docs/data/skill_eval $k 3 & done; wait
# 4. charts from runs/ and the per-skill results -> docs/images
python3 -I $S/charts.py "$PWD" docs/images docs/data/skill_eval
```

The charts read the run folders named in `charts.py` (`runs/` is not in the repository). The UI
screenshots were taken with headless Chrome against the running app (`./so101.sh start`).
