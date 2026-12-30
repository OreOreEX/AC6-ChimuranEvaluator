"""Application version (the evaluation model has its own number, see docs/EVALUATION.md)."""
__version__ = "0.1.0"
# stamped into datasets so stored data can be told apart when the reader / model changes
EVAL_MODEL = "8.11"          # evaluation model (docs/EVALUATION.md, shown as "v8")
HUD_READER = "2"             # HUD reading (hud.py / killfeed.py / pipeline.observe): bump when the
                             # raw observations change -> datasets need a rebuild from the video
DATASET_SCHEMA = 1           # dataset/ file layout (docs/DATASET.md)
