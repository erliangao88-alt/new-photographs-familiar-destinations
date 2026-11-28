"""Environment-only resources and the separately installed simulator runtime."""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ASSET_ROOT = Path(os.environ.get('VUSFA_ENVIRONMENT_ASSETS', PROJECT_ROOT / 'assets' / 'environment')).expanduser().resolve()
ANCHOR_ROOT = ASSET_ROOT / 'anchors'
WINDOW_ASSETS = Path(os.environ.get('VUSFA_WINDOW_ASSETS', PROJECT_ROOT / 'experiments' / 'kitchen_multigoal' / 'window1218_assets')).expanduser().resolve()
RUNTIME_ROOT = Path(os.environ.get('VUSFA_THOR_ROOT', str(PROJECT_ROOT.parent / 'AI2THOR'))).resolve()
