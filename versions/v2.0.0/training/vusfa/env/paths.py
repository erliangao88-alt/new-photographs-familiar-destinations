"""Environment-only resources and the separately installed simulator runtime."""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ASSET_ROOT = PROJECT_ROOT / 'assets' / 'environment'
ANCHOR_ROOT = ASSET_ROOT / 'anchors'
RUNTIME_ROOT = Path(os.environ.get('VUSFA_THOR_ROOT', str(PROJECT_ROOT.parent / 'AI2THOR'))).resolve()
