from pathlib import Path
import os
import sys
sys.path.insert(0, os.environ["VUSFA_ROOT"])
from vusfa.env.nativebridge import fine_worker, thor_windows
from ai2thor.controller import Controller
private_log = Path(__file__).with_name('unity_continuous.log' if os.getenv('VUSFA_CONTINUOUS_STARTS')=='1' else 'unity.log')
if os.getenv('VUSFA_CONTINUOUS_STARTS')=='1':
    original_checked=fine_worker.checked
    def verified_checked(controller,name,**kwargs):
        if name=='Teleport':
            kwargs['forceAction']=False
        return original_checked(controller,name,**kwargs)
    fine_worker.checked=verified_checked
def adapter_command(controller, *args):
    return Controller.unity_command(controller, *args) + [
        '-force-d3d11', '-force-device-index', os.environ.get('VUSFA_RENDER_ADAPTER','1'), '-logFile', str(private_log)]
thor_windows.WindowsController.unity_command = adapter_command
def checked_controller(**kwargs):
    controller = thor_windows.create_controller(**kwargs)
    header = private_log.read_text(errors='replace')[:8192]
    if not any('Renderer:' in line and os.environ.get('VUSFA_RENDERER_NAME','890M') in line for line in header.splitlines()):
        controller.stop()
        raise RuntimeError(f'Independent renderer adapter verification failed: {header[:1300]}')
    return controller
fine_worker.make_controller = checked_controller
fine_worker.main()
