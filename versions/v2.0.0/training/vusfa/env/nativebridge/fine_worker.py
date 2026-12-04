"""Native rendering and motion on continuous positions, on the isolated THOR interpreter."""
import math
import os
import sys
import traceback


from .worker import ACTIONS, Episode, checked, get_frame, make_controller
from .wire import read_message, write_message
from ..protocol import NavigationProtocol


def xyz(row):
    return dict(zip('xyz', map(float, row[:3]), strict=True))


def pose(event):
    agent = event.metadata['agent']
    pos = agent['position']
    return [pos['x'], pos['y'], pos['z'], agent['rotation']['y'] % 360.]


def yaw_delta(a, b):
    return abs((a-b+180.) % 360.-180.)


class NativeFineTask:
    def __init__(self):
        self.episode = Episode(make_controller)
        self.episode.size = 224
        self.protocol = NavigationProtocol()
        self.verified = set()

    def enter(self, scene, exe):
        if scene == self.episode.scene:
            return
        if scene not in self.protocol.scenes('train'):
            raise ValueError(f'Unqualified fine navigation scene: {scene}')
        if not self.verified:
            self.protocol.verify_player(exe)
        self.episode.enter_scene(dict(scene=scene, executable=exe, profile='locobot'))
        self.protocol.check_layout(scene, {'layout':self.episode.layout})
        self.verified.add(scene)

    def batch(self, cmd):
        self.enter(cmd['scene'],cmd['exe'])
        result, blocked, frames = [], [], bytearray()
        op = cmd['op']
        for i,row in enumerate(cmd['poses']):
            # Only the final camera image is consumed after a movement. Avoid exporting
            # a redundant PNG and preserve the original native landing validation.
            render_start = op == 'render' or cmd['actions'][i] == 4
            event = checked(self.episode.controller, 'Teleport', position=xyz(row),
                            rotation=dict(x=0., y=row[3], z=0.), horizon=0, renderImage=render_start)
            self.episode.check_layout(event)
            landed = pose(event)
            if math.dist(row[:3],landed[:3]) > .001 or yaw_delta(row[3],landed[3]) > .02:
                raise RuntimeError(f'Native room changed requested pose {row} to {landed}.')
            stopped = False
            if op == 'step':
                act = cmd['actions'][i]
                if act < 4:
                    kwargs = {'degrees':15.} if act >= 2 else {'moveMagnitude':.25}
                    event = self.episode.controller.step(action=ACTIONS[act], **kwargs)
                    actual = pose(event)
                    moved = math.hypot(actual[0]-row[0],actual[2]-row[2])
                    turned = yaw_delta(actual[3],row[3])
                    if act in (0,1):
                        sign = 1. if act == 0 else -1.
                        theta = math.radians(row[3])
                        expected = (row[0]+sign*.25*math.sin(theta),row[2]+sign*.25*math.cos(theta))
                        stopped = moved < .001
                        if turned > .05 or (not stopped and math.dist((actual[0],actual[2]),expected) > .001):
                            raise RuntimeError(f'Unexpected native translation: {row} -> {actual}')
                    elif (not event.metadata['lastActionSuccess'] or moved > .001
                            or yaw_delta(actual[3],row[3]+(15. if act==3 else -15.)) > .05):
                        raise RuntimeError(f'Unexpected native turn: {row} -> {actual}')
                    self.episode.check_layout(event)
            actual = pose(event)
            result.append(actual)
            blocked.append(stopped)
            frames.extend(get_frame(event,224))
        return dict(poses=result,blocked=blocked),frames


def main():
    output = os.fdopen(os.dup(sys.stdout.fileno()), 'wb', buffering=0)
    os.dup2(sys.stderr.fileno(),sys.stdout.fileno())
    task = NativeFineTask()
    try:
        while True:
            try:
                cmd,_ = read_message(sys.stdin.buffer)
            except EOFError:
                return
            try:
                op = cmd['op']
                if op == 'close':
                    write_message(output,dict(ok=True,id=cmd['id']))
                    return
                if op not in ('render','step'):
                    raise ValueError(f'Unrecognized operation {op}.')
                meta,rgb = task.batch(cmd)
                write_message(output,dict(ok=True,id=cmd['id'],**meta),rgb)
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                write_message(output,dict(ok=False,id=cmd['id'],error=repr(exc)))
    finally:
        task.episode.close()
        output.close()


if __name__ == '__main__':
    main()
