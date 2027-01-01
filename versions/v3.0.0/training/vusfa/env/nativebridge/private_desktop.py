"""Run a Windows GUI/renderer or its Python driver on a separate, non-active Win32 desktop.

Usage: python tools/private_desktop.py (--log FILE | --stdio) -- PROGRAM [ARG ...]
The desktop is never switched to. The child retains a real graphics device.
"""
import argparse
from contextlib import ExitStack, contextmanager
import ctypes as ct
from ctypes import wintypes as w
import msvcrt
import os
from pathlib import Path
import subprocess
import sys
import uuid


class Startup(ct.Structure):
    _fields_ = [('cb', w.DWORD), ('reserved', w.LPWSTR), ('desktop', w.LPWSTR), ('title', w.LPWSTR),
                *[(s,w.DWORD) for s in ('x','y','cx','cy','cols','rows','fill','flags')],
                ('show',w.WORD),('reserved_len',w.WORD),('reserved_data',ct.c_void_p),
                ('stdin',w.HANDLE),('stdout',w.HANDLE),('stderr',w.HANDLE)]


class ProcessInfo(ct.Structure):
    _fields_ = [('process',w.HANDLE),('thread',w.HANDLE),('pid',w.DWORD),('tid',w.DWORD)]


class StartupEx(ct.Structure):
    _fields_ = [('startup', Startup), ('attributes', ct.c_void_p)]


@contextmanager
def stdio_handles(log):
    with ExitStack() as stack:
        if log is None:
            streams = (sys.stdin, sys.stdout, sys.stderr)
        else:
            log.parent.mkdir(parents=True, exist_ok=True)
            output = stack.enter_context(log.open('wb'))
            null = stack.enter_context(open(os.devnull, 'rb'))
            streams = (null, output, output)
        handles = []
        for stream in streams:
            fd = os.dup(stream.fileno())
            stack.callback(os.close, fd)
            handle = msvcrt.get_osfhandle(fd)
            os.set_handle_inheritable(handle, True)
            handles.append(handle)
        yield handles


@contextmanager
def handle_list(kernel, handles):
    size = ct.c_size_t()
    kernel.InitializeProcThreadAttributeList.argtypes = [ct.c_void_p, w.DWORD, w.DWORD, ct.POINTER(ct.c_size_t)]
    kernel.UpdateProcThreadAttribute.argtypes = [ct.c_void_p, w.DWORD, ct.c_size_t, ct.c_void_p,
                                                 ct.c_size_t, ct.c_void_p, ct.c_void_p]
    kernel.DeleteProcThreadAttributeList.argtypes = [ct.c_void_p]
    kernel.InitializeProcThreadAttributeList(None, 1, 0, ct.byref(size))
    if not size.value:
        raise ct.WinError(ct.get_last_error())
    attributes = ct.create_string_buffer(size.value)
    if not kernel.InitializeProcThreadAttributeList(attributes, 1, 0, ct.byref(size)):
        raise ct.WinError(ct.get_last_error())
    try:
        permitted = (w.HANDLE * len(handles))(*handles)
        if not kernel.UpdateProcThreadAttribute(attributes, 0, 0x00020002, permitted, ct.sizeof(permitted), None, None):
            raise ct.WinError(ct.get_last_error())
        yield attributes
    finally:
        kernel.DeleteProcThreadAttributeList(attributes)


def run(command, log=None):
    user=ct.WinDLL('user32',use_last_error=True); kernel=ct.WinDLL('kernel32',use_last_error=True)
    user.CreateDesktopW.argtypes=[w.LPCWSTR,w.LPCWSTR,ct.c_void_p,w.DWORD,w.DWORD,ct.c_void_p]; user.CreateDesktopW.restype=w.HANDLE
    user.CloseDesktop.argtypes=[w.HANDLE]
    kernel.CreateProcessW.argtypes=[w.LPCWSTR,w.LPWSTR,ct.c_void_p,ct.c_void_p,w.BOOL,w.DWORD,ct.c_void_p,w.LPCWSTR,ct.POINTER(StartupEx),ct.POINTER(ProcessInfo)]
    kernel.WaitForSingleObject.argtypes=[w.HANDLE,w.DWORD];kernel.WaitForSingleObject.restype=w.DWORD
    kernel.GetExitCodeProcess.argtypes=[w.HANDLE,ct.POINTER(w.DWORD)]
    kernel.CloseHandle.argtypes=[w.HANDLE]
    name='THOR_Render_'+uuid.uuid4().hex
    desk=user.CreateDesktopW(name,None,None,0,0x01ff,None)
    if not desk: raise ct.WinError(ct.get_last_error())
    try:
        with stdio_handles(log) as handles, handle_list(kernel, handles) as attributes:
            setup=StartupEx();setup.startup.cb=ct.sizeof(setup);setup.startup.desktop=name;setup.startup.flags=0x100
            setup.startup.stdin,setup.startup.stdout,setup.startup.stderr=handles
            setup.attributes=ct.cast(attributes,ct.c_void_p)
            info=ProcessInfo(); line=ct.create_unicode_buffer(subprocess.list2cmdline([str(x) for x in command]))
            ok=kernel.CreateProcessW(str(command[0]),line,None,None,True,0x08080000,None,None,ct.byref(setup),ct.byref(info))
            if not ok:raise ct.WinError(ct.get_last_error())
        kernel.CloseHandle(info.thread)
        try:
            if log is None:
                print(f'Private rendering desktop {name}, driver PID={info.pid}', file=sys.stderr, flush=True)
            else:
                print(f'Private rendering desktop {name}, driver PID={info.pid}; output={log}', flush=True)
            if kernel.WaitForSingleObject(info.process,0xffffffff)!=0:raise ct.WinError(ct.get_last_error())
            status=w.DWORD()
            if not kernel.GetExitCodeProcess(info.process,ct.byref(status)):raise ct.WinError(ct.get_last_error())
            return status.value
        finally:kernel.CloseHandle(info.process)
    finally:user.CloseDesktop(desk)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--log',type=Path)
    mode.add_argument('--stdio',action='store_true',help='pass through binary stdin/stdout and diagnostic stderr')
    parser.add_argument('command',nargs=argparse.REMAINDER);args=parser.parse_args()
    command=args.command[1:] if args.command[:1]==['--'] else args.command
    if not command:parser.error('Expected an executable after --')
    raise SystemExit(run(command,args.log))
