# REVEAL readout-mask hook v3, loaded by rmask_hook.pth in the reveal env. Inert unless RMASK_MAP is set or this process's command
# line names a readout-mask task file (tasks_rm_*). Then PIL.Image.open(path) reads the masked copy when it exists; relative
# paths are resolved against the working directory first. Frame and close-up redirects are counted separately and appended to
# RMASK_LOG (default reveal_us/logs/rmask_hook_auto.log) at exit, tagged with the task file.
import os
def _cmdline():
    try:
        return open('/proc/self/cmdline', 'rb').read().decode('utf-8', 'ignore').replace('\0', ' ')
    except Exception:
        return ''
_V = __import__('os').environ['SURB_ROOT']
_M = os.environ.get('RMASK_MAP') or (f'{_V}/mm_uncbirads/={_V}/rmask/frames/;{_V}/reveal_etsp/roi_crops/={_V}/rmask/crops/' if 'tasks_rm_' in _cmdline() else None)
if _M:
    try:
        _maps = [tuple(x.split('=', 1)) for x in _M.split(';') if '=' in x]
        _cnt = {'frame': 0, 'crop': 0, 'miss': 0}
        def _redir(p):
            s = os.fspath(p)
            if not isinstance(s, str):
                return p
            s2 = s if os.path.isabs(s) else os.path.abspath(s)
            for i, (a, b) in enumerate(_maps):
                if s2.startswith(a):
                    t = b + s2[len(a):]
                    if os.path.exists(t):
                        _cnt['frame' if i == 0 else 'crop'] += 1
                        return t
                    _cnt['miss'] += 1
                    return p
            return p
        import PIL.Image as _PI
        _orig = _PI.open
        def _open(fp, *a, **k):
            if isinstance(fp, (str, os.PathLike)):
                fp = _redir(fp)
            return _orig(fp, *a, **k)
        _PI.open = _open
        import atexit, re as _re
        def _dump():
            try:
                tag = (_re.findall(r'tasks_rm_[a-z]+_s\d+', _cmdline()) or ['env'])[0]
                with open(os.environ.get('RMASK_LOG') or f'{_V}/logs/rmask_hook_auto.log', 'a') as f:
                    f.write(f"{os.getpid()} {tag} frame {_cnt['frame']} crop {_cnt['crop']} miss {_cnt['miss']}\n")
            except Exception:
                pass
        atexit.register(_dump)
    except Exception:
        pass
