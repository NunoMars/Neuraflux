"""Explicit, verified update download from the project's GitHub release channel.
No automatic execution, arbitrary repository URLs, credential use, or shell calls.
Both GitHub's HTTPS asset digest and the published SHA-256 sidecar must match.
"""
from dataclasses import dataclass
import hashlib,json,os,platform,re,stat,sys,tempfile,threading,time
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request,HTTPRedirectHandler,build_opener
from . import __version__

REPO='NunoMars/Neuraflux'
API=f'https://api.github.com/repos/{REPO}/releases?per_page=20'
ORIGINS={'api.github.com','github.com','release-assets.githubusercontent.com','objects.githubusercontent.com'}
MAX_METADATA=2*1024**2
MAX_ASSET=200*1024**2
VERSION=re.compile(r'v?(0|[1-9][0-9]{0,5})\.(0|[1-9][0-9]{0,5})\.(0|[1-9][0-9]{0,5})')
DIGEST=re.compile(r'sha256:([a-f0-9]{64})')

@dataclass(frozen=True)
class Update:
    tag:str
    name:str
    url:str
    checksum_url:str
    sha256:str
    size:int
    prerelease:bool


def version_tuple(value):
    m=VERSION.fullmatch(value) if isinstance(value,str) else None
    if not m:raise ValueError('unsupported version format')
    return tuple(map(int,m.groups()))


def _https(url):
    u=urlsplit(url)
    if u.scheme!='https' or u.hostname not in ORIGINS or u.username or u.password or u.port not in (None,443) or u.fragment:
        raise ValueError('untrusted update origin')
    return url


class ReleaseRedirect(HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        _https(newurl)
        return super().redirect_request(req,fp,code,msg,headers,newurl)


def _open(url):
    _https(url)
    req=Request(url,headers={'User-Agent':'Neuraflux-Local-Studio/'+__version__,'Accept':'application/vnd.github+json' if url==API else 'application/octet-stream'})
    resp=build_opener(ReleaseRedirect()).open(req,timeout=12)
    try:_https(resp.geturl())
    except Exception:resp.close();raise
    return resp


def _bounded(url,limit,opener):
    with opener(url) as r:
        _https(r.geturl());data=r.read(limit+1)
    if len(data)>limit:raise ValueError('update metadata exceeds limit')
    return data


def platform_suffix():
    if platform.machine().lower() not in ('amd64','x86_64'):raise ValueError('No verified installer on this architecture')
    if sys.platform=='win32':return 'windows-x64-Setup.exe'
    if sys.platform.startswith('linux'):
        os_release=platform.freedesktop_os_release()
        if os_release.get('ID')=='ubuntu' and os_release.get('VERSION_ID')=='24.04':return 'ubuntu24.04-amd64.deb'
    raise ValueError('No verified installer on this platform')


def choose_release(releases,current,suffix):
    if not isinstance(releases,list) or len(releases)>20:raise ValueError('invalid release list')
    candidates=[]
    for r in releases:
        if not isinstance(r,dict) or r.get('draft') is not False:continue
        tag=r.get('tag_name')
        if not isinstance(tag,str) or not tag.startswith('v') or not VERSION.fullmatch(tag):continue
        ver=version_tuple(tag)
        if ver>version_tuple(current):candidates.append((ver,r))
    if not candidates:return None
    _,r=max(candidates,key=lambda x:x[0]);tag=r['tag_name'];name=f'Neuraflux-{tag[1:]}-{suffix}'
    assets=r.get('assets')
    if not isinstance(assets,list) or len(assets)>100:raise ValueError('invalid release assets')
    def one(n):
        matches=[a for a in assets if isinstance(a,dict) and a.get('name')==n]
        if len(matches)!=1:raise ValueError('required versioned asset missing or duplicated')
        a=matches[0];expected=f'https://github.com/{REPO}/releases/download/{tag}/{n}'
        if a.get('browser_download_url')!=expected or a.get('state')!='uploaded':raise ValueError('invalid asset source')
        return a,expected
    file,url=one(name);side,side_url=one(name+'.sha256');m=DIGEST.fullmatch(file.get('digest') or '')
    size=file.get('size')
    if not m or type(size) is not int or not 1<=size<=MAX_ASSET or type(side.get('size')) is not int or not 1<=side['size']<=512:raise ValueError('invalid release asset digest or size')
    return Update(tag,name,url,side_url,m.group(1),size,r.get('prerelease') is True)


def check_update(*,current=__version__,suffix=None,opener=_open):
    return choose_release(json.loads(_bounded(API,MAX_METADATA,opener)),current,suffix or platform_suffix())


def local_path(path):
    path=Path(path).absolute()
    if path.anchor.startswith("\\") or ".." in path.parts:raise ValueError("update path is not a local absolute path")
    for item in (path,*path.parents):
        info=item.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info,"st_file_attributes",0)&0x400:
            raise ValueError("update path has a link or reparse point")
    return path.resolve(strict=True)   # normalizes Windows 8.3 aliases without accepting links


def verify_file(path,update):
    path=local_path(path)
    info=path.lstat()
    if not stat.S_ISREG(info.st_mode) or path.name!=update.name or info.st_size!=update.size:
        raise ValueError('update file identity or length differs')
    with path.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
    if h!=update.sha256:raise ValueError('update SHA-256 mismatch')
    return path


def open_verified_installer(path,update):
    """Explicit user-confirmed native installer handoff; no shell or URL execution."""
    path=verify_file(path,update)
    if os.name=="nt":
        if not path.name.endswith("-windows-x64-Setup.exe"):raise ValueError("wrong platform installer")
        os.startfile(str(path),"open")
    else:
        if not path.name.endswith("-ubuntu24.04-amd64.deb"):raise ValueError("wrong platform installer")
        opener="/usr/bin/xdg-open"
        if not Path(opener).is_file():raise OSError("system package opener is unavailable")
        pid=os.posix_spawn(opener,[opener,str(path)],os.environ)
        threading.Thread(target=os.waitpid,args=(pid,0),daemon=True).start()


def download_update(update,directory,*,opener=_open):
    if not isinstance(update,Update):raise ValueError('invalid update')
    base=f'https://github.com/{REPO}/releases/download/{update.tag}/{update.name}'
    if (update.name not in (f"Neuraflux-{update.tag[1:]}-windows-x64-Setup.exe",f"Neuraflux-{update.tag[1:]}-ubuntu24.04-amd64.deb") or update.url!=base or update.checksum_url!=base+'.sha256' or Path(update.name).name!=update.name or not VERSION.fullmatch(update.tag) or not re.fullmatch(r'[a-f0-9]{64}',update.sha256) or not 1<=update.size<=MAX_ASSET):raise ValueError('invalid update identity')
    side=_bounded(update.checksum_url,512,opener).decode('ascii').strip()
    if not re.fullmatch(re.escape(update.sha256)+r'\s+\*?'+re.escape(update.name),side):raise ValueError('published checksum differs from release digest')
    root=Path(directory).expanduser().absolute();root.mkdir(mode=0o700,parents=True,exist_ok=True)
    root=local_path(root)
    target=root/update.name
    if target.exists() or target.is_symlink():return verify_file(target,update)
    fd,tmp=tempfile.mkstemp(prefix='.neuraflux-update-',suffix='.part',dir=root);tmp=Path(tmp);started=time.monotonic();h=hashlib.sha256();n=0
    try:
        with os.fdopen(fd,'wb') as f,opener(update.url) as resp:
            _https(resp.geturl())
            while True:
                data=resp.read(1024**2)
                if not data:break
                n+=len(data)
                if n>update.size or time.monotonic()-started>180:raise ValueError('update download exceeded limits')
                f.write(data);h.update(data)
            if n!=update.size or h.hexdigest()!=update.sha256:raise ValueError('download size or checksum mismatch')
            f.flush();os.fsync(f.fileno())
        # Never destroy or overwrite an existing user file, even on a race.
        if os.name=='nt':os.rename(tmp,target)
        else:os.link(tmp,target);tmp.unlink()
        return verify_file(target,update)
    finally:tmp.unlink(missing_ok=True)


def update_directory():
    root=Path(os.environ.get('LOCALAPPDATA',Path.home())) if os.name=='nt' else Path.home()/'.local'/'share'
    return root/'Neuraflux'/'updates'


def update_preference_path():
    return update_directory().parent / "startup-update-check.json"


def startup_updates_enabled(path=None):
    """Only an explicit, local opt-in enables the metadata request."""
    target=Path(path) if path is not None else update_preference_path()
    try:
        target=local_path(target)
        if not target.is_file() or target.stat().st_size>64:return False
        with target.open("rb") as stream: raw=stream.read(65)
        return raw==b'{"check_at_startup":true}\n'
    except (OSError,ValueError):return False


def set_startup_updates(enabled,path=None):
    from .private_history import save_private_atomic
    if type(enabled) is not bool:raise ValueError("invalid update preference")
    target=Path(path) if path is not None else update_preference_path()
    target.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    parent=local_path(target.parent)
    target=parent/target.name
    if target.exists() or target.is_symlink():local_path(target)
    save_private_atomic(target,b'{"check_at_startup":true}\n' if enabled else b'{"check_at_startup":false}\n')
