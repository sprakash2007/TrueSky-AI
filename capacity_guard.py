"""Header-only admission checks for the original TrueSky app.
No resampling, no engine/model changes. Estimates are conservative, not guarantees.
"""
from contextlib import contextmanager
from pathlib import Path
import math
import os
import shutil
import tempfile
import zipfile

MIB = 1024 ** 2

class CapacityError(ValueError):
    pass

class Borrowed:
    """Keep a Streamlit upload open if a metadata reader closes its input."""
    def __init__(self, stream):
        self.stream = stream
    def read(self, *args): return self.stream.read(*args)
    def seek(self, *args): return self.stream.seek(*args)
    def tell(self): return self.stream.tell()
    def close(self): pass
    def __getattr__(self, key): return getattr(self.stream, key)

@contextmanager
def borrow(stream):
    pos = stream.tell()
    try:
        stream.seek(0)
        yield Borrowed(stream)
    finally:
        stream.seek(pos)

def file_size(stream):
    if stream is None:
        return 0
    with borrow(stream) as f:
        return int(f.seek(0, 2))

def available_memory():
    """Return a measurable Linux memory headroom, or None if not available."""
    caps = []
    try:
        for line in Path('/proc/meminfo').read_text().splitlines():
            if line.startswith('MemAvailable:'):
                caps.append(int(line.split()[1]) * 1024)
                break
    except (OSError, ValueError, IndexError):
        pass
    roots = {Path('/sys/fs/cgroup'), Path('/sys/fs/cgroup/memory')}
    try:
        for line in Path('/proc/self/cgroup').read_text().splitlines():
            _, controllers, path = line.split(':', 2)
            if not controllers or 'memory' in controllers.split(','):
                base = Path('/sys/fs/cgroup/memory' if controllers else '/sys/fs/cgroup')
                target = base / path.lstrip('/')
                while target == base or base in target.parents:
                    roots.add(target)
                    if target == base: break
                    target = target.parent
    except (OSError, ValueError):
        pass
    for root in roots:
        for lim, usage, reclaim in [('memory.max','memory.current','inactive_file'), ('memory.limit_in_bytes','memory.usage_in_bytes','total_inactive_file')]:
            try:
                limit = int((root/lim).read_text().strip())
                if limit <= 0 or limit >= 2**60: continue
                used = int((root/usage).read_text().strip())
                # Inactive file cache (e.g., disk-backed frames) is reclaimable.
                stat = dict(x.split() for x in (root/'memory.stat').read_text().splitlines())
                caps.append(max(0, limit-used+min(used,int(stat.get(reclaim,0)))))
            except (OSError, ValueError):
                continue
    return min(caps) if caps else None

def geometry(engine, stream, name):
    """Read dimensions before allocating pixel arrays. Preserve input position."""
    ext = Path(name).suffix.lower()
    try:
        with borrow(stream) as f:
            if ext in engine.FITS_EXT:
                from astropy.io import fits
                with fits.open(f, memmap=False, lazy_load_hdus=True, do_not_scale_image_data=True) as hdus:
                    hdu = next((h for h in hdus if isinstance(h,(fits.PrimaryHDU,fits.ImageHDU,fits.CompImageHDU)) and int(h.header.get('NAXIS',0))>=2),None)
                    if hdu is None: raise ValueError('No FITS image HDU found.')
                    h=hdu.header; nd=int(h['NAXIS'])
                    if nd not in (2,3): raise ValueError('Expected 2-D FITS or CTYPE3=RGB.')
                    d=[int(h.get('NAXIS'+str(i),0)) for i in range(1,nd+1)]
                    if nd==3 and d[2]==3 and str(h.get('CTYPE3','')).upper()=='RGB': w,hh,c=d[0],d[1],3
                    else:
                        d=[v for v in d if v!=1]
                        if len(d)!=2: raise ValueError('Expected 2-D FITS or CTYPE3=RGB.')
                        w,hh=d;c=3 if engine.bayer_pattern(h) else 1
                kind='fits'
            elif ext in engine.IMAGE_EXT:
                from PIL import Image
                with Image.open(f) as im:
                    w,hh=im.size
                    c=1 if len(im.getbands())==1 and im.mode!='P' else 3
                kind='photo'
            elif ext in engine.RAW_EXT:
                # RAW remains optional; file metadata can be camera-specific. Do not claim a size guarantee.
                return None
            else: raise ValueError('Unsupported image type.')
        if min(w,hh)<16 or w*hh>engine.MAX_PIXELS:
            raise ValueError(f'Image dimensions {w} x {hh} are outside the supported 16-pixel minimum and {engine.MAX_PIXELS//1_000_000} megapixel limit.')
        return int(w),int(hh),int(c),kind
    except (ImportError, MemoryError):
        raise
    except Exception as exc:
        raise ValueError(f'{name}: unable to validate image header. {exc}') from exc

def estimate_bytes(pixels, source_channels, out_channels, master_count, max_member):
    # Includes decoder copies, calibration arrays, stacking tiles, CNN/gradient, and export headroom.
    return int(128*MIB + 2*max_member + pixels*(40 + 16*source_channels + 36*out_channels + 16*master_count))

def validate(engine,z,files,masters,color,headroom=None,check_disk=True):
    """Do not resize or modify any file. Return a capacity estimate for diagnostics."""
    files=list(files or []); masters=[f for f in masters if f is not None]
    available=available_memory() if headroom is None else int(headroom)
    infos=[]; max_member=0; names=[]
    def add(name,size,stream,master=False):
        nonlocal max_member
        max_member=max(max_member,int(size))
        # This check precedes opening/decompressing image data.
        if available is not None and 2*size+128*MIB>available:
            raise CapacityError('Not enough available memory to safely decode this input. Clear old results, close other sessions, or process at full resolution locally.')
        if not master and Path(name.replace('\\','/')).stem.lower().replace('-','_').replace(' ','_') in {'master_bias','master_dark','master_flat','masterbias','masterdark','masterflat'}:
            raise ValueError(f'{name}: calibration master was included among LIGHT images. Use the separate matching BIAS/DARK/FLAT upload fields.')
        info=geometry(engine,stream,name)
        if master and (info is None or info[-1]!='fits' or info[2]!=1):
            # A 2-D CFA master can contain a Bayer header; the original engine accepts it.
            if info is None or info[-1]!='fits': raise ValueError(f'{name}: calibration master must be a FITS image.')
        if info is not None: infos.append((info,master,name))
    if z is not None:
        names=engine.zip_members(z)
        with borrow(z) as f, zipfile.ZipFile(f) as arc:
            for name in names:
                item=arc.getinfo(name)
                with arc.open(item) as stream: add(name,item.file_size,stream)
    else:
        names=[f.name for f in files]
        for f in files: add(f.name,file_size(f),f)
    for f in masters: add(f.name,file_size(f),f,True)
    light=[info for info,master,_ in infos if not master]
    if light:
        w,h,c,kind=light[0]
        if any((info[0],info[1],info[3])!=(w,h,kind) for info in light[1:]):
            raise ValueError('All LIGHT frames must share dimensions and source type.')
        if any((info[0],info[1])!=(w,h) for info,master,_ in infos if master):
            raise ValueError('Calibration master dimensions do not match the LIGHT frames.')
        source_channels=max(info[2] for info in light)
        out_channels=1 if color.startswith('Monochrome') or (color.startswith('Auto:') and kind=='fits') else source_channels
        pixels=w*h
        required=estimate_bytes(pixels,source_channels,out_channels,len(masters),max_member)
        disk=len(names)*pixels*out_channels*4+256*MIB
    else:
        # Native RAW is optional and not estimated by this header checker.
        required=128*MIB+2*max_member; disk=None
    if available is not None and required>available:
        raise CapacityError(f'Estimated additional memory {required/MIB:.0f} MiB exceeds currently available {available/MIB:.0f} MiB. Try monochrome for telescope data or clear old results. Large observations may need local processing; no pixels have been resized.')
    if check_disk and disk is not None and shutil.disk_usage(tempfile.gettempdir()).free<disk:
        raise CapacityError(f'Need approximately {disk/1024**3:.2f} GiB temporary disk; free space or choose monochrome.')
    return {'estimated_additional_bytes':required,'available_bytes':available,'temporary_disk_bytes':disk,'light_count':len(names)}
