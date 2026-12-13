"""Conservative single-photo processing; original FITS pipeline stays independent."""
from dataclasses import replace
from pathlib import Path
import zipfile
import importlib.util
import capacity_guard as cg
import cv2
import numpy as np

AUTO_COLOR = 'Auto: color photos / monochrome FITS'
MONO = 'Monochrome (lower disk use)'

def source_depth(a):
    if a.dtype == np.uint8: return 255
    if a.dtype == np.uint16: return 65535
    return None

def decode_photo(raw, name, engine):
    a = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    if a is None: raise ValueError(f'{name}: image could not be decoded.')
    depth = source_depth(a)
    if a.ndim == 3:
        if a.shape[2] not in (3,4): raise ValueError('Unsupported channels.')
        a = cv2.cvtColor(a, cv2.COLOR_BGRA2RGB if a.shape[2] == 4 else cv2.COLOR_BGR2RGB)
    return engine.validate_array(a, name), depth

def gentle_photo(a, depth):
    """Small, edge-protected luminance corrections; no stretching or generated detail."""
    src = np.asarray(a, dtype=np.float32)
    out = np.empty_like(src)
    unit = depth / 255.0
    # Process in overlapping row blocks rather than allocating multiple full-size RGB buffers.
    for top in range(0, src.shape[0], 256):
        end = min(top+256, src.shape[0]); lo = max(0,top-3); hi = min(src.shape[0],end+3)
        tile = src[lo:hi]
        y = cv2.cvtColor(tile, cv2.COLOR_RGB2GRAY) if tile.ndim == 3 else tile
        smooth = cv2.bilateralFilter(y, 5, 7.0*unit, 1.25)
        residual = smooth-y
        # Avoid modifying edges, bright point sources, or well-exposed subjects.
        weight = np.clip(1.0-np.abs(residual)/(12.0*unit),0,1)*np.clip(1.0-y/(160.0*unit),0,1)
        change = np.clip(.85*residual*weight,-2.5*unit,2.5*unit)
        central = change[top-lo:end-lo]
        region = src[top:end]
        np.clip(region+(central[...,None] if region.ndim==3 else central),0,depth,out=out[top:end])
    return out

def natural_preview(a, depth, maxdim=1250):
    h,w = a.shape[:2]; ratio = min(1.0,maxdim/max(h,w))
    if ratio<1: a=cv2.resize(a,(max(1,round(w*ratio)),max(1,round(h*ratio))),interpolation=cv2.INTER_AREA)
    return np.rint(np.clip(np.nan_to_num(a,nan=0.0),0,depth)*(255.0/depth)).astype(np.uint8)

def natural_png(a, depth):
    p=np.rint(np.clip(np.nan_to_num(a,nan=0.0),0,depth)).astype(np.uint16 if depth==65535 else np.uint8)
    if p.ndim==3: p=cv2.cvtColor(p,cv2.COLOR_RGB2BGR)
    ok,buf=cv2.imencode('.png',p)
    if not ok: raise RuntimeError('PNG export failed.')
    return buf.tobytes()

def raw_available():
    try:
        return importlib.util.find_spec('rawpy') is not None
    except (ImportError, ValueError):
        return False


def validate_upload_names(engine, names, archived=False):
    if archived and len(set(names)) != len(names):
        raise ValueError('ZIP contains duplicate LIGHT file paths. Rename the duplicate entries or rebuild the ZIP so every image has a unique path.')
    if any(Path(n).suffix.lower() in engine.RAW_EXT for n in names) and not raw_available():
        raise ValueError('Native camera RAW is unavailable on this installation. Convert camera RAW to 16-bit TIFF, or use an installation with rawpy.')


def preflight(engine,z,files,masters=(),color=AUTO_COLOR):
    """Check archive metadata before decoding pixels or clearing existing results."""
    if z is not None:
        try:
            names = engine.zip_members(z)
        except zipfile.BadZipFile as exc:
            raise ValueError('Invalid or incomplete ZIP archive. Recreate the ZIP and upload it again.') from exc
    else:
        names = [f.name for f in files]
        if not names:
            raise ValueError('Upload at least one LIGHT image.')
        if len(names) > engine.MAX_FRAMES:
            raise ValueError(f'Maximum {engine.MAX_FRAMES} LIGHT frames per run.')
    validate_upload_names(engine,names,z is not None)
    return cg.validate(engine,z,files,masters,color)


def process_input(engine,z,files,masters,headers,opts,preset,progress=None):
    names,records=engine.iter_uploads(z,files)
    try:
        validate_upload_names(engine,names,z is not None)
    except Exception:
        records.close()
        raise
    is_photo=len(names)==1 and Path(names[0]).suffix.lower() in engine.IMAGE_EXT
    if opts.color==AUTO_COLOR:
        opts=replace(opts,color=MONO if all(Path(n).suffix.lower() in engine.FITS_EXT for n in names) else 'Automatic color')
    if not is_photo:
        with engine.closing(records):
            return engine.process(names,records,masters,headers,opts,progress),None
    records.close()
    # Decode once to retain the actual bit depth, even for a dark 16-bit image.
    if z is not None:
        z.seek(0)
        with zipfile.ZipFile(z) as archive: a,depth=decode_photo(archive.read(names[0]),names[0],engine)
    else: a,depth=decode_photo(files[0].getvalue(),names[0],engine)
    auto=not preset.startswith('Manual') and not preset.startswith('Scientific')
    if auto and depth is not None: opts=replace(opts,gradient=False,ai_strength=0.,align=False,rotation=False,reject_trails=False,single_trail=False)
    elif preset.startswith('Scientific'): opts=replace(opts,gradient=False,ai_strength=0.,single_trail=False)
    with engine.closing((x for x in [(names[0],a,{},'photo')])) as rows:
        r=engine.process(names,rows,masters,headers,opts,progress)
    if auto and depth is not None:
        r.enhanced=gentle_photo(r.stack,depth)
        r.report['quality']=engine.quality_metrics(r.reference,r.stack,r.corrected,r.enhanced)
        r.report['model']='Off for rendered single photograph; edge-aware photographic denoising'
        r.report['warnings'].append('Natural single-photo enhancement: no astronomy stretch, no gradient flattening, no invented stars. Improvement depends on the input.')
    if depth is not None:
        r.report['photo_display']={'native_max':depth,'automatic_natural_mode':auto,'display':'Native rendered exposure, no astronomical stretch'}
    return r,depth

def make_views(engine,r,depth,levels):
    if depth is None:
        return {'raw':engine.preview(r.first,maxdim=1250),'first':engine.preview(r.reference,levels,maxdim=1250),'stack':engine.preview(r.stack,levels,maxdim=1250),'enhanced':engine.preview(r.enhanced,levels,maxdim=1250)}
    return {key:natural_preview(a,depth) for key,a in [('raw',r.first),('first',r.reference),('stack',r.stack),('enhanced',r.enhanced)]}

# Source adapter is applied to an exact verified release. Fail closed on a different release.
def patch_app(source):
    changes = [
        ('import engine as e\n','import engine as e\nimport photo_quality as pq\n'),
        ("['Balanced · AI enhancement','Scientific-style stack · no AI/gradient','Manual controls']", "['Automatic · recommended','Scientific-style stack · no AI/gradient','Manual controls']"),
        ("['Automatic color','Monochrome (lower disk use)'],index=1", "[pq.AUTO_COLOR,'Automatic color','Monochrome (lower disk use)'],index=0"),
        ("Broad background correction + bundled CNN at 65% strength.", "Automatic: preserve exposure/color for one rendered photo; telescope data uses the original broad background correction and CNN at 65% strength."),
        ("        names,records=e.iter_uploads(z,files)\n        with e.closing(records):\n            mb,bh=e.read_master(bias);md,dh=e.read_master(dark);mf,fh=e.read_master(flat)\n            opts=e.Options", "        mb,bh=e.read_master(bias);md,dh=e.read_master(dark);mf,fh=e.read_master(flat)\n        opts=e.Options"),
        ("            r=e.process(names,records,(mb,md,mf),(bh,dh,fh),opts,lambda f,t:bar.progress(min(1.,max(0.,float(f))),text=t))", "        r,photo_depth=pq.process_input(e,z,files,(mb,md,mf),(bh,dh,fh),opts,preset,lambda f,t:bar.progress(min(1.,max(0.,float(f))),text=t))"),
        ("views={'raw':e.preview(r.first,maxdim=1250),'first':e.preview(r.reference,lev,maxdim=1250),'stack':e.preview(r.stack,lev,maxdim=1250),'enhanced':e.preview(r.enhanced,lev,maxdim=1250)}", "views=pq.make_views(e,r,photo_depth,lev)"),
        ("'overlay':overlay,'levels':lev}", "'overlay':overlay,'levels':lev,'photo_depth':photo_depth}"),
        ("st.caption('All three images below use the same stack-derived display stretch. The linear FITS data are not stretched.')", "st.caption('Single rendered photo: native exposure and colors, with no astronomical display stretch.' if r.get('photo_depth') else 'All three images below use the same stack-derived display stretch. The linear FITS data are not stretched.')"),
        ("else:data=e.png_bytes(a,r['levels']);name=stem+'.png';mime='image/png'", "else:data=pq.natural_png(a,r['photo_depth']) if r.get('photo_depth') else e.png_bytes(a,r['levels']);name=stem+'.png';mime='image/png'"),
        ("PNG (stretched display)", "PNG (display image)"),
        ("PNG is an 8-bit display product.", "PNG preserves 8/16-bit depth in single-photo mode; astronomical PNGs use an 8-bit stretch."),
    ]
    for old,new in changes:
        if source.count(old)!=1: raise RuntimeError('Photo adapter: unexpected original release source.')
        source=source.replace(old,new,1)
    # Validate uploads before releasing previous successful results. Hide unavailable RAW
    # extensions from the individual picker; archives receive an explicit validation error.
    extra = [
        ("types=[x[1:] for x in sorted(e.FITS_EXT|e.IMAGE_EXT|e.RAW_EXT)]", "types=[x[1:] for x in sorted(e.FITS_EXT|e.IMAGE_EXT|(e.RAW_EXT if pq.raw_available() else set()))]"),
        ("st.caption('FITS, JPEG, PNG, TIFF, BMP. Native camera RAW needs optional rawpy; otherwise export to 16-bit TIFF. Up to 500 MB per file.')", "st.caption('FITS, JPEG, PNG, TIFF, BMP. '+('Native camera RAW enabled (camera support varies). ' if pq.raw_available() else 'Native camera RAW unavailable; export to 16-bit TIFF. ')+'Up to 500 MB per file; processing capacity depends on available memory and temporary disk.')"),
        ("if run:\n    st.session_state.pop('v4_result',None)", "if run:\n    try:\n        pq.preflight(e,z,files,(bias,dark,flat),color)\n    except (ValueError, OSError, MemoryError, e.zipfile.BadZipFile) as exc:\n        st.session_state['v4_error']=(str(exc), 'Upload validation; existing results retained.')\n        run=False\n\nif run:\n    st.session_state.pop('v4_result',None)"),
    ]
    for old,new in extra:
        if source.count(old)!=1: raise RuntimeError('Upload guard: unexpected original release source.')
        source=source.replace(old,new,1)
    compile(source,'app.py','exec')
    return source
