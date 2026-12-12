"""TrueSky AI V4: bounded-memory astrophotography processing.
Core algorithms are independent of Streamlit. No network/API required.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
from contextlib import closing
import io, math, os, shutil, tempfile, warnings, zipfile
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parent
FITS_EXT={'.fit','.fits','.fts'}
IMAGE_EXT={'.png','.jpg','.jpeg','.tif','.tiff','.bmp'}
RAW_EXT={'.cr2','.cr3','.nef','.arw','.dng','.raf','.rw2','.orf','.pef'}
EXTS=FITS_EXT|IMAGE_EXT|RAW_EXT
MAX_FRAMES=200
MAX_PIXELS=32_000_000
MAX_MEMBER=512*1024**2
MAX_EXPANDED=16*1024**3
cv2.setNumThreads(min(4, max(1,os.cpu_count() or 1)))

@dataclass
class Options:
    stack: str='Sigma-clipped mean'
    sigma: float=3.5
    align: bool=True
    rotation: bool=False
    reject_trails: bool=True
    gradient: bool=True
    ai_strength: float=.65
    color: str='Automatic color'
    scale: str='Auto detect'
    dark_includes_bias: bool=True
    flat_calibrated: bool=False
    single_trail: bool=False
    temp_dir: str|None=None

@dataclass
class Result:
    first: np.ndarray
    reference: np.ndarray
    stack: np.ndarray
    corrected: np.ndarray
    enhanced: np.ndarray
    header: object
    report: dict
    mask: np.ndarray|None=None


def finite_sample(a, limit=200_000):
    a=np.asarray(a); v=a.ravel()[::max(1,a.size//limit)]
    return v[np.isfinite(v)]

def median(a, default=0.):
    v=finite_sample(a)
    return float(np.median(v)) if v.size else float(default)

def mad(a):
    v=finite_sample(a)
    if not v.size:return 0.
    return float(1.4826*np.median(np.abs(v-np.median(v))))

def lum(a):
    if a.ndim==2:return a
    # RGB arrays (not BGR). Use a fixed weighted linear luminance.
    return cv2.transform(a,np.array([[.2126,.7152,.0722]],np.float32))

def fill_invalid(a):
    if np.isfinite(a).all():return a
    return np.where(np.isfinite(a),a,median(a)).astype(np.float32)

def noise_sigma(a):
    """Robust high-frequency noise estimator, less sensitive to stars than whole-image SD.
    Correlated noise can be underestimated; use background ROI for quality comparison.
    """
    a=lum(a)
    h,w=a.shape
    if min(h,w)<4:return max(mad(a),1e-6)
    # Sample local adjacent 2x2 diagonal differences. Do not stride before differences.
    step=max(1,int(math.sqrt(h*w/250000)))
    z=(a[:-1:step,:-1:step]-a[1::step,:-1:step]-a[:-1:step,1::step]+a[1::step,1::step])*.5
    return max(mad(z),1e-6)

def validate_array(a,name='image'):
    if a.ndim not in (2,3) or (a.ndim==3 and a.shape[2]!=3):raise ValueError(f'{name}: expected a grayscale or RGB image, got {a.shape}.')
    if min(a.shape[:2])<16:raise ValueError(f'{name}: image must be at least 16 x 16 pixels.')
    if a.shape[0]*a.shape[1]>MAX_PIXELS:raise ValueError(f'{name}: maximum {MAX_PIXELS//1_000_000} megapixels per frame.')
    if not np.isfinite(a).any():raise ValueError(f'{name}: no finite pixels.')
    return np.ascontiguousarray(a,dtype=np.float32)


def decode(data,name):
    """Read linear 2-D FITS, explicitly marked RGB FITS, standard images, optional native RAW."""
    ext=Path(name).suffix.lower()
    if ext in FITS_EXT:
        from astropy.io import fits
        with fits.open(io.BytesIO(data),memmap=False,lazy_load_hdus=True) as hdul:
            hdu=next((h for h in hdul if isinstance(h,(fits.PrimaryHDU,fits.ImageHDU,fits.CompImageHDU)) and int(h.header.get('NAXIS',0))>=2),None)
            if hdu is None:raise ValueError(f'{name}: no image HDU found.')
            head=hdu.header.copy()
            dims=[int(head.get(f'NAXIS{i}',0)) for i in range(1,int(head.get('NAXIS',0))+1)]
            if len(dims)>3 or not dims or math.prod(dims)>MAX_PIXELS*3:raise ValueError(f'{name}: image is too large or is a multi-dimensional science cube.')
            a=np.squeeze(np.asarray(hdu.data))
            if a.ndim==3 and a.shape[0]==3 and str(head.get('CTYPE3','')).upper()=='RGB':a=np.moveaxis(a,0,-1)
            elif a.ndim!=2:raise ValueError(f'{name}: use 2-D FITS or a FITS explicitly marked CTYPE3=RGB.')
            a=validate_array(a,name)
        return a,head,'fits'
    if ext in IMAGE_EXT:
        a=cv2.imdecode(np.frombuffer(data,dtype=np.uint8),cv2.IMREAD_UNCHANGED)
        if a is None:raise ValueError(f'{name}: image could not be decoded.')
        if a.ndim==3:
            if a.shape[2] not in (3,4):raise ValueError(f'{name}: unsupported channels.')
            a=cv2.cvtColor(a,cv2.COLOR_BGRA2RGB if a.shape[2]==4 else cv2.COLOR_BGR2RGB)
        return validate_array(a,name),{},'photo'
    if ext in RAW_EXT:
        try:import rawpy
        except ImportError as exc:raise ValueError('Native camera RAW requires optional rawpy. Export the image to 16-bit TIFF or install rawpy in a supported Python environment.') from exc
        # LibRaw may need a file path; use a temporary directory that closes before removal on Windows.
        with tempfile.TemporaryDirectory(prefix='truesky_raw_') as td:
            path=Path(td)/('image'+ext);path.write_bytes(data)
            with rawpy.imread(str(path)) as raw:
                a=raw.postprocess(use_camera_wb=True,no_auto_bright=True,gamma=(1,1),output_bps=16)
        return validate_array(a,name),{},'raw'
    raise ValueError(f'{name}: unsupported file extension.')


def zip_members(upload):
    upload.seek(0)
    with zipfile.ZipFile(upload) as z:
        items=[i for i in z.infolist() if not i.is_dir() and Path(i.filename).suffix.lower() in EXTS and not any(p.startswith('.') or p=='__MACOSX' for p in i.filename.replace('\\','/').split('/'))]
        if not items:raise ValueError('ZIP contains no supported LIGHT images.')
        if len(items)>MAX_FRAMES:raise ValueError(f'Maximum {MAX_FRAMES} LIGHT frames per run.')
        if sum(i.file_size for i in items)>MAX_EXPANDED or any(i.file_size>MAX_MEMBER for i in items):raise ValueError('ZIP expands beyond the safety limits (16 GiB total / 512 MiB per image).')
        if any(i.flag_bits&1 for i in items):raise ValueError('Encrypted ZIPs are not supported.')
        return [i.filename for i in items]

def iter_uploads(zip_upload=None,files=()):
    if zip_upload is not None:
        names=zip_members(zip_upload)
        def gen():
            zip_upload.seek(0)
            with zipfile.ZipFile(zip_upload) as z:
                for name in names:yield name,*decode(z.read(name),name)
        return names,gen()
    files=list(files or [])
    if not files:raise ValueError('Upload at least one LIGHT image.')
    if len(files)>MAX_FRAMES:raise ValueError(f'Maximum {MAX_FRAMES} frames.')
    names=[f.name for f in files]
    def gen():
        for f in files:
            yield f.name,*decode(f.getvalue(),f.name)
    return names,gen()


def read_master(upload):
    if upload is None:return None,{}
    a,h,k=decode(upload.getvalue(),upload.name)
    if k!='fits' or a.ndim!=2:raise ValueError('Calibration masters must be 2-D FITS files.')
    return a,h

def scale_masters(light,bias,dark,flat,opt):
    notes=[]; scaled=[]
    # Scale raw-normalized bias/dark/uncorrected flat separately, not a calibrated unit flat.
    light_sample=finite_sample(light)
    if not light_sample.size:raise ValueError('First LIGHT contains no valid values.')
    light_scale=float(np.percentile(np.abs(light_sample),99))
    for label,a in zip(('BIAS','DARK','FLAT'),(bias,dark,flat)):
        if a is None:scaled.append(None);continue
        if a.shape!=light.shape:raise ValueError(f'{label} dimensions {a.shape} do not match raw LIGHT {light.shape}.')
        if label=='FLAT' and opt.flat_calibrated:
            factor=1.
        elif opt.scale=='Normalized 0-1 to 16-bit ADU':factor=65535.
        elif opt.scale=='Already in matching units':factor=1.
        else:
            v=finite_sample(a)
            factor=65535. if v.size and np.percentile(np.abs(v),99.9)<=1.1 and light_scale>16 else 1.
        scaled.append(np.asarray(a,np.float32)*np.float32(factor) if factor!=1 else np.asarray(a,np.float32))
        notes.append(f'{label}: '+('multiplied by 65535 (inferred; confirm units)' if factor!=1 else 'unchanged units'))
    b,d,f=scaled
    if d is not None and not opt.dark_includes_bias and b is None:raise ValueError('A bias-subtracted dark requires a separate BIAS master for this calibration mode.')
    fn=None
    if f is not None:
        fn=f.copy()
        if b is not None and not opt.flat_calibrated:fn-=b
        med=median(fn,float('nan'))
        if not np.isfinite(med) or med<=0:raise ValueError('Flat normalization failed: non-positive median after correction. Check master scale and flat type.')
        fn/=med
        invalid=~np.isfinite(fn)|(fn<.05)|(fn>20)
        fn[invalid]=np.nan
        notes.append(f'FLAT: normalized; {100*invalid.mean():.3f}% invalid response pixels masked.')
    if d is not None:notes.append('DARK subtraction; '+('dark assumed to include bias.' if opt.dark_includes_bias else 'separate BIAS also subtracted.'))
    elif b is not None:notes.append('BIAS subtraction only (no DARK).')
    else:notes.append('No BIAS/DARK subtraction.')
    if f is None:notes.append('No FLAT correction.')
    return b,d,fn,notes

def calibrate(a,b,d,fn,opt):
    a=np.array(a,dtype=np.float32,copy=True)
    if d is not None:
        a-=d
        if not opt.dark_includes_bias and b is not None:a-=b
    elif b is not None:a-=b
    if fn is not None:
        with np.errstate(divide='ignore',invalid='ignore'):a/=fn
    a[~np.isfinite(a)]=np.nan
    return a


def bayer_pattern(h):
    p=str(h.get('BAYERPAT','')).strip().upper()
    if p not in ('RGGB','BGGR','GRBG','GBRG'):return ''
    a=np.array(list(p)).reshape(2,2)
    try:a=np.roll(a,(-int(h.get('YBAYROFF',0))%2,-int(h.get('XBAYROFF',0))%2),axis=(0,1))
    except (ValueError,TypeError):pass
    return ''.join(a.ravel())

def demosaic(a,pattern,mono=False):
    """Float32 normalized bilinear interpolation; preserves known CFA samples, no 16-bit clipping."""
    h,w=a.shape;valid=np.isfinite(a);vals=np.where(valid,a,0).astype(np.float32)
    grid=np.array(list(pattern)).reshape(2,2)
    kernel=np.array([[1,2,1],[2,4,2],[1,2,1]],np.float32)
    out=np.zeros((h,w) if mono else (h,w,3),np.float32)
    any_valid=np.ones((h,w),bool)
    for c,ch in enumerate('RGB'):
        mask=np.zeros((h,w),np.float32)
        for yy,xx in zip(*np.where(grid==ch)):mask[yy::2,xx::2]=1
        mask*=valid
        num=cv2.filter2D(vals*mask,-1,kernel,borderType=cv2.BORDER_REFLECT_101)
        den=cv2.filter2D(mask,-1,kernel,borderType=cv2.BORDER_REFLECT_101)
        v=np.full_like(a,np.nan)
        np.divide(num,den,out=v,where=den>0);v[mask>0]=a[mask>0]
        if mono:out+=v*(.2126,.7152,.0722)[c]
        else:out[:,:,c]=v
        any_valid &= np.isfinite(v)
    out[~any_valid]=np.nan
    return out

def color_convert(a,h,mode):
    mono=mode=='Monochrome (lower disk use)'
    p=bayer_pattern(h) if a.ndim==2 else ''
    if p:return demosaic(a,p,mono)
    return lum(a) if mono else a


def reg_view(a,maxdim=1000):
    l=fill_invalid(lum(a));h,w=l.shape
    r=min(1.,maxdim/max(h,w));nh=max(16,int(round(h*r)));nw=max(16,int(round(w*r)))
    small=cv2.resize(l,(nw,nh),interpolation=cv2.INTER_AREA) if (nh,nw)!=(h,w) else l.copy()
    # Remove broad gradients and stabilize very bright sources.
    bg=cv2.GaussianBlur(small,(0,0),max(3,min(nh,nw)/45))
    small-=bg
    s=max(noise_sigma(small),mad(small),1e-6)
    small=np.arcsinh(small/(3*s)).astype(np.float32)
    small-=small.mean()
    return small,(w/nw,h/nh)

def align_to(ref_view,frame,rotation=False):
    rv,(sx,sy)=ref_view; mv,_=reg_view(frame)
    if rv.shape!=mv.shape:raise ValueError('Registration dimensions differ.')
    win=cv2.createHanningWindow((rv.shape[1],rv.shape[0]),cv2.CV_32F)
    # phaseCorrelate may mutate inputs when a window is supplied in some OpenCV builds.
    (dx,dy),resp=cv2.phaseCorrelate(rv.copy(),mv.copy(),win)
    w,h=frame.shape[1],frame.shape[0]
    if not np.isfinite([dx,dy,resp]).all() or resp<.035 or abs(dx*sx)>.28*w or abs(dy*sy)>.28*h:
        return None,{'dx':float(dx*sx) if np.isfinite(dx) else None,'dy':float(dy*sy) if np.isfinite(dy) else None,'response':float(resp) if np.isfinite(resp) else None,'rotation_deg':0.,'status':'Skipped: unreliable translation'}
    warp=np.array([[1,0,dx],[0,1,dy]],np.float32);angle=0.;quality=float(resp)
    if rotation:
        try:
            score,trial=cv2.findTransformECC(rv,mv,warp.copy(),cv2.MOTION_EUCLIDEAN,(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,60,1e-5),None,5)
            an=math.degrees(math.atan2(float(trial[1,0]),float(trial[0,0])))
            if np.isfinite(trial).all() and score>.45 and abs(an)<12:
                warp=trial;angle=an;quality=float(score)
        except cv2.error:pass
    # T_orig = S T_small S^-1 (reference pixel to moving pixel); inverse-map warping.
    T=np.array([[warp[0,0],warp[0,1]*sx/sy,warp[0,2]*sx],[warp[1,0]*sy/sx,warp[1,1],warp[1,2]*sy]],np.float32)
    # Use NaN outside the field, not reflected stars; invalidate partial edge interpolation.
    if frame.ndim==2:out=cv2.warpAffine(frame,T,(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_CONSTANT,borderValue=float('nan'))
    else:out=cv2.warpAffine(frame,T,(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_CONSTANT,borderValue=(float('nan'),)*3)
    return out,{'dx':float(T[0,2]),'dy':float(T[1,2]),'response':quality,'rotation_deg':angle,'status':'Used'}


def stack_tiles(cube,mode,sigma=3.5,noise_floor=0.,progress=None):
    """Compute exact per-pixel median/mean or robust clipped mean, limited row blocks."""
    n,h,w=cube.shape[:3];channels=1 if cube.ndim==3 else cube.shape[-1]
    rows=max(1,min(48,2_000_000//max(1,n*w*channels)))
    out=np.empty(cube.shape[1:],np.float32);rejected=0;valid_count=0
    for y in range(0,h,rows):
        block=np.array(cube[:,y:min(y+rows,h)],dtype=np.float32,copy=True,order='C')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            if n==1:r=block[0]
            elif mode=='Median':r=np.nanmedian(block,axis=0)
            elif mode=='Mean':r=np.nanmean(block,axis=0,dtype=np.float32)
            elif mode=='Sigma-clipped mean':
                m=np.nanmedian(block,axis=0)
                dev=np.abs(block-m)
                scale=np.nanmedian(dev,axis=0)*np.float32(1.4826)
                # A fixed noise floor avoids accepting a huge single outlier when MAD is zero.
                floor=np.float32(max(float(noise_floor)*.75,1e-6))
                keep=np.isfinite(block)&(dev<=np.float32(sigma)*np.maximum(scale,floor))
                rejected+=int(np.count_nonzero(np.isfinite(block)&~keep));valid_count+=int(np.count_nonzero(np.isfinite(block)))
                block[~keep]=np.nan
                r=np.nanmean(block,axis=0,dtype=np.float32);r=np.where(np.isfinite(r),r,m)
            else:raise ValueError('Unknown stacking method.')
        out[y:y+len(r)]=r
        if progress and (y//rows)%8==0:progress(min(1.,(y+rows)/h))
    return out,{'rejected_samples':rejected,'finite_samples':valid_count,'tile_rows':rows}


def line_candidates(residual,threshold=5.0,reference=None):
    """Detect only long straight positive residuals; return full-size corridor mask.
    A line is a candidate artifact, not a confirmed satellite.
    """
    r=lum(residual);h,w=r.shape
    if min(h,w)<64:return np.zeros((h,w),bool),[]
    sig=max(noise_sigma(r),mad(r),1e-5);center=median(r)
    # The positive residual threshold is applied before downsampling to preserve thin trails.
    cutoff=threshold*sig
    if reference is not None:
        # Suppress bright-source residuals from subpixel resampling and seeing changes.
        # A real long trail can still be recovered through surrounding sky; the stack
        # handles any source-overlap outliers not covered by the candidate corridor.
        ref=fill_invalid(lum(reference))
        bright=cv2.dilate(np.maximum(ref-median(ref),0),np.ones((7,7),np.uint8))
        cutoff=cutoff+.28*bright
    hit=(np.isfinite(r)&(r-center>cutoff)).astype(np.float32)
    scale=min(1.,1000/max(h,w));nw=max(16,round(w*scale));nh=max(16,round(h*scale))
    hit_small=cv2.resize(hit,(nw,nh),interpolation=cv2.INTER_AREA) if (nw,nh)!=(w,h) else hit
    bw=np.uint8(hit_small>=.16)*255
    bw=cv2.morphologyEx(bw,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    minlen=max(30,int(.20*min(nh,nw)))
    lines=cv2.HoughLinesP(bw,1,np.pi/180,threshold=max(18,int(minlen*.25)),minLineLength=minlen,maxLineGap=max(6,int(.035*min(nh,nw))))
    mask=np.zeros((nh,nw),np.uint8);accepted=[]
    if lines is None:return np.zeros((h,w),bool),[]
    # Require sustained coverage and limit to a handful of distinct long lines.
    # Rank by length and merge overlapping candidate corridors.
    near=cv2.dilate(np.uint8(hit_small>=.16),np.ones((3,3),np.uint8))
    # OpenCV builds may return (N, 1, 4), (N, 4), or a single (4,) segment.
    # Normalize before sorting so each q is always four coordinates.
    segments=np.asarray(lines).reshape(-1,4)
    for x1,y1,x2,y2 in sorted(segments,key=lambda q:-math.hypot(int(q[2])-int(q[0]),int(q[3])-int(q[1])))[:80]:
        x1,y1,x2,y2=map(int,(x1,y1,x2,y2));length=math.hypot(x2-x1,y2-y1)
        n=max(2,int(length));xs=np.clip(np.rint(np.linspace(x1,x2,n)).astype(int),0,nw-1);ys=np.clip(np.rint(np.linspace(y1,y2,n)).astype(int),0,nh-1)
        coverage=float(np.mean(near[ys,xs]>0))
        # An actual narrow streak should have distinctly greater support along the
        # line than along parallel sidebands, not merely cross a dense cluster.
        dx=(x2-x1)/max(length,1.);dy=(y2-y1)/max(length,1.)
        side=[]
        for offset in (-7,-4,4,7):
            sx=np.rint(xs-dy*offset).astype(int);sy=np.rint(ys+dx*offset).astype(int)
            valid=(sx>=0)&(sx<nw)&(sy>=0)&(sy<nh)
            if valid.sum()>=n*.5:side.append(float(np.mean(near[sy[valid],sx[valid]]>0)))
        side_support=float(np.mean(side)) if side else 0.
        if coverage<.60 or coverage-side_support<.28 or side_support>.40 or np.mean(mask[ys,xs]>0)>.70:continue
        cv2.line(mask,(x1,y1),(x2,y2),255,thickness=5)
        accepted.append({'x1':round(x1*w/nw),'y1':round(y1*h/nh),'x2':round(x2*w/nw),'y2':round(y2*h/nh),'coverage':round(coverage,3)})
        if len(accepted)>=6:break
    if (nw,nh)!=(w,h):mask=cv2.resize(mask,(w,h),interpolation=cv2.INTER_NEAREST)
    return mask.astype(bool),accepted


def gradient_model(a):
    """Robust tile background surface: low-percentile samples suppress stars.
    The model may also remove real diffuse emission; only use for visual enhancement.
    """
    l=lum(a);h,w=l.shape
    ny=max(4,min(24,h//80));nx=max(4,min(24,w//80))
    yy=np.linspace(0,h,ny+1,dtype=int);xx=np.linspace(0,w,nx+1,dtype=int)
    grid=np.empty((ny,nx),np.float32)
    for i in range(ny):
        for j in range(nx):
            v=finite_sample(l[yy[i]:yy[i+1],xx[j]:xx[j+1]],30000)
            grid[i,j]=np.percentile(v,30) if v.size else np.nan
    # Fit a robust plane through cell centers, then model smooth residual curvature.
    # Keeping the plane separate avoids flattening the inferred gradient at the borders.
    gy,gx=np.meshgrid((yy[:-1]+yy[1:]-1)*.5/max(h-1,1),(xx[:-1]+xx[1:]-1)*.5/max(w-1,1),indexing='ij')
    X=np.stack([np.ones_like(gx),gx,gy],axis=-1);valid=np.isfinite(grid)
    if valid.sum()<3:return np.full((h,w),median(grid),np.float32)
    v=grid[valid].astype(np.float64);A=X[valid];coef=np.linalg.lstsq(A,v,rcond=None)[0]
    for _ in range(3):
        r=v-A@coef;ctr=np.median(r);sig=max(1.4826*np.median(np.abs(r-ctr)),1e-6)
        keep=np.abs(r-ctr)<=2.8*sig
        if keep.sum()<3:break
        coef=np.linalg.lstsq(A[keep],v[keep],rcond=None)[0]
    res=(grid-X@coef).astype(np.float32);res=fill_invalid(res)
    ctr=median(res);sig=max(mad(res),1e-6);res=np.clip(res,ctr-3*sig,ctr+3*sig)
    res=cv2.GaussianBlur(cv2.medianBlur(res,3),(0,0),.8)
    plane=(coef[0]+coef[1]*np.linspace(0,1,w,dtype=np.float32)[None,:]+coef[2]*np.linspace(0,1,h,dtype=np.float32)[:,None]).astype(np.float32)
    return plane+cv2.resize(res,(w,h),interpolation=cv2.INTER_CUBIC)

def correct_gradient(a):
    # Fit per-channel backgrounds; preserve each global background level and color balance.
    if a.ndim==2:
        bg=gradient_model(a);return a-bg+median(bg)
    return np.stack([correct_gradient(a[:,:,c]) for c in range(3)],axis=-1).astype(np.float32)


class NeuralDenoiser:
    """CPU ONNX inference using OpenCV's DNN backend; no PyTorch at runtime."""
    def __init__(self,path=None):
        self.net=cv2.dnn.readNetFromONNX(str(path or ROOT/'models'/'truesky_residual.onnx'))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    def predict(self,patch):
        self.net.setInput(np.ascontiguousarray(patch[None,None],dtype=np.float32))
        return self.net.forward()[0,0]
    def denoise(self,a,strength=.65,tile=256,progress=None):
        if strength<=0:return a.copy()
        l=lum(a);good=np.isfinite(l)
        bg=median(l);sig=noise_sigma(l)
        if not np.isfinite(sig) or sig<1e-6:return a.copy()
        # Operate in linear data units; input clipping only affects the model, not exported data.
        norm=np.clip(np.nan_to_num((l-bg)/sig,nan=0.,posinf=45.,neginf=-12.),-12,45).astype(np.float32)
        h,w=l.shape;delta=np.empty((h,w),np.float32);pad=8
        total=math.ceil(h/tile)*math.ceil(w/tile);i=0
        for y in range(0,h,tile):
            for x in range(0,w,tile):
                y1=min(y+tile,h);x1=min(x+tile,w)
                # Reflect only at actual image borders; overlap exceeds receptive-field radius.
                a0=max(0,y-pad);a1=min(h,y1+pad);b0=max(0,x-pad);b1=min(w,x1+pad)
                patch=norm[a0:a1,b0:b1]
                top=max(0,pad-y);left=max(0,pad-x);bottom=max(0,y1+pad-h);right=max(0,x1+pad-w)
                if top or left or bottom or right:patch=cv2.copyMakeBorder(patch,top,bottom,left,right,cv2.BORDER_REFLECT_101)
                pred=self.predict(patch)
                if pred.shape!=patch.shape or not np.isfinite(pred).all():raise RuntimeError('Bundled neural model returned an invalid tensor.')
                delta[y:y1,x:x1]=pred[pad:pad+y1-y,pad:pad+x1-x]
                i+=1
                if progress and (i%4==0 or i==total):progress(i/total)
        # Protect bright stellar cores and limit any correction. Color difference is unchanged.
        sm=cv2.GaussianBlur(norm,(0,0),1.)
        protect=np.clip(1.-np.maximum(sm-8.,0.)/35.,.12,1.)
        correction=np.clip(delta,-3.,3.)*np.float32(strength*sig)*protect
        correction[~good]=0
        return (a-correction if a.ndim==2 else a-correction[:,:,None]).astype(np.float32)


def single_trail_visual(a):
    """Optional single-exposure inpainting. Cannot recover the original hidden signal."""
    l=fill_invalid(lum(a));small=cv2.GaussianBlur(l,(0,0),2.5)
    mask,lines=line_candidates(l-small,threshold=6.)
    if not lines:return a.copy(),mask,lines
    m=np.uint8(mask)*255
    out=a.copy()
    if a.ndim==2:out=cv2.inpaint(fill_invalid(a),m,3,cv2.INPAINT_TELEA)
    else:
        for c in range(3):out[:,:,c]=cv2.inpaint(fill_invalid(a[:,:,c]),m,3,cv2.INPAINT_TELEA)
    out[~np.isfinite(a)]=np.nan
    return out,mask,lines


def choose_background(a):
    l=lum(a);h,w=l.shape
    side=max(12,min(96,h//5,w//5));best=None;bestscore=np.inf
    for y in np.linspace(int(h*.08),max(int(h*.08),int(h*.92)-side),8,dtype=int):
        for x in np.linspace(int(w*.08),max(int(w*.08),int(w*.92)-side),8,dtype=int):
            z=l[y:y+side,x:x+side];v=z[np.isfinite(z)]
            if v.size<.97*z.size:continue
            p10,p50,p95=np.percentile(v,[10,50,95]);score=float(p50+.9*(p95-p50)+.2*(p50-p10))
            if score<bestscore:bestscore=score;best=(int(y),int(x),int(side))
    return best

def roi_metrics(a,roi):
    if roi is None:return {'background_median':None,'background_rms':None}
    y,x,s=roi;z=lum(a)[y:y+s,x:x+s];v=z[np.isfinite(z)]
    if v.size<16:return {'background_median':None,'background_rms':None}
    # Detrend a plane within the same ROI, robustly reject bright outlier pixels.
    yy,xx=np.mgrid[:z.shape[0],:z.shape[1]];m=np.isfinite(z);X=np.column_stack((np.ones(m.sum()),xx[m],yy[m]));v=z[m].astype(np.float64)
    coef=np.linalg.lstsq(X,v,rcond=None)[0];r=v-X@coef
    for _ in range(2):
        med=np.median(r);sig=1.4826*np.median(np.abs(r-med));k=np.abs(r-med)<=3.5*max(sig,1e-8)
        if k.sum()<12:break
        coef=np.linalg.lstsq(X[k],v[k],rcond=None)[0];r=v-X@coef
    return {'background_median':float(np.median(v)),'background_rms':float(1.4826*np.median(np.abs(r-np.median(r))))}

def stars_for_metrics(a,maxstars=24):
    l=fill_invalid(lum(a));h,w=l.shape
    if min(h,w)<32:return []
    high=l-cv2.GaussianBlur(l,(0,0),5)
    sig=max(noise_sigma(l),1e-6);sm=cv2.GaussianBlur(high,(0,0),.85)
    peaks=(sm==cv2.dilate(sm,np.ones((9,9),np.uint8)))&(sm>7*sig)
    peaks[:14]=False;peaks[-14:]=False;peaks[:,:14]=False;peaks[:,-14:]=False
    ys,xs=np.where(peaks);vals=sm[ys,xs]
    # Avoid bright saturated cores and select moderately bright isolated candidates.
    if len(vals)>maxstars*3:
        cap=np.percentile(vals,90);keep=vals<=cap;ys,xs,vals=ys[keep],xs[keep],vals[keep]
    out=[]
    for i in np.argsort(vals)[::-1][:maxstars*4]:
        y,x=int(ys[i]),int(xs[i])
        if all((y-p[0])**2+(x-p[1])**2>22**2 for p in out):out.append((y,x))
        if len(out)>=maxstars:break
    return out

def aperture(a,stars):
    l=lum(a);yy,xx=np.mgrid[-10:11,-10:11];r2=xx*xx+yy*yy;ap=r2<=16;ann=(r2>=49)&(r2<=100)
    vals=[]
    for y,x in stars:
        z=l[y-10:y+11,x-10:x+11]
        if z.shape!=(21,21) or not np.isfinite(z[ap]).all() or np.isfinite(z[ann]).sum()<30:vals.append(float('nan'));continue
        vals.append(float(np.sum(z[ap]-np.nanmedian(z[ann]))))
    return np.asarray(vals,float),int(ap.sum())

def quality_metrics(reference,stack,corrected,enhanced):
    roi=choose_background(stack);stars=stars_for_metrics(stack)
    metrics={};fluxes={}
    for label,a in [('Calibrated first',reference),('Calibrated stack',stack),('Background-corrected',corrected),('Enhanced',enhanced)]:
        m=roi_metrics(a,roi);f,n=aperture(a,stars);fluxes[label]=f
        sig=m['background_rms'];good=f[np.isfinite(f)&(f>0)]
        m['aperture_snr_proxy']=float(np.median(good)/(math.sqrt(n)*sig)) if sig is not None and sig>1e-10 and good.size else None
        m['median_star_flux']=float(np.median(good)) if good.size else None
        metrics[label]=m
    baseline=fluxes['Background-corrected'];after=fluxes['Enhanced'];k=np.isfinite(baseline)&np.isfinite(after)&(baseline>0)
    drift=float(np.median(np.abs(after[k]-baseline[k])/baseline[k])*100) if k.any() else None
    return {'background_roi_y_x_size':roi,'stars_measured':len(stars),'measurements':metrics,'median_absolute_star_flux_change_percent':drift,'note':'Same background ROI; plane-detrended 1.4826 x MAD. Aperture SNR is a background-limited proxy (ignores shot noise, correlated pixels and gain). Not a calibrated scientific SNR. Star-flux comparison uses fixed positions and a local annulus.'}


def preview_levels(a):
    v=finite_sample(lum(a),400000)
    if not v.size:return 0.,1.
    lo,hi=np.percentile(v,[1,99.8]);return float(lo),float(max(hi,lo+1e-6))

def preview(a,levels=None,maxdim=1500):
    lo,hi=levels or preview_levels(a)
    x=np.clip(np.nan_to_num((a-lo)/(hi-lo),nan=0.),0,1)
    x=np.arcsinh(9*x)/np.arcsinh(9.)
    x=np.uint8(np.clip(x*255,0,255))
    h,w=x.shape[:2];r=min(1.,maxdim/max(h,w))
    if r<1:x=cv2.resize(x,(round(w*r),round(h*r)),interpolation=cv2.INTER_AREA)
    return x

def png_bytes(a,levels=None,full=True):
    p=preview(a,levels,maxdim=max(a.shape[:2]) if full else 1500)
    if p.ndim==3:p=cv2.cvtColor(p,cv2.COLOR_RGB2BGR)
    ok,buf=cv2.imencode('.png',p)
    if not ok:raise RuntimeError('PNG export failed.')
    return buf.tobytes()

def fits_bytes(a,header,report,enhanced=False):
    from astropy.io import fits
    h=header.copy() if isinstance(header,fits.Header) else fits.Header()
    # Do not inherit raw camera/Bayer, scaling, statistics, checksum, or misleading exposure totals.
    source_unit=str(h.get('BUNIT','relative'))
    for key in list(h.keys()):
        if key in {'SIMPLE','BITPIX','EXTEND','XTENSION','PCOUNT','GCOUNT','BSCALE','BZERO','BLANK','CHECKSUM','DATASUM','DATAMIN','DATAMAX','BAYERPAT','XBAYROFF','YBAYROFF','EXPTIME','EXPOSURE','DATE-AVG','MJD-AVG','IMAGETYP','BUNIT','CTYPE3','CRPIX3','CRVAL3','CDELT3','CUNIT3','CROTA3'} or key.startswith('NAXIS'):
            if key in h:del h[key]
    h['ORIGIN']='TrueSky AI V4';h['IMAGETYP']='ENHANCED' if enhanced else 'STACK';h['NCOMBINE']=report['frames_used'];h['STACKMTH']=report['options']['stack'];h['BUNIT']=source_unit if report['source_type']=='fits' else 'relative'
    h.add_history('TrueSky AI V4; see exported JSON processing report. Relative pixel values; verify calibration.')
    h.add_history('Mean/median stack in first-frame pixel coordinates; exposure metadata not summed.')
    if enhanced:h.add_history('VISUAL enhancement only: background modeling / neural denoising / possible inpainting.')
    if a.ndim==3:
        h['CTYPE3']='RGB';a=np.moveaxis(a,-1,0)
    b=io.BytesIO();fits.PrimaryHDU(np.asarray(a,dtype=np.float32),header=h).writeto(b,output_verify='silentfix');return b.getvalue()


def process(names,records,masters=(None,None,None),master_headers=({}, {}, {}),opt=None,progress=None):
    """Run once on a streaming iterator of (name, float32 array, header, source type).
    Aligned frames live in a temporary disk memmap, which is closed on Windows.
    """
    opt=opt or Options();progress=progress or (lambda f,t:None)
    n=len(names)
    if not 1<=n<=MAX_FRAMES:raise ValueError('Invalid frame count.')
    if opt.stack not in ('Median','Mean','Sigma-clipped mean'):raise ValueError('Invalid stack method.')
    iterator=iter(records)
    try:
        name,raw,head,kind=next(iterator);raw=validate_array(raw,name)
        shape=raw.shape;pattern=bayer_pattern(head) if raw.ndim==2 else ''
        notes=[];warnings_list=[]
        if any(a is not None for a in masters) and (kind!='fits' or raw.ndim!=2):raise ValueError('Use FITS masters only with matching 2-D raw FITS LIGHTs. Phone/DSLR rendered images are already processed.')
        b,d,fn,calnotes=scale_masters(raw,*masters,opt);notes+=calnotes
        if any(a is not None for a in masters):warnings_list.append('Verify master types, exposure, gain, temperature, units and whether dark/flat are bias corrected. Auto-scale is only a heuristic.')
        for label,mh in zip(('BIAS','DARK','FLAT'),master_headers):
            for key in ('GAIN','XBINNING','YBINNING','INSTRUME','OFFSET'):
                if key in mh and key in head and str(mh[key])!=str(head[key]):warnings_list.append(f'{label} {key} differs from first LIGHT: {mh[key]} vs {head[key]}')
            if label=='DARK' and 'CCD-TEMP' in mh and 'CCD-TEMP' in head:
                try:
                    if abs(float(mh['CCD-TEMP'])-float(head['CCD-TEMP']))>2: warnings_list.append('DARK temperature differs by more than 2 degrees C; verify matching calibration.')
                except (ValueError,TypeError):pass
            if label=='DARK' and 'EXPTIME' in mh and 'EXPTIME' in head:
                try:
                    if not math.isclose(float(mh['EXPTIME']),float(head['EXPTIME']),rel_tol=.01,abs_tol=.01):warnings_list.append('DARK exposure differs from LIGHT; dark is not exposure-scaled automatically.')
                except (TypeError,ValueError):pass
        if kind!='fits':warnings_list.append('Rendered photographs may be nonlinear/compressed; metrics are relative, not photometry. Native RAW is demosaiced by LibRaw if supported.')
        if kind=='fits' and pattern:notes.append(f'Bayer {pattern}: calibrated CFA before float bilinear demosaicing.')
        if not opt.align and n>1:warnings_list.append('Alignment disabled; stack requires pre-registered images.')
        if n<3 and opt.reject_trails:warnings_list.append('Temporal trail detection requires at least three usable exposures.')
        first=color_convert(raw,head,opt.color)
        ref=color_convert(calibrate(raw,b,d,fn,opt),head,opt.color)
        ref=validate_array(ref,'Calibrated reference');first=validate_array(first,'First preview')
        del raw
        ref_view=reg_view(ref) if opt.align and n>1 else None
        frame_noise=[noise_sigma(ref)];rows=[{'frame':name,'dx':0.,'dy':0.,'response':1.,'rotation_deg':0.,'status':'Used (reference)'}]
        signatures={key:{str(head.get(key,'?'))} for key in ('EXPTIME','GAIN','OFFSET','XBINNING','YBINNING','INSTRUME','BAYERPAT')}
        required=n*ref.nbytes
        progress(.02,'Preparing temporary disk-backed frame store')
        with tempfile.TemporaryDirectory(prefix='truesky_v4_',dir=opt.temp_dir) as tmp:
            free=shutil.disk_usage(tmp).free
            if free<required+256*1024**2:
                raise ValueError(f'Need {(required+256*1024**2)/1024**3:.2f} GiB free on the temporary disk. Choose monochrome mode for lower disk use or free disk space.')
            cube=np.memmap(str(Path(tmp)/'frames.dat'),mode='w+',dtype=np.float32,shape=(n,*ref.shape));used=1
            try:
                cube[0]=ref
                for i,(nm,a,h,k) in enumerate(iterator,start=1):
                    if i>=n:raise ValueError('More frames than listed.')
                    if a.shape!=shape or k!=kind:raise ValueError(f'{nm}: all LIGHT frames must share dimensions and source type.')
                    if kind=='fits' and bayer_pattern(h)!=pattern:raise ValueError(f'{nm}: CFA pattern differs from reference.')
                    for key in signatures:signatures[key].add(str(h.get(key,'?')))
                    a=color_convert(calibrate(a,b,d,fn,opt),h,opt.color)
                    if a.shape!=ref.shape:raise ValueError(f'{nm}: processed image shape differs.')
                    if opt.align:a,r=align_to(ref_view,a,opt.rotation)
                    else:r={'dx':0.,'dy':0.,'response':1.,'rotation_deg':0.,'status':'Used'}
                    r['frame']=nm;rows.append(r)
                    if a is not None:
                        cube[used]=a;used+=1;frame_noise.append(noise_sigma(a))
                    progress(.05+.40*(i+1)/n,f'Calibrated/registered {i+1}/{n} frames ({used} usable)')
                    del a
                if len(rows)!=n:raise ValueError('Fewer frames than listed.')
                if used<n:warnings_list.append(f'{n-used} frame(s) skipped due to unreliable registration; inspect registration table.')
                if used==1 and n>1:warnings_list.append('Only the reference frame registered; no actual multi-frame stack.')
                cube.flush()
                trail_rows=[];mask_union=None;masked_pixels=0
                floor=float(np.median(frame_noise))
                if opt.reject_trails and used>=3:
                    progress(.46,'Building robust reference for transient trail detection')
                    baseline,_=stack_tiles(cube[:used],'Median',progress=lambda f:progress(.46+.12*f,'Building median reference'))
                    mask_union=np.zeros(ref.shape[:2],bool)
                    baseline_lum=lum(baseline)
                    used_names=[rr['frame'] for rr in rows if rr['status'].startswith('Used')]
                    for j in range(used):
                        r=lum(cube[j])-baseline_lum
                        mask,lines=line_candidates(r,reference=baseline_lum)
                        if lines:
                            cube[j][mask]=np.nan;mask_union|=mask;masked_pixels+=int(mask.sum())
                            for line in lines:trail_rows.append({'frame':used_names[j],**line})
                        progress(.58+.12*(j+1)/used,f'Checking transient line candidates {j+1}/{used}')
                    del r,mask,baseline_lum
                    cube.flush()
                else:baseline=None
                progress(.71,'Combining frames in bounded row blocks')
                stack,stackinfo=stack_tiles(cube[:used],opt.stack,opt.sigma,floor,lambda f:progress(.71+.12*f,'Stacking row blocks'))
                if baseline is not None:
                    missing=~np.isfinite(stack)&np.isfinite(baseline)
                    if missing.any():stack[missing]=baseline[missing];warnings_list.append('Some fully masked samples fell back to the preliminary median.')
                    del baseline,missing
            finally:
                cube._mmap.close();del cube
        for key,vals in signatures.items():
            if len(vals)>1:warnings_list.append(f'LIGHT headers differ in {key}: '+', '.join(sorted(vals)[:8]))
        if opt.stack=='Mean' and not opt.reject_trails:warnings_list.append('Plain mean stacking does not reject transient outliers.')
        progress(.84,'Measuring and correcting broad sky gradient')
        corrected=correct_gradient(stack) if opt.gradient else stack
        if opt.gradient:warnings_list.append('Gradient correction can remove real diffuse astronomical emission. Unenhanced calibrated stack is exported separately.')
        visual=corrected
        if used==1 and opt.single_trail:
            visual,mask_union,lines=single_trail_visual(corrected)
            trail_rows=[{'frame':name,**l} for l in lines];masked_pixels=int(mask_union.sum())
            if lines:warnings_list.append('Single-image trail inpainting is cosmetic; hidden star/sky signal is not recovered.')
        if opt.ai_strength>0:
            progress(.86,'Running bundled trained CNN on overlapping tiles')
            enhanced=NeuralDenoiser().denoise(visual,opt.ai_strength,progress=lambda f:progress(.86+.10*f,'AI denoising tiles'))
            warnings_list.append('CNN was trained on simulated data only. Enhanced output is for visual use, not photometry; inspect faint stars.')
        else:enhanced=visual
        progress(.97,'Measuring matched sky region and star apertures')
        q=quality_metrics(ref,stack,corrected,enhanced)
        report={'version':'4.0','source_type':kind,'frames_found':n,'frames_used':used,'shape':list(stack.shape),'disk_cube_bytes':required,'options':asdict(opt),'calibration':notes,'warnings':warnings_list,'registration':rows,'trail_candidates':trail_rows,'trail_masked_frame_pixels':masked_pixels,'stacking':stackinfo,'quality':q,'model':'Bundled 4-layer residual CNN trained on synthetic astronomy patches' if opt.ai_strength>0 else 'Off'}
        progress(1.,'Processing complete')
        return Result(first,ref,stack,corrected,enhanced,head,report,mask_union)
    finally:
        if hasattr(iterator,'close'):iterator.close()
