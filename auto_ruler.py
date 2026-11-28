"""Read a metric ruler; never infer units from number spacing alone."""
import re
import cv2
import numpy as np

def fit_markings(records, shape):
    """Require >=4 aligned, distinct, monotonic numeric marks plus nearby units."""
    nums=[];units=[]
    for box,text,score in records or []:
        if float(score)<.9:continue
        p=np.asarray(box,float);center=p.mean(0);height=max(8,float(np.ptp(p[:,1])))
        text=str(text).strip().lower()
        if text in ('cm','mm'):units.append((center,text))
        if re.fullmatch(r'\d{1,3}',text):
            nums.append((center,float(text),height))
    candidates=[]
    for point,value,height in nums:
        group=sorted([n for n in nums if abs(n[0][1]-point[1])<height*.8],key=lambda n:n[0][0])
        if len(group)<4:continue
        x=np.array([n[0][0] for n in group]);v=np.array([n[1] for n in group])
        if len(set(v))!=len(v) or x[-1]-x[0]<100:continue
        dv=np.diff(v)
        if not (np.all(dv>0) or np.all(dv<0)):continue
        slope,offset=np.polyfit(v,x,1)
        if abs(slope)<2:continue
        steps=np.abs(np.diff(x)/dv)
        if np.ptp(steps)/np.median(steps)>.05:continue
        residual=float(np.max(np.abs(x-(slope*v+offset))))
        if residual>max(2.,abs(slope)*.04):continue
        nearby={unit for pos,unit in units if x[0]-height*5<=pos[0]<=x[-1]+height*5 and abs(pos[1]-point[1])<height*4}
        if len(nearby)!=1:continue
        unit=next(iter(nearby));mm=10. if unit=='cm' else 1.
        scale=mm/abs(slope)
        if not .005<=scale<=10:continue
        candidates.append(dict(mm_per_pixel=float(scale),unit=unit,marks=len(group),
                               residual_px=residual,numbers=v.tolist(),band=[float(x[0]),float(point[1]),float(x[-1]),float(height)]))
    if not candidates:return None
    scales=np.array([c['mm_per_pixel'] for c in candidates])
    if scales.max()/scales.min()>1.05:return None
    return max(candidates,key=lambda c:c['marks'])

def ruler_edges(image, candidate):
    x0,y,x1,height=candidate['band']
    h,w=image.shape[:2]
    left=max(0,int(x0-height*2));right=min(w,int(x1+height*2))
    top=max(0,int(y-height*4));bottom=min(h,int(y+height*4))
    crop=image[top:bottom,left:right]
    if crop.size==0:return False
    gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
    lines=cv2.HoughLinesP(cv2.Canny(gray,60,160),1,np.pi/180,25,
                          minLineLength=max(10,int(height*.5)),maxLineGap=3)
    if lines is None:return False
    long_edge=False;ticks=[]
    for xa,ya,xb,yb in lines[:,0]:
        if abs(yb-ya)<3 and abs(xb-xa)>(x1-x0)*.75:long_edge=True
        if abs(xb-xa)<3 and height*.5<abs(yb-ya)<height*4:
            xpos=(xa+xb)/2
            if all(abs(xpos-t)>3 for t in ticks):ticks.append(xpos)
    return long_edge and len(ticks)>=5

def automatic_ruler(image, engine=None):
    """Offline OCR at four right-angle rotations. Ambiguous images return no scale."""
    if engine is None:
        from rapidocr_onnxruntime import RapidOCR
        engine=RapidOCR()
    ratio=min(1.,2200/max(image.shape[:2]))
    im=cv2.resize(image,None,fx=ratio,fy=ratio) if ratio<1 else image
    found=[]
    for k in range(4):
        rotated=np.ascontiguousarray(np.rot90(im,k))
        records,_=engine(rotated)
        candidate=fit_markings(records,rotated.shape)
        if candidate and ruler_edges(rotated,candidate):
            candidate['mm_per_pixel']*=ratio
            found.append(candidate)
    if not found:return None
    scales=[c['mm_per_pixel'] for c in found]
    if max(scales)/min(scales)>1.05:return None
    return max(found,key=lambda c:c['marks'])
