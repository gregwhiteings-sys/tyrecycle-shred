"""Image-plane segmentation and calibrated geometry; no invented scale."""
import cv2,numpy as np

def perspective(image,points,width_mm,height_mm):
    p=np.asarray(points,np.float32)
    if p.shape!=(4,2) or not np.isfinite(p).all():raise ValueError('Select four page corners: top-left, top-right, bottom-right, bottom-left.')
    if not cv2.isContourConvex(p.astype(np.int32)) or abs(cv2.contourArea(p))<100:raise ValueError('Corners must form a non-crossing rectangle in the instructed order.')
    if width_mm<=0 or height_mm<=0:raise ValueError('Enter the actual physical sheet dimensions.')
    density=min(1.,1600/max(width_mm,height_mm));w=max(2,round(width_mm*density));h=max(2,round(height_mm*density))
    dst=np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]],np.float32)
    matrix=cv2.getPerspectiveTransform(p,dst)
    return cv2.warpPerspective(image,matrix,(w,h)),width_mm/(w-1),height_mm/(h-1)

def ruler_scale(points,distance_mm):
    p=np.asarray(points,float)
    if p.shape!=(2,2) or distance_mm<=0:raise ValueError('Select two ruler tick marks and enter their distance in mm.')
    px=float(np.linalg.norm(p[1]-p[0]))
    if px<10:raise ValueError('Choose more widely separated ruler markings for a reliable scale.')
    return distance_mm/px

def feret(poly,sx=1.,sy=1.):
    pts=np.asarray(poly,np.float32).reshape(-1,2)*[sx,sy]
    hull=cv2.convexHull(pts.astype(np.float32)).reshape(-1,2)
    if len(hull)<3:raise ValueError('A piece needs at least three outline points.')
    distances=((hull[:,None]-hull[None,:])**2).sum(2);a,b=np.unravel_index(np.argmax(distances),distances.shape)
    length=float(np.sqrt(distances[a,b]));axis=(hull[b]-hull[a])/max(length,1e-9);normal=np.array([-axis[1],axis[0]])
    projections=hull@normal;width=float(projections.max()-projections.min())
    return length,width,float(cv2.contourArea(pts.astype(np.float32)))

def baseline(image,threshold=150,min_area=50):
    g=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY);m=(g<threshold).astype(np.uint8)*255
    m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    cs,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    return [cv2.approxPolyDP(c,.7,True).reshape(-1,2) for c in cs if cv2.contourArea(c)>=min_area]

def analyse(polys,shape,scale=None,limits=(45,55),exclude_edges=True):
    h,w=shape[:2];rows=[]
    for poly in polys:
        p=np.asarray(poly,np.float32).reshape(-1,2)
        if len(p)<3 or cv2.contourArea(p)<1:continue
        edge=bool(p[:,0].min()<=1 or p[:,1].min()<=1 or p[:,0].max()>=w-2 or p[:,1].max()>=h-2)
        scaled=p*np.array(scale or (1.,1.));rect=cv2.minAreaRect(scaled.astype(np.float32));length,width=sorted(rect[1],reverse=True);area=float(cv2.contourArea(scaled.astype(np.float32)))
        state='edge excluded' if edge and exclude_edges else 'uncalibrated' if scale is None else 'undersize' if length<limits[0] else 'oversize' if length>limits[1] else 'in range'
        rows.append(dict(id=len(rows)+1,poly=p.tolist(),length_mm=length if scale else None,width_mm=width if scale else None,area_mm2=area if scale else None,edge=edge,state=state,included=not(edge and exclude_edges)))
    lengths=[r['length_mm'] for r in rows if r['included'] and r['length_mm'] is not None];included=[r for r in rows if r['included']]
    summary=dict(count=len(included),edge_excluded=sum(not r['included'] for r in rows),calibrated=scale is not None,
        smallest_mm=min(lengths) if lengths else None,largest_mm=max(lengths) if lengths else None,average_mm=float(np.mean(lengths)) if lengths else None)
    for state in ('undersize','in range','oversize'):summary[state]=sum(r['state']==state for r in included) if scale else None
    summary['percent_in_range']=100*summary['in range']/len(included) if scale and included else None
    return rows,summary

COLORS={'in range':(70,220,80),'undersize':(0,190,255),'oversize':(70,70,255),'uncalibrated':(255,220,0),'edge excluded':(130,130,130)}
def render(image,rows):
    out=image.copy()
    for r in rows:
        c=np.asarray(r['poly'],np.int32).reshape(-1,1,2);color=COLORS[r['state']]
        if r['included']:
            overlay=out.copy();cv2.fillPoly(overlay,[c],color);cv2.addWeighted(overlay,.22,out,.78,0,out)
        cv2.polylines(out,[c],True,color,3);x,y,w,h=cv2.boundingRect(c)
        cv2.rectangle(out,(x,y),(x+w,y+h),color,1)
        text=f"{r['id']}: {r['length_mm']:.1f} mm" if r['length_mm'] is not None else f"{r['id']}"
        cv2.putText(out,text,(x,max(12,y-3)),cv2.FONT_HERSHEY_SIMPLEX,.40,(0,0,0),3,cv2.LINE_AA)
        cv2.putText(out,text,(x,max(12,y-3)),cv2.FONT_HERSHEY_SIMPLEX,.40,color,1,cv2.LINE_AA)
    return out
