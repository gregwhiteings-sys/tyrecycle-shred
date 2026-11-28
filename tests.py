import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import numpy as np,cv2
from engine import analyse,ruler_scale,perspective,baseline
rect=np.array([[10,10],[110,10],[110,60],[10,60]],np.float32)
r,s=analyse([rect],(200,200,3),(.5,.5),(45,55));assert r[0]['state']=='in range' and abs(r[0]['length_mm']-50)<.01 and abs(r[0]['width_mm']-25)<.01
r,s=analyse([rect],(200,200,3),None);assert r[0]['length_mm'] is None and s['in range'] is None
r,s=analyse([rect],(200,200,3),(.4,.4),(45,55));assert r[0]['state']=='undersize'
r,s=analyse([rect],(200,200,3),(.6,.6),(45,55));assert r[0]['state']=='oversize'
edge=rect-[10,10];r,s=analyse([edge],(200,200,3),(.5,.5));assert s['count']==0 and s['edge_excluded']==1
assert ruler_scale([(0,0),(200,0)],100)==.5
try:ruler_scale([(0,0),(0,0)],100);raise AssertionError('invalid ruler accepted')
except ValueError:pass
image=np.full((250,300,3),255,np.uint8);cv2.rectangle(image,(50,50),(150,100),(0,0,0),-1)
assert len(baseline(image))==1
warped,sx,sy=perspective(image,[(10,10),(290,10),(290,240),(10,240)],1000,1000);assert warped.shape[:2]==(1000,1000) and abs(sx-1000/999)<1e-8
try:perspective(image,[(10,10),(290,240),(290,10),(10,240)],1000,1000);raise AssertionError('crossing corners accepted')
except ValueError:pass
from PyQt5.QtWidgets import QApplication
from app import Window
app=QApplication([]);w=Window();w.set_image(image,'test');w.whole();w.area_image=image.copy();w.polys=baseline(image);w.scale=(.5,.5);w.update_results();assert w.result['count']==1 and w.result['in range']==1
w.reviewed.setChecked(True);w.set_image(image,'new capture');assert w.scale is None and w.annotated is None and not w.reviewed.isChecked()
from types import SimpleNamespace
w.roi=(10,10,100,100);w.worker=SimpleNamespace(isRunning=lambda:True);w.whole();assert w.roi==(10,10,100,100)
w.scale=(.5,.5);w.clear_scale();assert w.scale==(.5,.5);w.worker=None
w.close();app.processEvents()
print('PASS calibrated dimensions, exact grade limits, no invented mm, edge exclusion, invalid geometry, baseline segmentation and GUI calibration reset')
