import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import cv2,numpy as np
from auto_ruler import fit_markings,automatic_ruler,ruler_edges

def records(unit='cm',positions=None):
    xs=positions or [100,180,260,340,420]
    out=[([[x-8,80],[x+8,80],[x+8,100],[x-8,100]],str(i),.99) for i,x in enumerate(xs)]
    if unit:out.append(([[460,80],[490,80],[490,100],[460,100]],unit,.99))
    return out

assert abs(fit_markings(records(),(300,600,3))['mm_per_pixel']-.125)<1e-8
assert abs(fit_markings(records('mm'),(300,600,3))['mm_per_pixel']-.0125)<1e-8
assert fit_markings(records(None),(300,600,3)) is None
assert fit_markings(records(positions=[100,180,260,370,480]),(300,600,3)) is None
im=np.full((300,600,3),255,np.uint8)
for x in range(100,421,8):cv2.line(im,(x,40),(x,60),(0,0,0),2)
cv2.line(im,(80,40),(450,40),(0,0,0),2)
candidate=fit_markings(records(),im.shape)
assert ruler_edges(im,candidate)
assert not ruler_edges(np.full_like(im,255),candidate)
fake=lambda image:(records(),None)
assert automatic_ruler(im,engine=fake) is not None
assert automatic_ruler(np.full_like(im,255),engine=fake) is None

# Real offline OCR instantiation/inference must work with packaged dependencies.
from rapidocr_onnxruntime import RapidOCR
ocr=RapidOCR()
assert automatic_ruler(np.full_like(im,255),engine=ocr) is None
real=im.copy()
for i,x in enumerate([100,180,260,340,420]):
    cv2.putText(real,str(i),(x-9,105),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,0,0),2,cv2.LINE_AA)
cv2.putText(real,'cm',(460,105),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,0,0),2,cv2.LINE_AA)
observed,_=ocr(real);print('Synthetic ruler OCR:',observed,flush=True)
reading=automatic_ruler(real,engine=ocr);print('Synthetic ruler calibration:',reading,flush=True)
assert reading is not None and abs(reading['mm_per_pixel']-.125)<.01

from PyQt5.QtWidgets import QApplication
from app import Window
app=QApplication([]);w=Window();w.auto.setChecked(False);w.auto_scale.setChecked(False)
w.set_image(im,'first');w.area_image=im.copy();w.polys=[np.array([[20,150],[100,150],[100,180],[20,180]],np.float32)]
w.update_results();count=w.result['count'];revision=w.photo_revision;scale_revision=w.scale_revision
w.ruler_received(candidate,'',revision,scale_revision)
assert np.allclose(w.scale,(.125,.125),rtol=0,atol=1e-8) and w.result['count']==count
assert abs(w.rows[0]['length_mm']-10)<.01
w.clear_scale();w.ruler_received(candidate,'',revision,scale_revision);assert w.scale is None
w.set_image(im,'second');w.ruler_received(candidate,'',revision,scale_revision);assert w.scale is None
w.ruler_received(None,'Unreadable ruler',w.photo_revision,w.scale_revision)
assert w.scale is None and 'Unreadable' in w.auto_scale_status.text()
w.close()
print('PASS ruler units, spacing, tick/edge evidence, no-ruler rejection, offline OCR, scale application and stale/manual override protection')
