import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from pathlib import Path
import cv2
from PyQt5.QtWidgets import QApplication
from app import Window,SegmentThread
app=QApplication([]);w=Window();w.auto.setChecked(False)
for name,low,high in [('E_real.jpg',130,180),('G_real.jpg',25,42)]:
    im=cv2.imread(str(Path('testdata')/name));assert im is not None
    w.set_image(im,name);w.area_image=im.copy();errors=[]
    worker=SegmentThread(im,w.model_path,.4,150,50);worker.ready.connect(w.received);worker.failed.connect(errors.append);worker.run()
    assert not errors,errors
    assert low<=w.result['count']<=high,(name,w.result)
    assert w.scale is None and str(w.result['count']) in w.count_label.text()
    assert w.table.rowCount()==len(w.rows)
    print(name,'segmented pieces:',w.result['count'])
w.close();print('PASS real segmentation and displayed counts without calibration')
