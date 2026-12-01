import os,time,hashlib
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from pathlib import Path
import cv2
from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore import QEventLoop,QTimer
from app import Window
app=QApplication([]);w=Window();w.auto_scale.setChecked(False);errors=[]
w.failed=lambda message:errors.append(message)
assert abs(w.conf.value()-.15)<1e-9, 'Ruler V3 confidence must load automatically'
assert hashlib.sha256(Path(w.model_path).read_bytes()).hexdigest()=='68f3acf1abd53c79bc0da82864697b2833e5d92a9a09940335259ec58450ea4c'
assert 'Ruler V3' in w.model_label.text()
for name,low,high in [('E_real.jpg',130,180),('G_real.jpg',25,42)]:
    im=cv2.imread(str(Path('testdata')/name));assert im is not None
    w.set_image(im,name) # Real automatic GUI -> worker -> received -> rendered count.
    loop=QEventLoop();poll=QTimer();poll.setInterval(50)
    def check():
        if errors or (w.worker is not None and not w.worker.isRunning()):loop.quit()
    poll.timeout.connect(check);poll.start();QTimer.singleShot(60000,loop.quit);loop.exec_();poll.stop();app.processEvents()
    assert not errors,errors
    assert w.worker is not None and not w.worker.isRunning(),'Automatic detection did not finish'
    assert low<=w.result['count']<=high,(name,w.result)
    assert w.scale is None and str(w.result['count']) in w.count_label.text()
    assert w.annotated is not None and w.table.rowCount()==len(w.rows)
    print(name,'automatic segmented count:',w.result['count'])
w.close();print('PASS real automatic GUI segmentation and displayed counts without calibration')
