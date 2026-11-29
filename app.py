import sys,json,csv,html,base64,io,hashlib
from datetime import datetime
from pathlib import Path
import cv2,numpy as np
from PyQt5.QtCore import Qt,QTimer,QThread,pyqtSignal
from PyQt5.QtGui import QImage,QPixmap,QPainter
from PyQt5.QtWidgets import *
from engine import baseline,analyse,render,ruler_scale,perspective

def bundled_model():
    base=Path(getattr(sys, '_MEIPASS', Path(__file__).resolve().parent))
    from model_bundle import ensure_model
    path=ensure_model(base/'models')
    return str(path) if path.is_file() else ''

def model_settings(path):
    try:
        info=json.loads(Path(path).with_name('model_info.json').read_text())
        confidence=float(info.get('default_confidence',.4))
        if not .01 <= confidence <= .99: raise ValueError('Invalid confidence')
        return info.get('model_name',Path(path).name),confidence
    except (OSError,ValueError,TypeError):
        return Path(path).name,.4

class Canvas(QGraphicsView):
    clicked=pyqtSignal(float,float)
    def __init__(self):
        super().__init__();self.scene_=QGraphicsScene();self.setScene(self.scene_);self.setRenderHint(QPainter.SmoothPixmapTransform);self.setDragMode(self.ScrollHandDrag);self.setMinimumSize(480,400)
    def display(self,bgr,fit=False):
        rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);h,w=rgb.shape[:2];q=QImage(rgb.data,w,h,rgb.strides[0],QImage.Format_RGB888).copy()
        self.scene_.clear();self.scene_.addPixmap(QPixmap.fromImage(q));self.scene_.setSceneRect(0,0,w,h)
        if fit:self.fitInView(self.scene_.sceneRect(),Qt.KeepAspectRatio)
    def mousePressEvent(self,e):
        p=self.mapToScene(e.pos());self.clicked.emit(p.x(),p.y());super().mousePressEvent(e)
    def wheelEvent(self,e):self.scale(1.2 if e.angleDelta().y()>0 else 1/1.2,1.2 if e.angleDelta().y()>0 else 1/1.2)

class SegmentThread(QThread):
    ready=pyqtSignal(object,str);failed=pyqtSignal(str)
    def __init__(self,image,model_path,confidence,threshold,min_area):
        super().__init__();self.image=image;self.path=model_path;self.conf=confidence;self.threshold=threshold;self.min_area=min_area
    def run(self):
        try:
            if self.path:
                from ultralytics import YOLO
                model=YOLO(self.path,task='segment');size=1024
                if self.path.lower().endswith('.onnx'):
                    import onnxruntime as ort
                    session=ort.InferenceSession(self.path,providers=['CPUExecutionProvider']);shape=session.get_inputs()[0].shape
                    if len(shape)==4 and all(isinstance(v,int) and v>0 for v in shape[2:]):size=tuple(shape[2:])
                    del session
                r=model.predict(self.image,imgsz=size,conf=self.conf,iou=.5,batch=1,max_det=1000,retina_masks=True,device='cpu',verbose=False)[0]
                if r.masks is None:polys=[]
                else:polys=[p.astype(np.float32) for p in r.masks.xy if len(p)>=3]
                self.ready.emit(polys,'Trained segmentation model: '+model_settings(self.path)[0])
            else:self.ready.emit(baseline(self.image,self.threshold,self.min_area),'Threshold preview — no trained AI model loaded')
        except Exception as ex:self.failed.emit(str(ex))

class RulerThread(QThread):
    ready=pyqtSignal(object,str)
    def __init__(self,image):
        super().__init__();self.image=image.copy()
    def run(self):
        try:
            from auto_ruler import automatic_ruler
            result=automatic_ruler(self.image)
            self.ready.emit(result,'' if result else 'Ruler markings or units unclear. Use two ruler taps to add sizes.')
        except Exception as error:
            self.ready.emit(None,'Automatic ruler unavailable. Use two ruler taps. '+str(error))

class Window(QMainWindow):
    def __init__(self):
        super().__init__();self.setWindowTitle('TyreShred Lab — product sample trial');self.resize(1366,880)
        self.auto_checked_revision=-1;self.ruler_worker=None;self.photo_revision=0;self.scale_revision=0;self.auto_scale_info=None
        self.image=None;self.area_image=None;self.annotated=None;self.scale=None;self.roi=None;self.mode=None;self.points=[];self.polys=[];self.worker=None;self.capture=None;self.model_path=bundled_model();self.engine_name='';self.source_name='';self.calibration='Not calibrated';self.analysis_fingerprint=None
        self.setStyleSheet('QWidget{background:#11151b;color:#edf3f8;font:13px "Segoe UI";} QPushButton,QComboBox,QSpinBox,QDoubleSpinBox{background:#252e38;border:1px solid #82919e;padding:7px;border-radius:5px;} QPushButton:disabled{color:#77818b;} QLabel#heading{font-size:22px;font-weight:800;} QTableWidget{background:#171e26;gridline-color:#45515e;}')
        host=QWidget();self.setCentralWidget(host);outer=QVBoxLayout(host);title=QLabel('TYRESHRED LAB  |  Product sample testing');title.setObjectName('heading');outer.addWidget(title)
        first=QHBoxLayout();outer.addLayout(first)
        for name,fn in [('Open photo',self.open_photo),('Try sample photo',self.open_sample),('Live camera',self.open_camera),('Capture frame',self.freeze_camera)]:self.button(first,name,fn)
        self.camera_index=QSpinBox();self.camera_index.setRange(0,20);first.addWidget(QLabel('Camera'));first.addWidget(self.camera_index)
        self.model_label=QLabel('AI ready — '+model_settings(self.model_path)[0]+' loaded automatically' if self.model_path else 'Threshold preview — no trained AI model loaded');outer.addWidget(self.model_label)
        split=QSplitter();outer.addWidget(split,1);self.canvas=Canvas();self.canvas.clicked.connect(self.tap);split.addWidget(self.canvas)
        side=QWidget();sl=QVBoxLayout(side);side_scroll=QScrollArea();side_scroll.setWidgetResizable(True);side_scroll.setMinimumWidth(430);side_scroll.setWidget(side);split.addWidget(side_scroll);split.setSizes([900,450])
        self.count_label=QLabel('PIECES ON SHEET: —');self.count_label.setStyleSheet('font-size:26px;font-weight:800;color:#42d9ed;padding:12px;');self.count_label.setWordWrap(True);sl.addWidget(self.count_label)
        sl.addWidget(QLabel('Product (only needed for size grading)'))
        f=QHBoxLayout();self.grade=QComboBox();self.grade.addItems(['35 mm','50 mm','150 mm']);self.grade.setCurrentIndex(1);f.addWidget(self.grade)
        self.low=QDoubleSpinBox();self.high=QDoubleSpinBox()
        for w,v in [(self.low,45),(self.high,55)]:w.setRange(0,10000);w.setValue(v);w.setDecimals(1);f.addWidget(w)
        sl.addLayout(f);self.grade.currentTextChanged.connect(self.change_grade);self.low.valueChanged.connect(self.invalidate);self.high.valueChanged.connect(self.invalidate)
        main_sl=sl;self.measure_toggle=QCheckBox('Add measurements in mm (optional)');main_sl.addWidget(self.measure_toggle);self.measure_panel=QWidget();sl=QVBoxLayout(self.measure_panel);main_sl.addWidget(self.measure_panel);self.measure_panel.hide();self.measure_toggle.toggled.connect(self.measure_panel.setVisible)
        self.guide=QLabel('2  Choose a scale method. Ruler: enter the distance between two ticks, then tap them. Known sheet: enter its actual dimensions and tap four corners.');self.guide.setWordWrap(True);sl.addWidget(self.guide)
        f=QHBoxLayout();self.ruler_mm=QDoubleSpinBox();self.ruler_mm.setRange(.1,5000);self.ruler_mm.setValue(100);self.ruler_mm.setSuffix(' mm between taps');f.addWidget(self.ruler_mm);self.button(f,'Tap ruler twice',lambda:self.start('ruler'));sl.addLayout(f)
        f=QHBoxLayout();self.sheet_w=QDoubleSpinBox();self.sheet_h=QDoubleSpinBox()
        for w in [self.sheet_w,self.sheet_h]:w.setRange(10,3000);w.setValue(1000);w.setSuffix(' mm');f.addWidget(w)
        sl.addLayout(f);f=QHBoxLayout();self.button(f,'Tap 4 sheet corners',lambda:self.start('sheet'));self.button(f,'Clear scale',self.clear_scale);sl.addLayout(f)
        self.scale_label=QLabel('No scale: counting only. No millimetres will be invented.');self.scale_label.setWordWrap(True);sl.addWidget(self.scale_label)
        sl=main_sl
        self.auto_scale=QCheckBox('Read ruler automatically');self.auto_scale.setChecked(True);sl.addWidget(self.auto_scale)
        self.auto_scale_status=QLabel('Automatic ruler: ready');self.auto_scale_status.setWordWrap(True);sl.addWidget(self.auto_scale_status)
        sl.addWidget(QLabel('Optional: restrict the count to part of the photo'))
        f=QHBoxLayout();self.button(f,'Tap 2 area corners',lambda:self.start('area'));self.button(f,'Use whole photo',self.whole);sl.addLayout(f)
        options_toggle=QCheckBox('Advanced detection settings');sl.addWidget(options_toggle);options=QWidget();options_layout=sl;sl=QVBoxLayout(options);options_layout.addWidget(options);options.hide();options_toggle.toggled.connect(options.setVisible)
        load_row=QHBoxLayout();self.button(load_row,'Change trained model',self.load_model);self.button(load_row,'Use previous pilot',self.use_previous_model);sl.addLayout(load_row)
        self.edge=QCheckBox('Exclude pieces cut by area boundary');self.edge.setChecked(False);self.edge.toggled.connect(self.invalidate);sl.addWidget(self.edge)
        f=QHBoxLayout();self.conf=QDoubleSpinBox();self.conf.setRange(.01,.99);self.conf.setSingleStep(.05);self.conf.setValue(model_settings(self.model_path)[1]);f.addWidget(QLabel('AI confidence'));f.addWidget(self.conf);sl.addLayout(f)
        f=QHBoxLayout();self.threshold=QSpinBox();self.threshold.setRange(1,254);self.threshold.setValue(150);self.minarea=QSpinBox();self.minarea.setRange(1,10000);self.minarea.setValue(50);f.addWidget(QLabel('Preview dark threshold / min pixels'));f.addWidget(self.threshold);f.addWidget(self.minarea);sl.addLayout(f)
        self.auto=QCheckBox('Detect and count automatically');self.auto.setChecked(True);sl.addWidget(self.auto)
        sl=options_layout
        f=QHBoxLayout();self.run_button=self.button(f,'Detect and count pieces',self.run);self.button(f,'Fit image',lambda:self.canvas.fitInView(self.canvas.scene_.sceneRect(),Qt.KeepAspectRatio));sl.addLayout(f)
        self.summary=QLabel('Open a photo or capture a camera frame.');self.summary.setWordWrap(True);sl.addWidget(self.summary)
        self.table=QTableWidget(0,4);self.table.setHorizontalHeaderLabels(['Piece','Length mm','Width mm','Check']);self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch);self.table.setSelectionBehavior(QAbstractItemView.SelectRows);self.table.setEditTriggers(QAbstractItemView.NoEditTriggers);sl.addWidget(self.table,1)
        f=QHBoxLayout();self.button(f,'Delete selected piece',self.delete);self.button(f,'Draw piece outline',lambda:self.start('polygon'));self.button(f,'Finish outline',self.finish_polygon);sl.addLayout(f)
        self.reviewed=QCheckBox('I have checked the outlines and calibration');sl.addWidget(self.reviewed);self.export_button=QPushButton('5  Save image, CSV and customer report');self.export_button.clicked.connect(self.export);sl.addWidget(self.export_button)
        self.status=QLabel('Wheel to zoom; drag to pan. Green = within range; amber = below; red = above; grey = uncalibrated/excluded.');self.status.setWordWrap(True);outer.addWidget(self.status)
        self.timer=QTimer(self);self.timer.timeout.connect(self.camera_tick)
        self.guide.setText('Counting needs no scale. To add sizes, enter the ruler distance and tap its two tick marks, or use a sheet with known dimensions.')
    def button(self,layout,text,fn):
        b=QPushButton(text);b.clicked.connect(fn);layout.addWidget(b);return b
    def invalidate(self,*a):
        self.reviewed.setChecked(False)
        if self.area_image is not None:self.update_results()
    def change_grade(self,text):
        n=float(text.split()[0]);self.low.setValue(n-5);self.high.setValue(n+5);self.invalidate()
    def stop_camera(self):
        self.timer.stop()
        if self.capture is not None:self.capture.release();self.capture=None
    def set_image(self,image,name):
        self.photo_revision+=1;self.scale_revision+=1;self.auto_scale_info=None
        self.image=image.copy();self.source_name=name;self.scale=None;self.calibration='Not calibrated';self.roi=None;self.mode=None;self.points=[];self.polys=[];self.area_image=None;self.annotated=None;self.analysis_fingerprint=None;self.table.setRowCount(0);self.reviewed.setChecked(False);self.scale_label.setText('No scale: counting only.');self.canvas.display(image,True);self.count_label.setText('PIECES ON SHEET: waiting…');self.summary.setText('No ruler needed. Automatic detection starts now, or click Detect and count pieces.');self.guide.setText('Next: enter the ruler distance and tap two ticks, OR enter the actual sheet dimensions and tap its four corners.');self.status.setText('Counting automatically. You can add millimetre measurements afterwards.');self.roi=(0,0,image.shape[1],image.shape[0]);self.queue_analysis();self.begin_auto_scale()
    def begin_auto_scale(self):
        if not self.auto_scale.isChecked() or self.image is None or self.auto_checked_revision==self.photo_revision:return
        if self.ruler_worker and self.ruler_worker.isRunning():
            QTimer.singleShot(100,self.begin_auto_scale);return
        self.auto_checked_revision=self.photo_revision;revision=self.photo_revision;scale_revision=self.scale_revision
        self.auto_scale_status.setText('Reading ruler markings… counting continues independently.')
        self.ruler_worker=RulerThread(self.image)
        self.ruler_worker.ready.connect(lambda info,message:self.ruler_received(info,message,revision,scale_revision))
        self.ruler_worker.start()
    def ruler_received(self,info,message,revision,scale_revision):
        if revision!=self.photo_revision or scale_revision!=self.scale_revision:return
        if info is None:
            self.auto_scale_status.setText(message);return
        self.auto_scale_info=info;s=info['mm_per_pixel'];self.scale=(s,s)
        self.calibration=f"Automatic ruler: {info['marks']} {info['unit']} markings, {s:.5f} mm/pixel. Approximate global scale; check with the ruler. Perspective is not corrected."
        self.scale_label.setText(self.calibration);self.auto_scale_status.setText('Ruler scale detected — sizes added. Check ruler calibration; angled photos need sheet correction.');self.reviewed.setChecked(False);self.update_results()
    def open_sample(self):
        if self.worker and self.worker.isRunning():return
        base=Path(getattr(sys,'_MEIPASS',Path(__file__).resolve().parent))
        image=cv2.imread(str(base/'testdata'/'E_real.jpg'))
        if image is None:QMessageBox.warning(self,'Sample missing','The example photo is not available.');return
        self.stop_camera();self.set_image(image,'Example — spread-out tyre pieces')
    def open_photo(self):
        if self.worker and self.worker.isRunning():return
        path,_=QFileDialog.getOpenFileName(self,'Open photo','','Photos (*.jpg *.jpeg *.png *.webp *.bmp)')
        if not path:return
        try:
            # OpenCV IMREAD ignores some orientation tags; Pillow normalizes phone photos.
            from PIL import Image,ImageOps
            im=cv2.cvtColor(np.array(ImageOps.exif_transpose(Image.open(path)).convert('RGB')),cv2.COLOR_RGB2BGR)
            self.stop_camera();self.set_image(im,Path(path).name)
        except Exception as e:QMessageBox.warning(self,'Photo not opened',str(e))
    def open_camera(self):
        if self.worker and self.worker.isRunning():return
        self.stop_camera()
        if hasattr(self,'last_frame'):del self.last_frame
        self.capture=cv2.VideoCapture(self.camera_index.value())
        if not self.capture.isOpened():self.stop_camera();QMessageBox.warning(self,'Camera unavailable','Check the camera number and Windows camera permission.');return
        self.timer.start(80);self.status.setText('Live preview. Place the sample, then click Capture frame before calibration and analysis.')
    def camera_tick(self):
        ok,im=self.capture.read() if self.capture is not None else (False,None)
        if ok:self.last_frame=im;self.canvas.display(im,True)
        else:self.stop_camera();self.status.setText('Camera stream ended. Reconnect to try again.')
    def freeze_camera(self):
        if self.timer.isActive() and hasattr(self,'last_frame'):
            frame=self.last_frame.copy();self.stop_camera();self.set_image(frame,'Camera capture '+datetime.now().isoformat(timespec='seconds'))
    def start(self,mode):
        if self.image is None or self.timer.isActive():QMessageBox.information(self,'Capture first','Open a photo or capture the camera frame first.');return
        if self.worker and self.worker.isRunning():return
        if mode in ('ruler','sheet'):
            self.scale_revision+=1;self.auto_scale_info=None;self.auto_scale_status.setText('Manual ruler/sheet calibration selected.')
        self.mode=mode;self.points=[];self.canvas.display(self.image,True)
        self.status.setText({'ruler':'Tap the first readable ruler tick, then the second. Enter the actual distance between those ticks above.','sheet':'Only use a sheet whose physical width and height you know. Tap TOP LEFT, TOP RIGHT, BOTTOM RIGHT, BOTTOM LEFT.','area':'Tap the top-left and bottom-right corners of the sample area. Keep the ruler and signs outside.','polygon':'Draw one piece by tapping its outline. Then click Finish outline. Zoom in for precise taps.'}[mode])
    def tap(self,x,y):
        if not self.mode or self.image is None:return
        if not (0<=x<self.image.shape[1] and 0<=y<self.image.shape[0]):return
        self.points.append((x,y));show=self.image.copy()
        for i,(px,py) in enumerate(self.points):cv2.circle(show,(round(px),round(py)),5,(0,190,255),-1);cv2.putText(show,str(i+1),(round(px)+7,round(py)),0,.7,(0,190,255),2)
        self.canvas.display(show)
        try:
            if self.mode=='ruler' and len(self.points)==2:
                s=ruler_scale(self.points,self.ruler_mm.value());self.scale=(s,s);self.calibration=f'Ruler: {self.ruler_mm.value():g} mm / {np.linalg.norm(np.array(self.points[1])-self.points[0]):.2f} pixels. Approximate global scale; perspective is not corrected.';self.scale_label.setText(self.calibration);self.mode=None;self.reviewed.setChecked(False);self.guide.setText('Scale set. Measurements added to the detected pieces.');self.update_results()
            elif self.mode=='sheet' and len(self.points)==4:
                self.image,sx,sy=perspective(self.image,self.points,self.sheet_w.value(),self.sheet_h.value());self.scale=(sx,sy);self.calibration=f'Four-corner correction: actual sheet {self.sheet_w.value():g} × {self.sheet_h.value():g} mm';self.scale_label.setText(self.calibration);self.roi=None;self.polys=[];self.area_image=None;self.annotated=None;self.reviewed.setChecked(False);self.mode=None;self.canvas.display(self.image,True);self.status.setText('Sheet corrected. Analysing the sheet automatically.');self.whole()
            elif self.mode=='area' and len(self.points)==2:
                p=np.array(self.points);x1,y1=np.floor(p.min(0)).astype(int);x2,y2=np.ceil(p.max(0)).astype(int)
                if x2-x1<20 or y2-y1<20:raise ValueError('Select a larger area.')
                self.roi=(x1,y1,x2,y2);self.mode=None;self.polys=[];self.area_image=None;self.annotated=None;self.reviewed.setChecked(False);self.status.setText('Area selected.');self.guide.setText('Area ready. Review the coloured outlines after analysis.');cv2.rectangle(show,(x1,y1),(x2,y2),(255,180,60),2);self.canvas.display(show);self.queue_analysis()
        except Exception as e:self.mode=None;QMessageBox.warning(self,'Check selection',str(e))
    def clear_scale(self):
        if self.worker and self.worker.isRunning():return
        self.scale_revision+=1;self.auto_scale_info=None;self.scale=None;self.calibration='Not calibrated';self.scale_label.setText('No scale: counting only.');self.invalidate()
    def whole(self):
        if self.worker and self.worker.isRunning():return
        if self.image is not None and not self.timer.isActive():self.roi=(0,0,self.image.shape[1],self.image.shape[0]);self.polys=[];self.area_image=None;self.annotated=None;self.reviewed.setChecked(False);self.canvas.display(self.image,True);self.status.setText('Whole photo selected. Keep rulers outside the sample area.');self.queue_analysis()
    def queue_analysis(self):
        if self.auto.isChecked():
            QTimer.singleShot(0,self.run)
    def select_model(self,path):
        self.model_path=str(path);name,confidence=model_settings(path)
        self.conf.setValue(confidence);self.model_label.setText('Selected model: '+name)
        self.reviewed.setChecked(False);self.queue_analysis()
    def use_previous_model(self):
        path=Path(bundled_model()).parent/'previous'/'best.pt'
        if path.is_file():self.select_model(path)
        else:QMessageBox.warning(self,'Previous model','Previous pilot model is unavailable.')
    def load_model(self):
        if self.worker and self.worker.isRunning():return
        path,_=QFileDialog.getOpenFileName(self,'Select the trained Colab segmentation model','','Models (*.pt *.onnx)')
        if path:self.select_model(path)
    def run(self):
        if self.image is None or self.roi is None or self.timer.isActive():QMessageBox.information(self,'Select area','Capture a frame, then select the area to count first.');return
        if self.low.value()>self.high.value():QMessageBox.warning(self,'Limits','The lower limit must not exceed the upper limit.');return
        if self.worker and self.worker.isRunning():return
        x1,y1,x2,y2=self.roi;self.area_image=self.image[y1:y2,x1:x2].copy();self.polys=[];self.annotated=None;self.reviewed.setChecked(False);self.table.setRowCount(0);self.count_label.setText('PIECES ON SHEET: detecting…');self.summary.setText('Running segmentation on the selected photo…');self.run_button.setEnabled(False);self.status.setText('Detecting and counting individual pieces…')
        self.worker=SegmentThread(self.area_image.copy(),self.model_path,self.conf.value(),self.threshold.value(),self.minarea.value());self.worker.ready.connect(self.received);self.worker.failed.connect(self.failed);self.worker.finished.connect(lambda:self.run_button.setEnabled(True));self.worker.start()
    def received(self,polys,name):
        self.polys=polys;self.engine_name=name;self.model_label.setText(name);self.analysis_fingerprint=hashlib.sha256(self.area_image.tobytes()).hexdigest();self.update_results();self.status.setText('Detection complete. Check numbered outlines. Add measurements only if needed.' if self.polys else 'No pieces detected at this confidence. Try a clear photo of separated pieces or lower AI confidence and click Detect and count pieces.')
    def failed(self,error):self.polys=[];self.annotated=None;self.count_label.setText('DETECTION FAILED');self.table.setRowCount(0);self.summary.setText('Analysis failed — no count available.');QMessageBox.warning(self,'Analysis failed',error)
    def update_results(self):
        if self.area_image is None:return
        self.rows,self.result=analyse(self.polys,self.area_image.shape,self.scale,(self.low.value(),self.high.value()),self.edge.isChecked());self.annotated=render(self.area_image,self.rows);self.canvas.display(self.annotated,True);self.table.setRowCount(len(self.rows))
        for i,r in enumerate(self.rows):
            for j,v in enumerate([r['id'],'—' if r['length_mm'] is None else f"{r['length_mm']:.1f}",'—' if r['width_mm'] is None else f"{r['width_mm']:.1f}",r['state']]):self.table.setItem(i,j,QTableWidgetItem(str(v)))
        r=self.result;lengths='Count ready. Add measurements in mm only if needed.' if not r['calibrated'] else f"Smallest {r['smallest_mm']:.1f} · largest {r['largest_mm']:.1f} · average {r['average_mm']:.1f} mm" if r['count'] else 'No complete pieces in selected area.'
        ranges='' if not r['calibrated'] else f"\nBelow {r['undersize']} · in range {r['in range']} · above {r['oversize']}"
        self.count_label.setText(f"PIECES ON SHEET: {r['count']}");self.summary.setText(f"Pieces: {r['count']} · boundary excluded: {r['edge_excluded']}\n{lengths}{ranges}")
    def delete(self):
        i=self.table.currentRow()
        if self.area_image is not None and 0<=i<len(self.polys):self.polys.pop(i);self.reviewed.setChecked(False);self.update_results()
    def finish_polygon(self):
        if self.mode!='polygon' or len(self.points)<3:return
        if self.area_image is None or self.roi is None:QMessageBox.information(self,'Analyse first','Analyse an area before correcting outlines.');self.mode=None;return
        x1,y1,x2,y2=self.roi;p=np.asarray(self.points,np.float32)-[x1,y1]
        if p[:,0].min()<0 or p[:,1].min()<0 or p[:,0].max()>=x2-x1 or p[:,1].max()>=y2-y1:QMessageBox.warning(self,'Outside area','All outline points must be inside the selected area.');return
        self.polys.append(p);self.mode=None;self.reviewed.setChecked(False);self.update_results()
    def export(self):
        if self.annotated is None or not hasattr(self,'rows'):QMessageBox.information(self,'Analyse first','Analyse and review the sample first.');return
        if self.low.value()>self.high.value():QMessageBox.warning(self,'Limits','The lower limit must not exceed the upper limit.');return
        folder=QFileDialog.getExistingDirectory(self,'Choose report folder')
        if not folder:return
        root=Path(folder)/datetime.now().strftime('TyreShred_%Y%m%d_%H%M%S_%f');root.mkdir()
        cv2.imwrite(str(root/'annotated.jpg'),self.annotated);cv2.imwrite(str(root/'selected_area.png'),self.area_image)
        metadata=dict(created=datetime.now().isoformat(),source=self.source_name,engine=self.engine_name,product=self.grade.currentText(),limits_mm=[self.low.value(),self.high.value()],calibration=self.calibration,automatic_ruler=self.auto_scale_info,reviewed=self.reviewed.isChecked(),summary=self.result,roi=self.roi,scale_mm_per_pixel=self.scale,image_sha256=self.analysis_fingerprint,pieces=self.rows)
        (root/'results.json').write_text(json.dumps(metadata,indent=2))
        with (root/'pieces.csv').open('w',newline='') as f:
            fields=['id','length_mm','width_mm','area_mm2','state','edge','included'];w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(self.rows)
        ok,jpg=cv2.imencode('.jpg',self.annotated);img=base64.b64encode(jpg).decode()
        summary=html.escape(self.summary.text()).replace('\n','<br>');review='OUTLINES CHECKED BY OPERATOR' if self.reviewed.isChecked() else 'DRAFT — OUTLINES NOT CHECKED'
        page=f'''<!doctype html><html><meta charset="utf-8"><title>TyreShred sample report</title><style>body{{font:16px Arial;margin:30px;color:#17212b}}img{{max-width:100%;max-height:72vh}}h1{{color:#0876a5}}.warn{{font-weight:bold;color:#a03322}}@media print{{button{{display:none}}}}</style><h1>TyreShred product sample report</h1><p class="warn">{review}</p><p>{html.escape(metadata['created'])} · {html.escape(metadata['source'])}</p><h2>{html.escape(metadata['product'])} product · limits {self.low.value():g}–{self.high.value():g} mm</h2><p>{summary}</p><p>{html.escape(self.calibration)}</p><p>Method: {html.escape(self.engine_name)}. Green: in range · amber: undersize · red: oversize · grey: uncalibrated/boundary excluded.</p><img src="data:image/jpeg;base64,{img}"><p>Measurements are 2D longest side and width of the smallest rotated bounding rectangle, plus visible area. Curled/overlapping pieces and thin exposed wires require review. This pilot is not a certified sieve test, thickness/weight measurement or customer acceptance certificate. Overall pass/fail is not assigned.</p><button onclick="window.print()">Print / save PDF</button></html>'''
        (root/'report.html').write_text(page,encoding='utf-8');self.status.setText('Saved '+str(root)+' — open report.html to print or save PDF.')
    def closeEvent(self,event):
        self.stop_camera()
        if (self.worker and self.worker.isRunning()) or (self.ruler_worker and self.ruler_worker.isRunning()):self.status.setText('Waiting for analysis to finish before closing.');event.ignore();return
        super().closeEvent(event)

if __name__=='__main__':
    app=QApplication(sys.argv);window=Window();window.show()
    if '--smoke-test' in sys.argv:
        output=Path(sys.argv[sys.argv.index('--smoke-test')+1])
        try:
            import ultralytics,torch,onnxruntime
            from auto_ruler import automatic_ruler
            assert automatic_ruler(np.full((180,300,3),255,np.uint8)) is None
            ruler=np.full((300,600,3),255,np.uint8)
            for x in range(100,421,8):cv2.line(ruler,(x,40),(x,60),(0,0,0),2)
            cv2.line(ruler,(80,40),(450,40),(0,0,0),2)
            for i,x in enumerate([100,180,260,340,420]):cv2.putText(ruler,str(i),(x-9,105),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,0,0),2,cv2.LINE_AA)
            cv2.putText(ruler,'cm',(460,105),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,0,0),2,cv2.LINE_AA)
            ruler_result=automatic_ruler(ruler)
            assert ruler_result is not None and abs(ruler_result['mm_per_pixel']-.125)<.01
            im=np.full((240,320,3),255,np.uint8);cv2.rectangle(im,(60,50),(160,100),(0,0,0),-1)
            window.auto_scale.setChecked(False);window.auto.setChecked(False);assert Path(window.model_path).is_file();window.set_image(im,'Packaged smoke sample');window.whole();window.area_image=im;window.polys=baseline(im);window.scale=(.5,.5);window.update_results();app.processEvents()
            assert window.result['count']==1 and window.result['in range']==1
            base=Path(getattr(sys,'_MEIPASS',Path(__file__).resolve().parent));sample=cv2.imread(str(base/'testdata'/'E_real.jpg'));assert sample is not None
            window.set_image(sample,'Real sample regression');window.area_image=sample.copy()
            probe=SegmentThread(sample,window.model_path,window.conf.value(),150,50);verified=[];errors=[];probe.ready.connect(lambda polys,name:verified.append(len(polys)));probe.ready.connect(window.received);probe.failed.connect(errors.append);probe.run()
            assert verified and not errors, str(errors)
            assert 130<=window.result['count']<=180, window.result
            assert str(window.result['count']) in window.count_label.text() and window.annotated is not None
            output.write_text(json.dumps(dict(passed=True,count=window.result['count'],real_sample=True,ultralytics=ultralytics.__version__,torch=torch.__version__,onnxruntime=onnxruntime.__version__)))
            window.close();sys.exit(0)
        except Exception as e:
            output.write_text(json.dumps(dict(passed=False,error=str(e))));window.close();sys.exit(1)
    sys.exit(app.exec_())
