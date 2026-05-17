import sys, cv2, datetime, threading
import numpy as np
from PyQt5 import QtGui

from PyQt5.QtWidgets import *
from PyQt5.QtGui import *
from PyQt5.QtCore import *

app = QApplication(sys.argv)
webcam = QLabel()
state = 0
temp_state = 0
mode = 0

# 웹캠 화면 보여주기
def run():
    global state, temp_state
    
    # 영상의 색채 여부 확인하기
    isColor = True
    
    record = False
    camera = cv2.VideoCapture(0)
    fourcc = cv2.VideoWriter_fourcc('m', 'p', '4', 'v')

    while True:
        now = datetime.datetime.now().strftime("%Y.%m.%d_%H.%M.%S")
        ret, image = camera.read()
        
        if ret:
            height, width = image.shape[:2]
            image = cv2.flip(image, 1)
            
            # 흑백 필터 btn1
            def blackwhite_filter(image):
                height, width = image.shape[:2]
                img_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

                qt_image0 = QtGui.QImage(img_gray.data,
                                         width,
                                         height,
                                         img_gray.strides[0],
                                         QtGui.QImage.Format_Grayscale8)
                img_cap = img_gray
                return qt_image0, img_cap

            # 흑백 스케치 필터 btn2
            def canny_filter(image):
                height, width = image.shape[:2]
                img_canny = cv2.Canny(image, 50, 100)
                img_bwsketch = 255 - img_canny
            
                qt_image0 = QtGui.QImage(img_bwsketch.data,
                                         width,
                                         height,
                                         img_bwsketch.strides[0],
                                         QtGui.QImage.Format_Grayscale8)
                img_cap = img_bwsketch
                return qt_image0, img_cap

            # 스케치 필터 btn3
            def sketch_filter(image):
                height, width = image.shape[:2]
                img_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
                img_gray = cv2.GaussianBlur(img_gray, (9,9), 0)
                edges = cv2.Laplacian(img_gray, -1, None, 5)
                ret, sketch = cv2.threshold(edges, 70, 255, cv2.THRESH_BINARY_INV)
                kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3,3))
                sketch = cv2.erode(sketch, kernel)
                sketch = cv2.medianBlur(sketch, 5)
                img_sketch = cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR)
                img_paint = cv2.blur(image, (10,10))
                img_paint = cv2.bitwise_and(img_sketch, img_paint)
            
                qt_image0 = QtGui.QImage(img_paint.data,
                                         width,
                                         height,
                                         img_paint.strides[0],
                                         QtGui.QImage.Format_BGR888)
                img_cap = img_paint
                return qt_image0, img_cap

            # 색 반전 필터 btn4
            def invert_colors(image):
                height, width = image.shape[:2]
                img_inverted = cv2.bitwise_not(image)
                img_RGB = cv2.cvtColor(img_inverted, cv2.COLOR_BGR2RGB)
                
                qt_image0 = QtGui.QImage(img_RGB.data,
                                         width,
                                         height,
                                         img_RGB.strides[0],
                                         QtGui.QImage.Format_RGB888)
                img_cap = img_RGB
                return qt_image0, img_cap
            
            # 왜곡 현상 알고리즘
            def distorted(rows,  cols, type = 0):
                map_y, map_x = np.indices((rows, cols), dtype = np.float32)
                map_lez_x = 2*map_x/(cols)-1
                map_lez_y = 2*map_y/(rows)-1
                r, theta = cv2.cartToPolar(map_lez_x, map_lez_y)
                
                # 볼록 렌즈
                if type == 0:
                    r[r<1] = r[r<1] ** 2
                
                # 오목 렌즈
                else:
                    r[r<1] = r[r<1] ** 0.5
                
                mapx, mapy = cv2.polarToCart(r, theta)
                mapx = (mapx+1) * cols/2
                mapy = (mapy+1) * rows/2
                return (mapx, mapy)
            
            # 왜곡 필터 1 btn5
            def distortion1_filter(image):
                height, width = image.shape[:2]
                mapx, mapy = distorted(height, width, 0)
                img_remap = cv2.remap(image, mapx, mapy, cv2.INTER_LINEAR)
                
                qt_image0 = QtGui.QImage(img_remap.data,
                                         width,
                                         height,
                                         img_remap.strides[0],
                                         QtGui.QImage.Format_BGR888)
                img_cap = img_remap
                return qt_image0, img_cap
            
            # 왜곡 필터 2 btn6
            def distortion2_filter(image):
                height, width = image.shape[:2]
                img_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                face_cascade = cv2.CascadeClassifier('./haarcascade_frontalface_default.xml')
                face = face_cascade.detectMultiScale(img_gray)
                
                for (x, y, w, h) in face:
                    mapx, mapy = distorted(w, h, 1)
                    roi = image[y:y+h, x:x+w]
                    img_remap = cv2.remap(roi, mapx, mapy, cv2.INTER_LINEAR)
                    img_remap_resized = cv2.resize(img_remap, (w, h))
                    image[y:y+h, x:x+w] = img_remap_resized
                    
                qt_image0 = QtGui.QImage(image.data,
                                         width,
                                         height,
                                         image.strides[0],
                                         QtGui.QImage.Format_BGR888)
                img_cap = image
                return qt_image0, img_cap
            
            # 모자이크 필터 btn7
            def mosair_filter(image):
                height, width = image.shape[:2]
                img_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                face_cascade = cv2.CascadeClassifier('./haarcascade_frontalface_default.xml')
                face = face_cascade.detectMultiScale(img_gray)
                
                for (x, y, w, h) in face:
                    x = x - 5
                    y = y - 15
                    w = w + 10
                    h = h + 30
                    
                    roi = image[y:y+h, x:x+w]
                    roi_resized = cv2.resize(roi, (w//15, h//15))
                    roi_resized = cv2.resize(roi_resized, (w, h), interpolation = cv2.INTER_AREA)
                    image[y:y+h, x:x+w] = roi_resized[:h, :w, :]
                    
                qt_image0 = QtGui.QImage(image.data,
                                     width,
                                     height,
                                     image.strides[0],
                                     QtGui.QImage.Format_BGR888)
                img_cap = image
                return qt_image0, img_cap
            
            # 마스크 필터 btn8
            def mask_filter(image):
                height, width = image.shape[:2]
                img_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                face_cascade = cv2.CascadeClassifier('./haarcascade_frontalface_default.xml')
                face = face_cascade.detectMultiScale(img_gray)
                mask_img = cv2.imread('capture/mask2_image.png')
                
                for (x, y, w, h) in face:
                    wi, hi = int(w*0.1/2), int(h*0.3/2)
                    img_roi = image[y-hi:y+hi+h, x-wi:x+wi+w]
                    
                    face_mask_small = cv2.resize(mask_img,
                                                 dsize = (int(w+wi*2), int(h+hi*2)),
                                                 interpolation = cv2.INTER_LINEAR)
                    gray_mask = cv2.cvtColor(face_mask_small, cv2.COLOR_BGR2GRAY)
                    ret, mask= cv2.threshold(gray_mask, 240, 255, cv2.THRESH_BINARY)
                
                mask_inv = cv2.bitwise_not(mask)
                masked_face = cv2.bitwise_and(face_mask_small, face_mask_small, mask = mask_inv)
                masked_frame = cv2.bitwise_and(img_roi, img_roi, mask = mask_inv)
                image[y-hi:y+hi+h, x-wi:x+wi+w] = cv2.add(masked_face, masked_frame)

                qt_image0 = QtGui.QImage(image.data,
                                         width,
                                         height,
                                         image.strides[0],
                                         QtGui.QImage.Format_BGR888)
                img_cap = image
                return qt_image0, img_cap
            
            print("current state = "+ str(state)) # type: ignore
            if state == 0 and state != -9:
                qt_image0 = QtGui.QImage(image.data,
                                         width,
                                         height,
                                         image.strides[0],
                                         QtGui.QImage.Format_BGR888)
                pixmap = QPixmap.fromImage(qt_image0)
                webcam.setPixmap(pixmap)
                
                img_cap = image
                temp_state = state
                isColor = True
                
            elif state == -9:
                webcam.setText("전원이 꺼졌습니다. 전원을 다시 키려면 다른 버튼을 클릭하세요.")
                
            elif state == -1:
                cv2.imwrite('capture/'+str(now)+".png", img_cap)
                state = temp_state
                
            elif state == -2:
                record = True
                fourcc = cv2.VideoWriter_fourcc('m', 'p', '4', 'v')
                video = cv2.VideoWriter('capture/'+str(now)+'.mp4',
                                        fourcc, 20.0, (width, height))
                state = temp_state
                
            elif state == -3:
                print("--- Record End ---")
                record = False
                video.release()
                state = temp_state
                
            elif state == 2:
                qt_image0, img_cap = blackwhite_filter(image)
                pixmap = QPixmap.fromImage(qt_image0)
                webcam.setPixmap(pixmap)
                temp_state = 2
                isColor = True
                
            elif state == 3:
                qt_image0, img_cap = canny_filter(image)
                pixmap = QPixmap.fromImage(qt_image0)
                webcam.setPixmap(pixmap)
                temp_state = 3
                isColor = True
                
            elif state == 4:
                qt_image0, img_cap = sketch_filter(image)
                pixmap = QPixmap.fromImage(qt_image0)
                webcam.setPixmap(pixmap)
                temp_state = 4
                isColor = True
                
            elif state == 5:
                qt_image0, img_cap = distortion1_filter(image)
                pixmap = QPixmap.fromImage(qt_image0)
                webcam.setPixmap(pixmap)
                temp_state = 5
                isColor = True
                
            elif state == 6:
                qt_image0, img_cap = distortion2_filter(image)
                pixmap = QPixmap.fromImage(qt_image0)
                webcam.setPixmap(pixmap)
                temp_state = 6
                isColor = True
                
            elif state == 7:
                qt_image0, img_cap = mosair_filter(image)
                pixmap = QPixmap.fromImage(qt_image0)
                webcam.setPixmap(pixmap)
                temp_state = 7
                isColor = True
                
            elif state == 8:
                qt_image0, img_cap = mask_filter(image)
                pixmap = QPixmap.fromImage(qt_image0)
                webcam.setPixmap(pixmap)
                temp_state = 8
                isColor = True
                
            elif state == 9:
                qt_image0, img_cap = invert_colors(image)
                pixmap = QPixmap.fromImage(qt_image0)
                webcam.setPixmap(pixmap)
                temp_state = 9
                isColor = True
                
            if record == True:
                print("--- Recording~ ---")
                video.write(img_cap)
                    
# camera_function 함수
def camera_function(mode):
    global state
    
    # basic-filter mode
    if mode == 0:
        state = 0
    
    # capture mode
    elif mode == -1:
        state = -1
        
    # record on mode
    elif mode == -2:
        state = -2
    
    # record off mode
    elif mode == -3:
        state = -3

    # black-filter mode
    elif mode == 2:
        state = 2
    
    # black sketch-filter mode
    elif mode == 3:
        state = 3
    
    # sketch-filter mode
    elif mode == 4:
        state = 4
    
    # distortion1-filter mode
    elif mode == 5:
        state = 5
        
    # distortion2-filter mode
    elif mode == 6:
        state = 6
        
    # mosaic-filter mode
    elif mode == 7:
        state = 7
    
    # mask-filter mode
    elif mode == 8:
        state = 8
        
    # color-inversion mode
    elif mode == 9:
        state = 9
        
    # On-Off mode
    if mode ==  -9:
        state = -9
        
class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        
        self.style1 = 'font:Impact;font-size:20px;\
                        color: rgb(234, 246, 247);\
                        background-color: rgb(61, 61, 66);'
        
        self.style2 = 'font:Impact;font-size:20px;\
                        color: rgb(61, 61, 66);\
                        background-color: rgb(234, 246, 247);'
        self.webcam = QLabel()
        
        # threading 모듈로 스레드 생성
        thread = threading.Thread(target = run)
        thread.daemon = True
        thread.start()
        self.makeUI()
        
    def makeUI(self):
        
        # 창의 위치와 크기로 사용될 변수
        self.wtop = 90
        self.wleft = 250
        self.wwidth = 800
        self.wheight = 700
        
        # 창의 제목 정하기
        app.setApplicationName("Camera")
        
        # 창의 위치 및 크기 정하기
        self.setGeometry(self.wleft, self.wtop, self.wwidth, self.wheight)
        
        # QLabel을 이용하여 QPixmap 이미지 업로드하기
        self.label = QLabel()
        self.label.move(200, 200)
        
        # 버튼 만들기
        self.btn_start = QPushButton("전원 버튼", self)
        self.btn0 = QPushButton("기본 필터", self)
        self.btn1 = QPushButton("흑백", self)
        self.btn2 = QPushButton("흑백 스케치", self)
        self.btn3 = QPushButton("컬러 스케치", self)
        self.btn4 = QPushButton("색 반전", self)
        self.btn5 = QPushButton("왜곡1", self)
        self.btn6 = QPushButton("왜곡2", self)
        self.btn7 = QPushButton("마스크1", self)
        self.btn8 = QPushButton("마스크2", self)
        self.btn_cap = QPushButton("사진 촬영", self)
        self.btn_ron = QPushButton("영상 촬영 ON", self)
        self.btn_roff = QPushButton("영상 촬영 OFF", self)
        
        self.btn_start.setStyleSheet(self.style2)
        self.btn_start.clicked.connect(lambda: camera_function(-9))
        self.btn_start.setFixedSize (150, 100)
        
        self.btn_cap.setStyleSheet(self.style2)
        self.btn_cap.clicked.connect(lambda: camera_function(-1))
        self.btn_cap.setFixedSize (150, 100)
        
        self.btn_ron.setStyleSheet(self.style2)
        self.btn_ron.clicked.connect(lambda: camera_function(-2))
        self.btn_ron.setFixedSize (150, 100)
        
        self.btn_roff.setStyleSheet(self.style2)
        self.btn_roff.clicked.connect(lambda: camera_function(-3))
        self.btn_roff.setFixedSize (150, 100)
        
        self.btn0.setStyleSheet(self.style1)
        self.btn0.clicked.connect(lambda: camera_function(0))
        self.btn0.setFixedSize(130, 100)
        
        self.btn1.setStyleSheet(self.style1)
        self.btn1.clicked.connect(lambda: camera_function(2))
        self.btn1.setFixedSize(130, 100)
        
        self.btn2.setStyleSheet(self.style1)
        self.btn2.clicked.connect(lambda: camera_function(3))
        self.btn2.setFixedSize(130, 100)
        
        self.btn3.setStyleSheet(self.style1)
        self.btn3.clicked.connect(lambda: camera_function(4))
        self.btn3.setFixedSize(130, 100)
        
        self.btn4.clicked.connect(lambda: camera_function(9))
        self.btn4.setStyleSheet(self.style1)
        self.btn4.setFixedSize(130, 100)
        
        self.btn5.clicked.connect(lambda: camera_function(5))
        self.btn5.setStyleSheet(self.style1)
        self.btn5.setFixedSize(130, 100)
        
        self.btn6.clicked.connect(lambda: camera_function(6))
        self.btn6.setStyleSheet(self.style1)
        self.btn6.setFixedSize(130, 100)
        
        self.btn7.clicked.connect(lambda: camera_function(7))
        self.btn7.setStyleSheet(self.style1)
        self.btn7.setFixedSize(130, 100)
        
        self.btn8.clicked.connect(lambda: camera_function(8))
        self.btn8.setStyleSheet(self.style1)
        self.btn8.setFixedSize(130, 100)
        
        # 객체 만들기
        hbox1 = QHBoxLayout()
        
        # QVBoxLayout1에 위젯 등록하기
        hbox1.addWidget(self.btn0, stretch=3)
        hbox1.addWidget(self.btn1, stretch=3)
        hbox1.addWidget(self.btn2, stretch=3)
        hbox1.addWidget(self.btn3, stretch=3)
        hbox1.addWidget(self.btn4, stretch=3)
        hbox1.addWidget(self.btn5, stretch=3)
        hbox1.addWidget(self.btn6, stretch=3)
        hbox1.addWidget(self.btn7, stretch=3)
        hbox1.addWidget(self.btn8, stretch=3)
        
        widget1 = QWidget()
        widget1.setLayout(hbox1)
        
        vbox1 = QVBoxLayout()
        vbox2 = QVBoxLayout()
        vbox2.addWidget(self.label, stretch=7)
        vbox2.addWidget(widget1, stretch=3)
        vbox2.addWidget(webcam)
        
        widget2 = QWidget()
        widget2.setLayout(vbox1)
        
        vbox1.addWidget(self.btn_start, stretch=5)
        vbox1.addWidget(self.btn_cap, stretch=5)
        vbox1.addWidget(self.btn_ron, stretch=5)
        vbox1.addWidget(self.btn_roff, stretch=5)
        
        widget3 = QWidget()
        widget3.setLayout(vbox2)
        
        hbox2 = QHBoxLayout()
        hbox2.addWidget(widget2)
        hbox2.addWidget(widget3)
        
        widget4 = QWidget()
        widget4.setLayout(hbox2)
        
        self.setCentralWidget(widget4)
        
if __name__ == '__main__':
    main_window = MainWindow()
    main_window.show()
    sys.exit(app.exec())