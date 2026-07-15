import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time
from math import hypot as dist
import pyautogui as pg
cap=cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
def draw(img,keys_layout,start_x=50,start_y=50,key_size=50,key_gap=15,active_key=None,hover_key=None):
    current_y=start_y
    for row in keys_layout:
        current_x=start_x
        for key in row:
            if key=="BACKSPACE":
                w,h=(key_size*4+key_gap*3),(key_size)
            elif key=="SPACE":
                w,h=(key_size*5+key_gap*4),(key_size)
            else:
                w,h=key_size,key_size
            top_leftcorner=(current_x,current_y)
            bottom_rightcorner=(current_x+w,current_y+h)
            if key==active_key:
                bg_color=(150,255,0)
                text_color=(255,255,255)
            elif key==hover_key:
                bg_color=(255,100,0)
                text_color=(255,255,255)
            else:
                bg_color=(255,100,100)
                text_color=(255,255,255)
            cv2.rectangle(img,top_leftcorner,bottom_rightcorner,bg_color,cv2.FILLED)
            cv2.rectangle(img,top_leftcorner,bottom_rightcorner,(255,255,255),5)
            cv2.putText(img,key,(current_x+22,current_y+30),cv2.FONT_HERSHEY_COMPLEX,0.6,text_color)
            current_x+=w+key_gap
        current_y+=key_size+key_gap      
    return img 
def get_hovered_key(x,y,keys_layout,start_x=50,start_y=50,key_size=50,key_gap=15):
    current_y=start_y
    for row in keys_layout:
        current_x=start_x
        for key in row:
            if key=="BACKSPACE":
                w,h=(key_size*4+key_gap*3),(key_size)
            elif key=="SPACE":
                w,h=(key_size*5+key_gap*4),(key_size)
            else:
                w,h=key_size,key_size
            if current_x<x<current_x+w and current_y<y<current_y+h:
                return key
            current_x+=w+key_gap
        current_y+=h+key_gap
    return None
                    

base_option=python.BaseOptions(model_asset_path="hand_landmarker.task")
option=vision.HandLandmarkerOptions(
        base_options=base_option,
        running_mode=vision.RunningMode.VIDEO, # Specifically suited to process continuous webcam loops
        num_hands=2,
        min_hand_detection_confidence=0.7)
detector=vision.HandLandmarker.create_from_options(option)
while cap.isOpened():
    ret,frame=cap.read()
    h,w,_=frame.shape
    if not ret:
        print("camera nt openend")
    else:
        frame=cv2.flip(frame,1)
        rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        mpimg=mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb)
        timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
        result=detector.detect_for_video(mpimg,timestamp_ms)
        right_hand=None
        left_hand=None
        hovered_key=None
        active_key=None
        keys_layout = [
        ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0", "BACKSPACE"],
        ["Q", "W", "E", "R", "T", "Y", "U", "I", "O", "P"],
        ["A", "S", "D", "F", "G", "H", "J", "K", "L", ";"],
        ["Z", "X", "C", "V", "B", "N", "M", ",", ".", "/"],
        ["SPACE"]
    ]
        if result.hand_landmarks:
            for idx,landmarks in enumerate(result.hand_landmarks):
                hand_label=result.handedness[idx][0].category_name
                if hand_label=="Right":
                    left_hand=landmarks
                elif hand_label=="Left":
                    right_hand=landmarks
            if right_hand:
                    index=right_hand[8]
                    middle=right_hand[12]
                    rix=int(index.x*w)
                    riy=int(index.y*h)
                    rmx=int(middle.x*w)
                    rmy=int(middle.y*h)
                    cv2.circle(frame,(rix,riy),10,(255,78,98),-1)
                    cv2.circle(frame,(rmx,rmy),10,(255,78,98),-1)
                    hovered_key=get_hovered_key(rix,riy,keys_layout=keys_layout)
                    cooldown=0.4
                    last_time=0
                    current_time=time.time()
                    if dist(rmx-rix,rmy-riy)<35 and hovered_key:
                        if (current_time-last_time)>cooldown:
                            active_key=hovered_key
                            pg.press(active_key.lower())
                            last_time=current_time


            if left_hand:
                index=left_hand[8]
                middle=left_hand[12]
                lix=int(index.x*w)
                liy=int(index.y*h)
                lmx=int(middle.x*w)
                lmy=int(middle.y*h)
                cv2.circle(frame,(lix,liy),10,(255,78,98),-1)
                cv2.circle(frame,(lmx,lmy),10,(255,78,98),-1)
                if dist(lmx-lix,lmy-liy)<35:
                    pg.moveTo(lix,liy)
                
        frame=draw(frame,keys_layout=keys_layout,active_key=active_key,hover_key=hovered_key)
        cv2.imshow("window",frame)
        if cv2.waitKey(1) & 0xff==ord("q"):
            break
cap.release()
cv2.destroyAllWindows()


