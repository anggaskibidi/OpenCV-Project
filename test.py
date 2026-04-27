import cv2
import mediapipe as mp
from pynput.keyboard import Controller, Key

keyboard = Controller()

mpHands = mp.solutions.hands
hands = mpHands.Hands()
mpDraw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(1)

import time

lastGesture = -1
lastTime = 0
delay = 1

while True:

    success,img = cap.read()

    imgRGB = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)

    results = hands.process(imgRGB)

    if results.multi_hand_landmarks:

        for handLms in results.multi_hand_landmarks:

            lmList=[]

            for id,lm in enumerate(handLms.landmark):

                h,w,c = img.shape

                cx,cy = int(lm.x*w),int(lm.y*h)

                lmList.append((cx,cy))

            # finger detect
            fingers=[]

            # thumb
            if lmList[4][0] > lmList[3][0]:
                fingers.append(1)
            else:
                fingers.append(0)

            # other fingers
            tipIds=[8,12,16,20]

            for id in tipIds:

                if lmList[id][1] < lmList[id-2][1]:
                    fingers.append(1)
                else:
                    fingers.append(0)

            totalFingers = fingers.count(1)

            # display
            cv2.putText(img,str(totalFingers),(50,100),
            cv2.FONT_HERSHEY_SIMPLEX,3,(255,0,0),3)

            # gesture command
            if totalFingers == 0:
                keyboard.press(Key.space)
                keyboard.release(Key.space)

            if totalFingers == 2:
                keyboard.press('k')
                keyboard.release('k')

            if totalFingers == 5:
                keyboard.press(Key.esc)
                keyboard.release(Key.esc)

                lastGesture = totalFingers

            mpDraw.draw_landmarks(img,handLms,
            mpHands.HAND_CONNECTIONS)

    cv2.imshow("Gesture Hotkey AI",img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break