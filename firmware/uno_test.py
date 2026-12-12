"""UNO 펌웨어(cube_arduino v2-led4) 손 시험: LED 4개 밝기·부저·A0를 차례로 본다. 허브는 꺼 둔 상태에서.

    python uno_test.py COM5                      # 노트북
    python3 uno_test.py /dev/serial/by-id/usb-Arduino...   # 젯슨
"""
import sys
import time

import serial

if len(sys.argv) != 2:
    sys.exit(__doc__)
ser = serial.Serial(sys.argv[1], 115200, timeout=0.1)   # 열면 UNO가 리셋됨
last_l = None


def read(sec):
    """sec 동안 읽어서 L(조도)은 마지막 값만 기억하고 나머지 줄은 찍는다."""
    global last_l
    end = time.time() + sec
    while time.time() < end:
        line = ser.readline().decode("ascii", "replace").strip()
        if line.startswith("L,"):
            last_l = line
        elif line and not line.startswith("D,"):
            print("   <", line)


read(2.5)                                               # 부팅 줄 (I,BOOT … v2-led4 가 보여야 새 펌웨어)
for cmd, wait, see in [("C,PING", 0.3, ""), ("C,LED,100", 2, "네 개 다 가장 밝게"), ("C,LED,50", 2, "절반"),
                       ("C,LED,10", 2, "아주 어둡게 (깜빡임 없어야 함)"), ("C,LED,0", 1, "다 꺼짐"),
                       ("C,BEEP,confirm", 1, "삑 한 번"), ("C,BEEP,alert", 1.5, "삑 세 번")]:
    print(">", cmd, " ", see)
    ser.write((cmd + "\n").encode())
    read(wait)
print("마지막 조도:", last_l, "(센서 없이 풀업이면 1000 넘어야 함)")
