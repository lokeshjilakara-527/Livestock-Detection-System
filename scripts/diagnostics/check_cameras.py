import cv2

for i in range(5):
    camera = cv2.VideoCapture(i, cv2.CAP_DSHOW)
    if camera.isOpened():
        success, frame = camera.read()
        print(f"Camera {i}: AVAILABLE | Frame captured: {success}")
    else:
        print(f"Camera {i}: NOT AVAILABLE")
    camera.release()
