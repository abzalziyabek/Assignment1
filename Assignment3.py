import cv2
from cvzone.FaceMeshModule import FaceMeshDetector

cap = cv2.VideoCapture(1)
detector = FaceMeshDetector(maxFaces=1)

LEFT_EYE_IDX = [33, 133, 159, 145, 153, 154, 155, 160, 161, 163, 246]
RIGHT_EYE_IDX = [362, 263, 386, 374, 380, 381, 382, 387, 388, 390, 466]

def bbox_from_indices(face, indices):
    xs = [face[i][0] for i in indices]
    ys = [face[i][1] for i in indices]
    x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
    return x1, y1, x2 - x1, y2 - y1  # x,y,w,h

cv2.namedWindow("FaceMesh", cv2.WINDOW_NORMAL)

while True:
    ok, img = cap.read()
    if not ok:
        break


    img, faces = detector.findFaceMesh(img, draw=False)

    if faces:
        face = faces[0]

        # СИНЯЯ рамка лица 
        xs = [p[0] for p in face]
        ys = [p[1] for p in face]
        x, y, w, h = min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)
        cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 3)  # blue, thickness=3

        # ЗЕЛЁНЫЕ рамки глаз
        lx, ly, lw, lh = bbox_from_indices(face, LEFT_EYE_IDX)
        rx, ry, rw, rh = bbox_from_indices(face, RIGHT_EYE_IDX)

        cv2.rectangle(img, (lx, ly), (lx + lw, ly + lh), (0, 255, 0), 3)  # green
        cv2.rectangle(img, (rx, ry), (rx + rw, ry + rh), (0, 255, 0), 3)

    cv2.imshow("FaceMesh", img)
    key = cv2.waitKey(10) & 0xFF
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
