import cv2
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from deepface import DeepFace

model = YOLO('yolo11n.pt')
tracker = DeepSort()

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

count_m = 0
count_f = 0
counted_ids = set()

line_y = 150

while True:
    ret, frame = cap.read()
    if not ret:
        break

    cv2.line(frame, (0, line_y), (900, line_y), (0, 0, 255), 2)

    results = model.predict(frame, classes=[0], conf=0.5)

    detections = []
    for result in results:
        for box, conf in zip(result.boxes.xyxy, result.boxes.conf):
            x1, y1, x2, y2 = map(int, box)
            detections.append(([x1, y1, x2, y2], float(conf)))

    tracks = tracker.update_tracks(detections, frame=frame)

    for track in tracks:
        if not track.is_confirmed():
            continue

        track_id = track.track_id
        x1, y1, x2, y2 = map(int, track.to_tlbr())

        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.circle(frame, (cx, cy), 5, (255, 0, 0), -1)

        if track_id not in counted_ids and cy > line_y:

            person_img = frame[y1:y2, x1:x2]

            if person_img.size == 0:
                continue

            gray = cv2.cvtColor(person_img, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)

            if len(faces) == 0:
                continue

            fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])

            if fw < 50 or fh < 50:
                continue

            face_img = person_img[fy:fy + fh, fx:fx + fw]

            try:
                result_gender = DeepFace.analyze(
                    face_img,
                    actions=['gender'],
                    detector_backend='retinaface',
                    enforce_detection=True
                )

                if isinstance(result_gender, list):
                    gender = result_gender[0]['dominant_gender']
                else:
                    gender = result_gender['dominant_gender']

                counted_ids.add(track_id)

                if gender == 'Man':
                    count_m += 1
                elif gender == 'Woman':
                    count_f += 1

                cv2.putText(frame, gender, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

            except:
                continue

    cv2.putText(frame, f'Man: {count_m}', (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.putText(frame, f'Woman: {count_f}', (250, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Gender Counter", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()