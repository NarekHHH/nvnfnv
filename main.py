import cv2
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from deepface import DeepFace


tracker = DeepSort()

counted_ids = set()
while True:
    ret, frame = cap.read()
    if not ret:
        break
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
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
        cv2.circle(frame, (cx, cy), 5, (255,0,0), -1)
        if track_id not in counted_ids and cy > line_y:
                counted_ids.add(track_id)
                if gender == 'Man':
                elif gender == 'Woman':
    if cv2.waitKey(1) == 27:
        break
cap.release()
cv2.destroyAllWindows()