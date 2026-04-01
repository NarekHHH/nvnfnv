import cv2
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from deepface import DeepFace

model = YOLO('yolo11n.pt').to('cpu')
cap = cv2.VideoCapture(0)

tracker = DeepSort()

countm=0
countf=0
counted_ids=set()
door_x1=0
door_x2=900
line_y = 100
while True:
    ret, frame = cap.read()
    if not ret:
        break
    cv2.line(frame,(door_x1,line_y),(door_x2,line_y),(0,0,255),2)
    results = model.predict(frame,classes=[0],conf=0.5)
    detections = []
    for result in results:
        for box,conf in zip(result.boxes.xyxy,result.boxes.conf):
            x1, y1, x2, y2 = map(int, box)
            detections.append(([x1,y1,x2,y2],float(conf)))
    tracks = tracker.update_tracks(detections,frame=frame)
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
            counted_ids.add(track_id)
            person_img=frame[y1:y2,x1:x2]
            resultofgender=DeepFace.analyze(person_img,actions=['gender'],enforce_detection=False)
            if isinstance(resultofgender,list) and len(resultofgender)>0:
                gender=resultofgender[0]['dominant_gender']
                if gender=='Man':
                 countm+=1
                elif gender=='Woman':
                    countf+=1
    cv2.putText(frame, f'Countman: {countm}', (20,50),cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    cv2.putText(frame, f'Countwoman: {countf}', (300, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    annotated_frame = results[0].plot()
    cv2.imshow('YOLOv11',annotated_frame)
    if cv2.waitKey(1)==27:
        break
cap.release()
cv2.destroyAllWindows()