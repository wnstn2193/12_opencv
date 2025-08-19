from ultralytics import YOLO
import cv2

# YOLO 모델 로드 (COCO 사전학습 모델)
model = YOLO("yolo11n.pt")

# 이미지 파일 경로 (12_opencv/img 폴더)
image_path = r"C:\pythonstudy\projects\opencv_tutorial\12_opencv\img\bike3.jpg"
frame = cv2.imread(image_path)

if frame is None:
    print("이미지를 불러올 수 없습니다. 경로를 확인하세요.")
    exit()

# 탐지할 타겟 클래스
target_classes = ["motorcycle", "bicycle"]

# YOLO 추론
results = model(frame, conf=0.5, verbose=False)
annotated = frame.copy()

warning_displayed = False  # 경고 메시지 표시 여부

for box in results[0].boxes:
    cls_id = int(box.cls[0])
    label = model.names[cls_id]

    if label in target_classes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        # 바운딩박스 표시
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(annotated, label.upper(), (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

        # 화면 상단 경고 메시지
        warning_displayed = True

if warning_displayed:
    cv2.putText(annotated, "WARNING! MOTORCYCLE/BICYCLE DETECTED",
                (50, 50), cv2.FONT_HERSHEY_SIMPLEX,
                1.0, (0, 0, 255), 3)

# 이미지 표시 (아무 키나 누르면 종료)
cv2.imshow("Vehicle Warning System", annotated)
cv2.waitKey(0)
cv2.destroyAllWindows()
